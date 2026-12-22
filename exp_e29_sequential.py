# -*- coding: utf-8 -*-
"""
实验 E29：1.7B 逐层 FFN 顺序蒸馏（学生栈逐层前传口径）。

口径（与用户确认）：
- 仅蒸馏各层 FFN（gate/up/down，SiLU 门控 MLP）；嵌入/lm_head、注意力、
  RMSNorm 与残差保持原样，不进蒸馏小层。
- 第 1 层用教师真实前向抓取的 FFN 输入/输出；后续层输入由已蒸馏学生栈
  前传产生，按该层输入分布做 R 配方增广（真实 +0.3σ 逐维噪声）校准合成集。
- 训练期不跑整网端到端；端到端 ppl/余弦/top5/时延仅在替换前缀后做评测前向。

复用既往超参：ALPHA=0.3、EPOCHS=30、BS=512、LR=1e-3、N_GEN=24、WARMUP=1。
局限：74 真实 token、单条校准集、前 FIRST_K 层；未整网重训/QAT；两条提示词、
单次测量；bf16 精度；学生栈分布与教师 pristine 分布存在域差，记录两条拟合口径。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_e29_sequential.json"
BASE_LOGITS = BASE / "baseline_qwen17b_gpu_logits.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1
FIRST_K = 28
R_TARGET = 0.17  # 目标收缩比（既往拐点 10%～17% 取上沿）

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

print("loading tokenizer ...")
tok = AutoTokenizer.from_pretrained(MP)
print("loading 1.7B (bf16, cuda, eager) ...")
model = AutoModelForCausalLM.from_pretrained(
    MP, dtype=DTYPE, device_map=DEVICE, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

cfg = model.config
d = cfg.hidden_size
inter = cfg.intermediate_size
V = cfg.vocab_size
L = cfg.num_hidden_layers
P_TEACHER = 3 * d * inter
ce = nn.CrossEntropyLoss()
print(f"layers={L}, hidden={d}, intermediate={inter}, vocab={V}, teacher FFN params={P_TEACHER:,}")

# 目标瓶颈维：r = 2dh/(3 d inter) 反解 h = r·3·inter/2
H = int(round(R_TARGET * 3 * inter / 2))
print(f"target r={R_TARGET}, bottleneck h={H}, student params={2*d*H:,}")


class MLPStack(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1 = nn.Linear(d, h, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        x = x.to(self.fc1.weight.dtype)
        out = self.fc2(self.act(self.fc1(x)))
        # 残差流保持教师 bf16，避免下游注意力投影 dtype 不匹配
        return out.to(torch.bfloat16)


def fit_metrics(y, yh):
    m = torch.isfinite(y).all(dim=1) & torch.isfinite(yh).all(dim=1)
    n = int(m.sum())
    out = {"finite_frac": n / y.shape[0] if y.shape[0] else None}
    if n == 0:
        out.update({"cosine": None, "rel_l2": None, "mse": None})
        return out
    y, yh = y[m], yh[m]
    out["cosine"] = F.cosine_similarity(yh, y, dim=1).mean().item()
    out["rel_l2"] = ((yh - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-9)).mean().item()
    out["mse"] = F.mse_loss(yh, y).item()
    return out


# ---------- 1) 教师真实前向抓取各层 FFN 输入 / 输出 ----------
print("capturing teacher pristine FFN I/O ...")
X_t = [[] for _ in range(L)]
Y_t = [[] for _ in range(L)]
hooks = []
for l, layer in enumerate(model.model.layers):
    def _pre(m, inp, store=X_t[l]):
        store.append(inp[0].detach().reshape(-1, d))
    def _fwd(m, inp, out, store=Y_t[l]):
        store.append(out.detach().reshape(-1, d))
    hooks.append(layer.mlp.register_forward_pre_hook(_pre))
    hooks.append(layer.mlp.register_forward_hook(_fwd))

for text in PROMPTS.values():
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        model(ids, use_cache=False)
for h in hooks:
    h.remove()

X_t = [torch.cat(v, 0).reshape(-1, d) for v in X_t]
Y_t = [torch.cat(v, 0).reshape(-1, d) for v in Y_t]
T = X_t[0].shape[0]
print(f"calibration tokens T={T}, per-layer captured")


def capture_student_inputs(layer_idx):
    """前传当前学生栈（<layer_idx 为已蒸馏小层），抓取该层 FFN 输入分布。"""
    store = []

    def _pre(m, inp):
        store.append(inp[0].detach().reshape(-1, d))

    hk = model.model.layers[layer_idx].mlp.register_forward_pre_hook(_pre)
    for text in PROMPTS.values():
        ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
        with torch.no_grad():
            model(ids, use_cache=False)
    hk.remove()
    return torch.cat(store, 0).reshape(-1, d)


# ---------- 2) 端到端评测（替换前缀后） ----------
def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    loss = ce(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).item()
    return math.exp(loss), loss


def generate(ids, n_gen=N_GEN):
    model(ids, use_cache=True)
    nxt = ids[:, -1:]
    past = None
    lats, gens, logits = [], [], []
    for _ in range(n_gen):
        t0 = time.perf_counter()
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        torch.cuda.synchronize()
        lats.append(time.perf_counter() - t0)
        lg = out.logits[:, -1].detach().float()
        logits.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        gens.append(tok.decode(nxt[0]))
    return lats, "".join(gens), torch.cat(logits, dim=0)


def run_prompt(text):
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    ppl, loss = ppl_prompt(ids)
    for _ in range(WARMUP):
        generate(ids, n_gen=4)
    lats, gens, logits = generate(ids)
    return {"prompt_tokens": int(ids.shape[1]), "ppl": ppl, "ce_loss": loss,
            "decode_ms_median": float(torch.tensor(lats).median() * 1000),
            "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
            "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
            "generated": gens, "logits": logits}


def compare(base, cand):
    bl = base["logits"].to(cand["logits"].device)
    cos = F.cosine_similarity(bl, cand["logits"], dim=1).mean().item()
    top5_b = [set(torch.topk(x, 5).indices.tolist()) for x in bl]
    ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
          for x, t in zip(cand["logits"], top5_b)]
    return cos, float(sum(ov) / len(ov))


baseline_logits = torch.load(BASE_LOGITS)
baseline = {tag: run_prompt(text) for tag, text in PROMPTS.items()}
for tag in PROMPTS:
    baseline[tag]["logits"] = baseline_logits[tag]

# 教师 FFN 层级微基准（未替换）
def microbench(mod, reps=200):
    x = X_t[0][:8]
    for _ in range(5):
        mod(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        mod(x)
    return float((time.perf_counter() - t0) / reps * 1000)


teacher_mb = microbench(model.model.layers[0].mlp)
print(f"teacher FFN microbench {teacher_mb:.3f} ms")

# ---------- 3) 逐层顺序蒸馏 ----------
perm = torch.randperm(T)
ntr = int(0.8 * T)
tr_idx, va_idx = perm[:ntr], perm[ntr:]

report = {
    "model_path": MP, "device": DEVICE, "dtype": str(DTYPE),
    "config": {"hidden_size": d, "intermediate_size": inter, "layers": L, "vocab": V},
    "alpha": ALPHA, "epochs": EPOCHS, "batch_size": BS, "lr": LR,
    "n_gen": N_GEN, "warmup": WARMUP, "first_k": FIRST_K, "r_target": R_TARGET,
    "bottleneck_h": H, "teacher_ffn_params": P_TEACHER,
    "teacher_microbench_ms": teacher_mb,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"} for t in baseline},
    "layers": {},
}

for l in range(FIRST_K):
    print(f"\n========== layer {l} ==========")
    # 学生栈前传产生该层输入；第 0 层用教师真实抓取
    if l == 0:
        s_in = X_t[0]
    else:
        s_in = capture_student_inputs(l)

    y_t = Y_t[l]
    sigma = s_in.std(dim=0).clamp_min(1e-6)

    x_tr, x_va = s_in[tr_idx], s_in[va_idx]
    y_tr, y_va = y_t[tr_idx], y_t[va_idx]

    torch.manual_seed(1)
    sub = MLPStack(d, H).to(DEVICE)
    opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
    history = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        sub.train()
        order = torch.randperm(ntr)
        ep_loss = 0.0
        for i in range(0, ntr, BS):
            bi = order[i:i + BS]
            x = x_tr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d, device=DEVICE)
            with torch.no_grad():
                y = y_tr[bi]
            opt.zero_grad()
            loss = F.mse_loss(sub(x), y)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sub.eval()
        with torch.no_grad():
            trm = fit_metrics(y_tr, sub(x_tr))
            vam = fit_metrics(y_va, sub(x_va))
        history.append({"epoch": ep + 1, "train_mse": ep_loss / max(1, math.ceil(ntr / BS)),
                        "val_cos": vam["cosine"], "train_cos": trm["cosine"]})
    wall = time.perf_counter() - t0

    # 两条拟合口径：教师 pristine 输入重建；学生栈输入拟合
    with torch.no_grad():
        recon = fit_metrics(y_t, sub(X_t[l]))      # 教师输入
        stud = fit_metrics(y_t, sub(s_in))          # 学生栈输入
    params = sum(p.numel() for p in sub.parameters())

    # 替换该层，做一次端到端评测
    mlp = model.model.layers[l].mlp
    orig_forward = mlp.forward
    mb = microbench(sub)
    mlp.forward = sub.forward
    after = {}
    for tag, text in PROMPTS.items():
        r = run_prompt(text)
        cos, ov = compare(baseline[tag], r)
        after[tag] = {k: v for k, v in r.items() if k != "logits"}
        after[tag].update({"ppl_rel_vs_baseline": (r["ppl"] - baseline[tag]["ppl"]) / baseline[tag]["ppl"],
                           "cosine": cos, "top5_overlap": ov,
                           "baseline_ppl": baseline[tag]["ppl"],
                           "decode_speedup": baseline[tag]["decode_ms_median"] / r["decode_ms_median"]})
    mlp.forward = orig_forward

    report["layers"][str(l)] = {
        "h": H, "params": params, "param_ratio": params / P_TEACHER,
        "mac": 2 * d * H, "train_wall_s": round(wall, 2),
        "teacher_recon": recon, "student_input_fit": stud,
        "history": history, "microbench_ms": mb,
        "microbench_speedup_vs_teacher": teacher_mb / mb, "after": after,
    }
    print(f"recon cos={recon['cosine']:.3f} stud cos={stud['cosine']:.3f} "
          f"mb={mb:.3f} ms")

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
