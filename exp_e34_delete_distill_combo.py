# -*- coding: utf-8 -*-
"""
实验 E34：删问题/偏弱层 + 健康层激进蒸馏 组合臂。

口径（与用户确认）：
- 删除对象：整层跳过（注意力 + FFN 一并恒等透传），不加任何可学习耦合参数；
  残差流维 d=2048 不变，本身无维数不匹配。
- 删除范围：问题层 L0/L2/L27 + 单点偏弱 L9/L14/L24，共 6 层。
- 健康层：E29 判定的 18 个健康层，沿用 E32 最激进档 r=0.05 蒸馏（h=461）。
- 未归类 L1/L5/L10/L26：保留教师原样，不删不蒸。
- 对照臂：baseline（原样）/ del6（仅删 6 层）/ distill18（仅蒸 18 层）/
  combo（删 6 层 + 蒸 18 层）。

复现配置同 E32：336 token 通用中英 10 段校准，30 轮、BS 512、AdamW 1e-3、
R 增广 0.3σ；端到端两条提示词抽验 ppl / 相对基线 / logits 余弦 / top5 重叠 / 时延。

局限：小样本校准、两条提示词单次测量；主干冻结、仅训蒸馏小层；未整网重训/QAT；
bf16；未测长文本/多语言/代码；删层为恒等跳过，无层间补偿学习。
"""
import json, math, time, pathlib, os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_e34_delete_distill_combo.json"
BASE_LOGITS = BASE / "baseline_qwen17b_gpu_logits.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1
R_TARGET = 0.05

DELETE = [0, 2, 9, 14, 24, 27]
DISTILL = [3, 4, 6, 7, 8, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25]
UNTOUCHED = [1, 5, 10, 26]

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

CORPUS = [
    "Plants take in carbon dioxide from the air and water from the soil. With sunlight, "
    "their leaves turn these into sugar and oxygen, which supports growth and releases "
    "fresh air for animals to breathe.",
    "The street fills early with bicycles and buses. Vendors set out bread and fruit, "
    "people walk to the station, and the first light spreads over the rooftops.",
    "Long ago, people traded goods along rivers and mountain paths. Goods, words, and "
    "habits moved between towns, and settlements grew where routes met.",
    "The old house stood at the edge of the village. Its windows faced the hill, and "
    "every evening the wind carried the sound of bells from the pasture.",
    "Water changes into vapor when it warms, rises as cloud, and falls again as rain. "
    "This cycle repeats across rivers, fields, and oceans without stopping.",
    "春天田里翻土播种，夏天浇水除草，秋天收割晾晒，冬天修整农具。四季的劳作跟着"
    "节气走，收成好坏也看雨水和日照。",
    "清晨路上自行车和公交车挤在一起，路边摆着早点和水果。人们走向车站，天光慢慢"
    "爬上楼顶，城市一天就这样开始。",
    "老屋坐落在村子边上，窗户对着山坡。每到傍晚，风从牧场吹来，带着铃铛的声音，"
    "屋里的灯便一盏盏亮起来。",
    "水受热变成水汽上升，聚成云，再落成雨。这个循环在河流、田野和海洋之间反复"
    "进行，从不停止。",
    "饭后沿河边走一段，看落叶顺水漂远，听远处街市的人声。日子平淡，但风吹在身上"
    "让人觉得安稳。",
]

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
P_FFN = 3 * d * inter
ce = nn.CrossEntropyLoss()
H = int(round(R_TARGET * 3 * inter / 2))
print(f"layers={L}, hidden={d}, intermediate={inter}, h={H}, teacher FFN/layer={P_FFN:,}")

n_total = sum(p.numel() for p in model.parameters())
layer_params = [sum(p.numel() for p in model.model.layers[l].parameters()) for l in range(L)]
print(f"total params={n_total:,}, layer params min/max={min(layer_params)}/{max(layer_params)}")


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


# ---------- 抓取校准语料各层 FFN I/O ----------
print("capturing teacher FFN I/O on corpus ...")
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
for text in CORPUS:
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        model(ids, use_cache=False)
for h in hooks:
    h.remove()
X_t = [torch.cat(v, 0).reshape(-1, d).cpu() for v in X_t]
Y_t = [torch.cat(v, 0).reshape(-1, d).cpu() for v in Y_t]
T = X_t[0].shape[0]
print(f"calibration tokens T={T}")


class MLPStack(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1 = nn.Linear(d, h, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        x = x.to(self.fc1.weight.dtype)
        out = self.fc2(self.act(self.fc1(x)))
        return out.to(torch.bfloat16)


# ---------- 端到端评测 ----------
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


def eval_arm():
    out = {}
    for tag, text in PROMPTS.items():
        r = run_prompt(text)
        cos, ov = compare(baseline[tag], r)
        out[tag] = {k: v for k, v in r.items() if k != "logits"}
        out[tag].update({"ppl_rel": (r["ppl"] - baseline[tag]["ppl"]) / baseline[tag]["ppl"],
                         "cosine": cos, "top5_overlap": ov,
                         "baseline_ppl": baseline[tag]["ppl"]})
    return out


# ---------- 训练 18 个健康层学生 ----------
students = {}
distill_report = {}
perm = torch.randperm(T)
ntr = int(0.8 * T)
tr_idx, va_idx = perm[:ntr], perm[ntr:]

for l in DISTILL:
    print(f"\n===== distill layer {l} =====")
    X = X_t[l].to(DEVICE)
    Y = Y_t[l].to(DEVICE)
    sigma = X.std(dim=0).clamp_min(1e-6)
    Xtr, Xva, Ytr, Yva = X[tr_idx], X[va_idx], Y[tr_idx], Y[va_idx]
    torch.manual_seed(1)
    sub = MLPStack(d, H).to(DEVICE)
    opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
    hist = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        sub.train()
        order = torch.randperm(ntr)
        ep_loss = 0.0
        for i in range(0, ntr, BS):
            bi = order[i:i + BS]
            x = Xtr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d, device=DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(sub(x), Ytr[bi])
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sub.eval()
        with torch.no_grad():
            trm = fit_metrics(Ytr, sub(Xtr))
            vam = fit_metrics(Yva, sub(Xva))
        hist.append({"epoch": ep + 1, "train_mse": ep_loss / max(1, math.ceil(ntr / BS)),
                     "val_cos": vam["cosine"], "train_cos": trm["cosine"]})
    wall = time.perf_counter() - t0
    with torch.no_grad():
        recon = fit_metrics(Y, sub(X))
    students[l] = sub
    distill_report[str(l)] = {
        "h": H, "params": sum(p.numel() for p in sub.parameters()),
        "param_ratio_vs_teacher_ffn": sum(p.numel() for p in sub.parameters()) / P_FFN,
        "recon": recon, "train_wall_s": round(wall, 2), "history": hist,
    }
    print(f"recon cos={recon['cosine']:.3f} wall={wall:.2f}s")

# ---------- 装配对照臂 ----------
orig_layer_fwd = [model.model.layers[l].forward for l in range(L)]
orig_mlp_fwd = [model.model.layers[l].mlp.forward for l in range(L)]


def identity_forward(hidden_states, *args, **kwargs):
    return hidden_states


def install(arm):
    for l in range(L):
        layer = model.model.layers[l]
        layer.forward = orig_layer_fwd[l]
        layer.mlp.forward = orig_mlp_fwd[l]
    if arm in ("del6", "combo"):
        for l in DELETE:
            model.model.layers[l].forward = identity_forward
    if arm in ("distill18", "combo"):
        for l in DISTILL:
            model.model.layers[l].mlp.forward = students[l].forward


def retained_params(arm):
    p = n_total
    if arm in ("del6", "combo"):
        p -= sum(layer_params[l] for l in DELETE)
    if arm in ("distill18", "combo"):
        for l in DISTILL:
            sp = sum(q.numel() for q in students[l].parameters())
            p -= P_FFN
            p += sp
    return p


arms = ["baseline", "del6", "distill18", "combo"]
results = {}
for arm in arms:
    print(f"\n===== arm {arm} =====")
    install(arm)
    retained = retained_params(arm)
    e2e = eval_arm()
    results[arm] = {"retained_params": retained,
                    "param_ratio_vs_total": retained / n_total,
                    "param_reduction": 1 - retained / n_total,
                    "e2e": e2e}
    for tag in PROMPTS:
        e = e2e[tag]
        print(f"  {tag} ppl={e['ppl']:.1f} rel={e['ppl_rel']:+.2f} cos={e['cosine']:.3f} top5={e['top5_overlap']:.3f}")

# 恢复原样
for l in range(L):
    model.model.layers[l].forward = orig_layer_fwd[l]
    model.model.layers[l].mlp.forward = orig_mlp_fwd[l]

report = {
    "model_path": MP, "device": DEVICE, "dtype": str(DTYPE),
    "config": {"hidden_size": d, "intermediate_size": inter, "layers": L, "vocab": V},
    "r_target": R_TARGET, "bottleneck_h": H, "epochs": EPOCHS, "batch_size": BS, "lr": LR,
    "alpha": ALPHA, "corpus_tokens": T, "corpus_passages": len(CORPUS),
    "delete_layers": DELETE, "distill_layers": DISTILL, "untouched_layers": UNTOUCHED,
    "total_params": n_total, "teacher_ffn_per_layer": P_FFN,
    "layer_params": layer_params,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"} for t in baseline},
    "distill": distill_report, "arms": results,
}
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
