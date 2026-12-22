# -*- coding: utf-8 -*-
"""
实验十三（E13）：真实使用场景下基线模型 vs 改后模型的速度对比 demo。

流程：
1. 加载预训练 Qwen3-0.6B（CPU, fp32），用少量真实样本前向抓取第 13 层 FFN 输入；
2. 按实验十二的 R 配方（真实样本 + 0.3σ 高斯增广）训练两条小层：MLP-512（从头）、
   低秩 r=64（SVD 初始化）；权重缓存到 sub_weights/，重复运行不再重训；
3. 在两条真实提示词（英文技术段、中文段）上做自回归续写，分别测基线与改后模型的
   prefill 时延、逐 token 解码时延（中位数/均值）、吞吐 tok/s、提示词困惑度、生成文本，
   并逐 step 对比 logits 余弦与 top5 重叠；
4. 另做 FFN 层级微基准：原始层 vs 小层单次前向时延、参数量与每 token MAC 数，
   定位速度变化来自哪里。

注意：只替换 1/28 层，端到端速度收益预期很小；本实验同时给出层级与端到端两组数字，
避免把单层 FFN 的理论缩减误读为整网加速。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
WDIR = BASE / "sub_weights"
WDIR.mkdir(parents=True, exist_ok=True)
OUT = BASE / "demo_speed_results.json"

torch.set_num_threads(8)
torch.manual_seed(0)

ALPHA = 0.3
EPOCHS = 30
BS = 512
N_GEN = 24
WARMUP = 2

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

print("loading model (eager) ...")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

LAYER = 13
mlp = model.model.layers[LAYER].mlp
d = model.config.hidden_size
inter = model.config.intermediate_size
ce = nn.CrossEntropyLoss()
print(f"target layer={LAYER}, hidden={d}, intermediate={inter}")


# ---------------- 小层结构（与实验十二一致） ----------------
class SmallFFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


class LowRankFFN(nn.Module):
    def __init__(self, d, inter, r):
        super().__init__()
        self.g1 = nn.Linear(d, r, bias=False)
        self.g2 = nn.Linear(r, inter, bias=False)
        self.u1 = nn.Linear(d, r, bias=False)
        self.u2 = nn.Linear(r, inter, bias=False)
        self.d1 = nn.Linear(inter, r, bias=False)
        self.d2 = nn.Linear(r, d, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        g = self.g2(self.act(self.g1(x)))
        u = self.u2(self.u1(x))
        return self.d2(self.d1(self.act(g) * u))


def svd_init(lin1, lin2, W, r):
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    A = S[:r].unsqueeze(1) * Vh[:r, :]
    B = U[:, :r]
    lin1.weight.data.copy_(A)
    lin2.weight.data.copy_(B)


# ---------------- 抓取真实输入并训练 R 小层（带缓存） ----------------
real_x = []
for text in PROMPTS.values():
    ids = tok(text, return_tensors="pt").input_ids
    store = {}
    hk = mlp.register_forward_pre_hook(lambda m, inp, s=store: s.update(x=inp[0].detach()))
    with torch.no_grad():
        model(ids, use_cache=False)
    hk.remove()
    real_x.append(store["x"].reshape(-1, d))
X_real = torch.cat(real_x, dim=0)
T = X_real.shape[0]
mu = X_real.mean(dim=0)
sigma = X_real.std(dim=0).clamp_min(1e-6)
perm = torch.randperm(T)
ntr = int(0.8 * T)
real_tr, real_va = X_real[perm[:ntr]], X_real[perm[ntr:]]
print(f"real calibration tokens: {T} (train {ntr}, val {T - ntr})")


def train_r(sub):
    opt = torch.optim.AdamW(sub.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(EPOCHS):
        sub.train()
        order = torch.randperm(ntr)
        for i in range(0, ntr, BS):
            bi = order[i:i + BS]
            x = real_tr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d)
            with torch.no_grad():
                y = mlp(x)
            opt.zero_grad()
            F.mse_loss(sub(x), y).backward()
            opt.step()
    sub.eval()
    return sub


def build_sub(arch):
    torch.manual_seed(1)
    if arch == "mlp512":
        sub = SmallFFN(d, 512)
        cache = WDIR / "mlp512_R.pt"
    else:
        sub = LowRankFFN(d, inter, 64)
        svd_init(sub.g1, sub.g2, mlp.gate_proj.weight.detach(), 64)
        svd_init(sub.u1, sub.u2, mlp.up_proj.weight.detach(), 64)
        svd_init(sub.d1, sub.d2, mlp.down_proj.weight.detach(), 64)
        cache = WDIR / "lr64_R.pt"
    if cache.exists():
        sub.load_state_dict(torch.load(cache, map_location="cpu"))
        print(f"loaded cached {cache.name}")
    else:
        train_r(sub)
        torch.save(sub.state_dict(), cache)
        print(f"trained and cached {cache.name}")
    return sub


subs = {a: build_sub(a) for a in ["mlp512", "lr64"]}

# 层级微基准：原始层 vs 小层
def layer_microbench(forward_fn, x, reps=200, warm=20):
    for _ in range(warm):
        forward_fn(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        forward_fn(x)
    return (time.perf_counter() - t0) / reps * 1000  # ms/call


micro = {}
x_mb = real_va[:8]
with torch.no_grad():
    micro["original"] = {"ms_per_call": layer_microbench(mlp, x_mb)}
    for name, sub in subs.items():
        micro[name] = {"ms_per_call": layer_microbench(sub, x_mb)}

orig_mac = 3 * d * inter
for name, sub in subs.items():
    h = 512 if name == "mlp512" else 64 * 2  # 低秩两段等效隐藏维 2r
    sub_mac = 3 * d * (512 if name == "mlp512" else 64)
    n_param = sum(p.numel() for p in sub.parameters())
    micro[name].update({
        "params": n_param,
        "mac_per_token": sub_mac,
        "mac_ratio_vs_original": sub_mac / orig_mac,
    })
micro["original"].update({"params": sum(p.numel() for p in mlp.parameters()),
                         "mac_per_token": orig_mac, "mac_ratio_vs_original": 1.0})


# ---------------- 端到端自回归续写测速 ----------------
def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    loss = ce(out.logits[:, :-1, :].reshape(-1, model.config.vocab_size),
              ids[:, 1:].reshape(-1)).item()
    return math.exp(loss), loss


def autoregress(ids, n_gen=N_GEN):
    """返回逐 token 时延、生成 token、每步 logits。"""
    model(ids, use_cache=True)
    nxt = ids[:, -1:]
    past = None
    lats, gens, logits = [], [], []
    for _ in range(n_gen):
        t0 = time.perf_counter()
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        lats.append(time.perf_counter() - t0)
        lg = out.logits[:, -1].detach().float()
        logits.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        gens.append(tok.decode(nxt[0]))
    return lats, gens, torch.cat(logits, dim=0)


def arm_eval():
    res = {}
    for tag, text in PROMPTS.items():
        ids = tok(text, return_tensors="pt").input_ids
        ppl, loss = ppl_prompt(ids)
        # 预热
        for _ in range(WARMUP):
            autoregress(ids, n_gen=4)
        lats, gens, logits = autoregress(ids)
        res[tag] = {
            "prompt_tokens": ids.shape[1],
            "ppl": ppl, "ce_loss": loss,
            "lat_s": lats,
            "decode_ms_median": float(torch.tensor(lats).median() * 1000),
            "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
            "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
            "generated": "".join(gens),
            "logits": logits,
        }
    return res


print("\n== baseline fp32 ==")
baseline = arm_eval()

swapped = {}
orig_forward = mlp.forward
for name, sub in subs.items():
    print(f"\n== modified: {name} ==")
    mlp.forward = sub.forward
    swapped[name] = arm_eval()
    mlp.forward = orig_forward

# 逐 step 对比余弦 / top5 重叠
def compare(base, cand):
    bl, cl = base["logits"], cand["logits"]
    cos = F.cosine_similarity(bl, cl, dim=1).mean().item()
    top5 = [set(torch.topk(b, 5).indices.tolist()) for b in bl]
    ov = [len(set(torch.topk(c, 5).indices.tolist()) & t) / 5
          for c, t in zip(cl, top5)]
    return {"cosine": cos, "top5_overlap_mean": float(sum(ov) / len(ov))}


report = {"layer": LAYER, "d": d, "intermediate": inter,
          "n_gen": N_GEN, "warmup": WARMUP,
          "real_tokens": T,
          "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                       for t in baseline},
          "modified": {}, "micro": micro}

for name in subs:
    arm = {}
    for tag in PROMPTS:
        b, c = baseline[tag], swapped[name][tag]
        cmp_ = compare(b, c)
        arm[tag] = {
            **{k: v for k, v in c.items() if k != "logits"},
            "ppl_rel": (c["ppl"] - b["ppl"]) / b["ppl"],
            "cosine": cmp_["cosine"],
            "top5_overlap": cmp_["top5_overlap_mean"],
            "baseline_ppl": b["ppl"],
            "baseline_decode_ms_median": b["decode_ms_median"],
            "decode_speedup_vs_baseline": b["decode_ms_median"] / c["decode_ms_median"],
        }
    report["modified"][name] = arm

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
