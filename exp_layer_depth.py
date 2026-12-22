# -*- coding: utf-8 -*-
"""
实验二十三（E23）：同参数量下，单层 vs 多层小层蒸馏替换同一 FFN 的对照。

问题：在总参数大致相同（≈1.57M，对齐 E13 MLP-512）时，把小层做成单层、
两层还是三层，蒸馏拟合与替换进模型后的端到端效果有什么不同。

架构（plain MLP，SiLU 隐层激活，末层线性；宽度按参数预算配平）：
  single  [768]      一层隐藏，2·d·768 ≈ 1.573M；
  two     [595,595]  两层隐藏，2·d·595+595² ≈ 1.572M；
  three   [512,512,512] 三层隐藏，2·d·512+2·512² ≈ 1.573M；
  ctrl    未训练单层随机对照。

口径：R 配方（真实层输入 +0.3σ 高斯增广），第 13 层 FFN；30 轮、BS 512、
AdamW 1e-3。拟合指标在真实留出样本上评估；替换后端到端 ppl / logits 余弦 /
top5 重叠 / 解码速度，并做层级微基准（真实输入 ×200 次中位耗时与 MAC）。

限制：49 真实 token 训练、同批评测文本；未整网重训/QAT；单次测量；
CPU 线程抖动未做重复统计。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_layer_depth.json"

torch.set_num_threads(8)
torch.manual_seed(0)

LAYER = 13
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

print("loading model (eager, CPU fp32) ...")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

mlp = model.model.layers[LAYER].mlp
d = model.config.hidden_size
inter = model.config.intermediate_size
V = model.config.vocab_size
ce = nn.CrossEntropyLoss()
print(f"target layer={LAYER}, hidden={d}, intermediate={inter}")


class MLPStack(nn.Module):
    """d -> h1 -> ... -> hk -> d 的 plain MLP；隐层后接 SiLU，末层线性。"""

    def __init__(self, d, widths):
        super().__init__()
        layers, prev = [], d
        for w in widths:
            layers += [nn.Linear(prev, w, bias=False), nn.SiLU()]
            prev = w
        layers += [nn.Linear(prev, d, bias=False)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# 宽度按 ≈1.57M 参数配平
ARMS = {
    "single": [768],
    "two": [595, 595],
    "three": [512, 512, 512],
}


def mac_count(widths, d):
    mac = 0
    prev = d
    for w in widths:
        mac += prev * w
        prev = w
    mac += prev * d
    return mac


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


# ---------------- 抓取真实层输入 ----------------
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
real_stats = {
    "tokens": T,
    "mean": float(X_real.mean()), "std": float(X_real.std()),
    "rms": float(X_real.pow(2).mean().sqrt()),
    "neg_frac": float((X_real < 0).float().mean()),
    "per_dim_mean_absmax": float(mu.abs().max()),
    "per_dim_std_min": float(sigma.min()), "per_dim_std_max": float(sigma.max()),
}
print("real input stats:", real_stats)

perm = torch.randperm(T)
ntr = int(0.8 * T)
real_tr, real_va = X_real[perm[:ntr]], X_real[perm[ntr:]]


def train_one(sub):
    opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
    history = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        sub.train()
        order = torch.randperm(ntr)
        ep_loss = 0.0
        for i in range(0, ntr, BS):
            bi = order[i:i + BS]
            x = real_tr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d)
            with torch.no_grad():
                y = mlp(x)
            opt.zero_grad()
            loss = F.mse_loss(sub(x), y)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sub.eval()
        with torch.no_grad():
            trm = fit_metrics(mlp(real_tr), sub(real_tr))
            vam = fit_metrics(mlp(real_va), sub(real_va))
        history.append({"epoch": ep + 1,
                        "train_mse": ep_loss / max(1, math.ceil(ntr / BS)),
                        "val_cos": vam["cosine"], "train_cos": trm["cosine"]})
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  epoch {ep+1:02d} train_mse={ep_loss:.4f} "
                  f"train_cos={trm['cosine']:.3f} val_cos={vam['cosine']:.3f}")
    wall = time.perf_counter() - t0
    sub.eval()
    with torch.no_grad():
        realm = fit_metrics(mlp(real_va), sub(real_va))
    return {"train": trm, "val": vam, "real_heldout": realm,
            "history": history, "train_wall_s": round(wall, 2)}


ROUTES = {}
for name, widths in ARMS.items():
    print(f"\n== {name} widths={widths} ==")
    torch.manual_seed(1)
    sub = MLPStack(d, widths)
    res = train_one(sub)
    ROUTES[name] = {"kind": "trained", "module": sub, "widths": widths,
                    "params": sum(p.numel() for p in sub.parameters()),
                    "mac": mac_count(widths, d), **res}

print("\n== 未训练单层随机对照 ==")
torch.manual_seed(7)
ctrl = MLPStack(d, ARMS["single"])
ROUTES["ctrl"] = {"kind": "control", "module": ctrl, "widths": ARMS["single"],
                  "params": sum(p.numel() for p in ctrl.parameters()),
                  "mac": mac_count(ARMS["single"], d),
                  "train": None, "val": None,
                  "real_heldout": fit_metrics(mlp(real_va), ctrl(real_va)),
                  "history": [], "train_wall_s": 0.0}

# ---------------- 端到端评测 ----------------
orig_forward = mlp.forward


def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    loss = ce(out.logits[:, :-1, :].reshape(-1, V),
              ids[:, 1:].reshape(-1)).item()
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
        lats.append(time.perf_counter() - t0)
        lg = out.logits[:, -1].detach().float()
        logits.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        gens.append(tok.decode(nxt[0]))
    return lats, "".join(gens), torch.cat(logits, dim=0)


def run_prompt(text):
    ids = tok(text, return_tensors="pt").input_ids
    ppl, loss = ppl_prompt(ids)
    for _ in range(WARMUP):
        generate(ids, n_gen=4)
    lats, gens, logits = generate(ids)
    return {"prompt_tokens": ids.shape[1], "ppl": ppl, "ce_loss": loss,
            "decode_ms_median": float(torch.tensor(lats).median() * 1000),
            "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
            "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
            "generated": gens, "logits": logits}


def compare(base, cand):
    cos = F.cosine_similarity(base["logits"], cand["logits"], dim=1).mean().item()
    top5_b = [set(torch.topk(x, 5).indices.tolist()) for x in base["logits"]]
    ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
          for x, t in zip(cand["logits"], top5_b)]
    return cos, float(sum(ov) / len(ov))


def arm_eval():
    res = {}
    for tag, text in PROMPTS.items():
        r = run_prompt(text)
        res[tag] = {k: v for k, v in r.items() if k != "logits"}
        res[tag]["logits"] = r["logits"]
    return res


def pack(ref, cand):
    out = {}
    for tag in PROMPTS:
        b, c = ref[tag], cand[tag]
        cos, ov = compare(b, c)
        out[tag] = {k: v for k, v in c.items() if k != "logits"}
        out[tag].update({"ppl_rel_vs_baseline": (c["ppl"] - b["ppl"]) / b["ppl"],
                         "cosine": cos, "top5_overlap": ov,
                         "baseline_ppl": b["ppl"],
                         "baseline_decode_ms_median": b["decode_ms_median"],
                         "decode_speedup": b["decode_ms_median"] / c["decode_ms_median"]})
    return out


# 层级微基准（真实输入 ×200 次）
def microbench(sub, reps=200):
    x = X_real[:8]
    for _ in range(5):
        sub(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        sub(x)
    return float((time.perf_counter() - t0) / reps * 1000)


print("\n== baseline ==")
baseline = arm_eval()
mlp_ref = mlp
base_ms = microbench(mlp_ref)

report = {
    "layer": LAYER, "d": d, "intermediate": inter, "vocab": V,
    "real_stats": real_stats, "alpha": ALPHA, "epochs": EPOCHS,
    "batch_size": BS, "lr": LR, "n_gen": N_GEN, "warmup": WARMUP,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                 for t in baseline},
    "baseline_microbench_ms": base_ms,
    "routes": {},
}

for name, info in ROUTES.items():
    mod = info.pop("module")
    print(f"== {name} ==")
    mb = microbench(mod)
    mlp.forward = mod.forward
    after = arm_eval()
    mlp.forward = orig_forward

    report["routes"][name] = {
        **{k: v for k, v in info.items() if k != "history"},
        "microbench_ms": mb,
        "microbench_speedup_vs_baseline": base_ms / mb,
        "after": pack(baseline, after),
        "history": info.get("history", []),
    }

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
