# -*- coding: utf-8 -*-
"""
实验 E9：剪枝移除比例扫描，定位从“细对角无损”到“25% 崩塌”的台阶。
臂：
  baseline      不置零
  main_exact    仅主对角精确置零（复现 E7-A）
  double_exact  主对角 + 反对角精确置零（细双对角）
  main_band     仅主对角带，无反对角（对照臂，分离反对角贡献）
  x_band        主带 ∪ 反对角带（复现 E8 口径）
每个比例点在 pristine 权重上恢复后再施加掩码，不重训，保形置零。
"""
import json, time, math, copy
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
torch.set_num_threads(8)
torch.manual_seed(0)

CONTEXTS = {
    "EN": ("The purpose of this document is to explore whether a pretrained transformer "
           "language model can be converted into a spiking neural network by mapping "
           "fixed activations onto spike rates."),
    "ZH": ("本文将考察一个预训练语言模型能否通过把固定激活映射为脉冲发放率的方式，"
           "被转换为脉冲神经网络。"),
}

print("loading model ...")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
V = model.config.vocab_size
ce = torch.nn.CrossEntropyLoss()

# 保存 pristine 克隆，供每个比例点恢复
pristine = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def forward(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    lg = out.logits[0, -1].detach().float()
    loss = ce(out.logits[:, :-1, :].reshape(-1, V), ids[:, 1:].reshape(-1)).item()
    top1 = int(lg.argmax())
    top5 = [int(x) for x in torch.topk(lg, 5).indices]
    return {"logits": lg.numpy(), "loss": loss, "ppl": math.exp(loss),
            "top1": top1, "top5": top5}


def compare(base, cand):
    bl, cl = torch.from_numpy(base["logits"]), torch.from_numpy(cand["logits"])
    diff = (cl - bl).abs()
    return {
        "ppl": cand["ppl"],
        "top1_same": bool(cand["top1"] == base["top1"]),
        "top5_overlap": len(set(cand["top5"]) & set(base["top5"])) / 5,
        "cosine": F.cosine_similarity(bl, cl, dim=0).item(),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
    }


# ---------- 带宽求解（方形 1024 网格） ----------
def band_frac(b, anti, n=1024):
    i = np.arange(n) / (n - 1)
    U, Vv = np.meshgrid(i, i, indexing="ij")
    m = np.abs(U - Vv) <= b
    if anti:
        m = m | (np.abs(U + Vv - 1) <= b)
    return m.mean()


def solve_b(target, anti):
    lo, hi = 0.0, 0.5
    for _ in range(30):
        mid = (lo + hi) / 2
        if band_frac(mid, anti) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def apply_mask(param, arm, b):
    m, n = param.shape
    with torch.no_grad():
        w = param.detach().cpu().numpy()
        zeroed = 0
        if arm == "main_exact":
            k = min(m, n)
            w[np.arange(k), np.arange(k)] = 0.0
            zeroed = k
        elif arm == "double_exact":
            k = min(m, n)
            w[np.arange(k), np.arange(k)] = 0.0
            w[np.arange(k), n - 1 - np.arange(k)] = 0.0
            zeroed = 2 * k
        else:
            anti = (arm == "x_band")
            v = np.arange(n) / (n - 1)
            for i in range(m):
                u = i / (m - 1)
                mask = np.abs(u - v) <= b
                if anti:
                    mask = mask | (np.abs(u + v - 1) <= b)
                zeroed += int(mask.sum())
                w[i, mask] = 0.0
        param.copy_(torch.from_numpy(w))
    return zeroed, m * n


# ---------- 基线 ----------
baseline = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    baseline[tag] = forward(ids)
    print(f"基线 {tag} ppl={baseline[tag]['ppl']:.4f}")

# ---------- 扫描点 ----------
targets = [
    ("baseline", "baseline", None),
    ("main_exact", "main_exact", None),
    ("double_exact", "double_exact", None),
    ("main_band_0.5", "main_band", 0.005),
    ("main_band_1.2", "main_band", 0.012),
    ("main_band_2", "main_band", 0.02),
    ("main_band_5", "main_band", 0.05),
    ("main_band_10", "main_band", 0.10),
    ("main_band_25", "main_band", 0.25),
    ("x_band_0.3", "x_band", 0.003),
    ("x_band_0.5", "x_band", 0.005),
    ("x_band_0.8", "x_band", 0.008),
    ("x_band_1", "x_band", 0.01),
    ("x_band_2", "x_band", 0.02),
    ("x_band_5", "x_band", 0.05),
    ("x_band_10", "x_band", 0.10),
    ("x_band_15", "x_band", 0.15),
    ("x_band_20", "x_band", 0.20),
    ("x_band_25", "x_band", 0.25),
]

results = {"baseline_ppl": {t: baseline[t]["ppl"] for t in baseline}, "points": []}

for label, arm, frac in targets:
    model.load_state_dict(pristine)
    b = None
    zeroed = params = 0
    if arm not in ("baseline",):
        if arm in ("main_band", "x_band"):
            anti = arm == "x_band"
            b = solve_b(frac, anti)
        z = p = 0
        for name, param in model.named_parameters():
            if param.ndim == 2:
                dz, dp = apply_mask(param, arm, b)
                z += dz
                p += dp
        zeroed, params = z, p
    row = {"label": label, "arm": arm, "target_frac": frac,
           "bandwidth_b": b, "zeroed": zeroed, "params": params,
           "zeroed_fraction": (zeroed / params) if params else 0.0}
    per = {}
    for tag, text in CONTEXTS.items():
        ids = tok(text, return_tensors="pt").input_ids
        t0 = time.perf_counter()
        cand = forward(ids)
        dt = (time.perf_counter() - t0) * 1000
        cmpv = compare(baseline[tag], cand)
        cmpv["latency_ms"] = dt
        per[tag] = cmpv
    row["metrics"] = per
    results["points"].append(row)
    e = per["EN"]
    print(f"{label:14s} 置零 {row['zeroed_fraction']*100:5.2f}%  "
          f"EN ppl={e['ppl']:10.2f} cos={e['cosine']:.4f} top5={e['top5_overlap']*100:3.0f}%  "
          f"ZH ppl={per['ZH']['ppl']:10.2f} cos={per['ZH']['cosine']:.4f}")

OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_xband_sweep.json"
json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------- 曲线图 ----------
pts = results["points"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for arm, style, color in [("main_band", "--", "#2c7fb8"), ("x_band", "-", "#d95f0e"),
                          ("main_exact", ":", "#31a354"), ("double_exact", ":", "#984ea3")]:
    xs, ye, yz, ce, cz = [], [], [], [], []
    for r in pts:
        if r["arm"] == arm:
            xs.append(r["zeroed_fraction"] * 100)
            ye.append(r["metrics"]["EN"]["ppl"])
            yz.append(r["metrics"]["ZH"]["ppl"])
            ce.append(r["metrics"]["EN"]["cosine"])
            cz.append(r["metrics"]["ZH"]["cosine"])
    if xs:
        ax1.plot(xs, ye, style, color=color, marker="o", ms=4, label=f"{arm} EN")
        ax1.plot(xs, yz, style, color=color, marker="s", ms=4, alpha=0.55, label=f"{arm} ZH")
ax1.set_yscale("log")
ax1.set_xlabel("Zeroed weight fraction (%)")
ax1.set_ylabel("Perplexity (log)")
ax1.set_title("Perplexity vs removal fraction")
ax1.legend(fontsize=7)
ax1.grid(True, which="both", ls=":", alpha=0.4)

for arm, style, color in [("main_band", "--", "#2c7fb8"), ("x_band", "-", "#d95f0e")]:
    xs, ce, cz = [], [], []
    for r in pts:
        if r["arm"] == arm:
            xs.append(r["zeroed_fraction"] * 100)
            ce.append(r["metrics"]["EN"]["cosine"])
            cz.append(r["metrics"]["ZH"]["cosine"])
    if xs:
        ax2.plot(xs, ce, style, color=color, marker="o", ms=4, label=f"{arm} EN")
        ax2.plot(xs, cz, style, color=color, marker="s", ms=4, alpha=0.55, label=f"{arm} ZH")
ax2.set_xlabel("Zeroed weight fraction (%)")
ax2.set_ylabel("Logits cosine similarity")
ax2.set_title("Cosine vs removal fraction")
ax2.set_ylim(0, 1.05)
ax2.legend(fontsize=7)
ax2.grid(True, ls=":", alpha=0.4)

fig.tight_layout()
FIG = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\figs_report\fig6_xband_sweep.png"
fig.savefig(FIG, dpi=300)
print("\nsaved", OUT)
print("saved", FIG)
