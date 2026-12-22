# -*- coding: utf-8 -*-
"""E17 配图：低成本重训前后 ppl、余弦与 top5 重叠对照。"""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
FIG = BASE / "figs_report"
FIG.mkdir(parents=True, exist_ok=True)

for cand in ["Microsoft YaHei", "SimHei", "SimSun"]:
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False

data = json.load(open(BASE / "exp_retrain.json", encoding="utf-8"))
tags = ["EN", "ZH"]
before, after, base = data["before"], data["after"], data["baseline"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
x = np.arange(len(tags))
w = 0.36

# (a) ppl 对数坐标
b_ppl = [before[t]["ppl"] for t in tags]
a_ppl = [after[t]["ppl"] for t in tags]
bs_ppl = [base[t]["ppl"] for t in tags]
ax1.bar(x - w / 2, b_ppl, w, label="重训前（E14 缓存）", color="#9aa5b1")
ax1.bar(x + w / 2, a_ppl, w, label="重训后（冻结主干）", color="#2b6cb0")
for xi, v in zip(x - w / 2, b_ppl):
    ax1.text(xi, v * 1.12, f"{v:.0f}", ha="center", fontsize=8)
for xi, v in zip(x + w / 2, a_ppl):
    ax1.text(xi, v * 1.12, f"{v:.0f}", ha="center", fontsize=8)
for xi, v in zip(x, bs_ppl):
    ax1.axhline(v, xmin=xi / 2 - 0.18, xmax=xi / 2 + 0.18,
                color="#38a169", ls="--", lw=1.0)
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels(["英文", "中文"])
ax1.set_ylabel("困惑度 ppl（对数坐标）")
ax1.set_title("(a) 重训前后困惑度（绿虚线为基线）")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

# (b) 余弦 / top5
metrics = ["cosine", "top5_overlap"]
mlabel = {"cosine": "logits 余弦", "top5_overlap": "top5 重叠"}
xx = np.arange(len(metrics))
for j, t in enumerate(tags):
    bv = [before[t][m] for m in metrics]
    av = [after[t][m] for m in metrics]
    off = (j - 0.5) * w
    ax2.bar(xx + off - w / 4, bv, w / 2, color="#9aa5b1",
            label=f"{t} 重训前" if j == 0 else None)
    ax2.bar(xx + off + w / 4, av, w / 2, color="#2b6cb0",
            label=f"{t} 重训后" if j == 0 else None)
    for k, v in enumerate(bv):
        ax2.text(xx[k] + off - w / 4, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
    for k, v in enumerate(av):
        ax2.text(xx[k] + off + w / 4, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5)
ax2.set_xticks(xx)
ax2.set_xticklabels([mlabel[m] for m in metrics])
ax2.set_ylabel("指标值")
ax2.set_ylim(0, 1.0)
ax2.set_title("(b) 重训前后余弦与 top5 重叠")
ax2.legend(frameon=False, fontsize=8, ncol=2)
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig13_retrain.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
