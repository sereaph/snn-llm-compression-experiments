# -*- coding: utf-8 -*-
"""E18 配图：三条隔层臂重训前后 ppl、余弦与 top5 重叠对照。"""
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

data = json.load(open(BASE / "exp_retrain_interleave.json", encoding="utf-8"))
arms = ["alt8", "alt14_odd", "alt14_even"]
alabel = {"alt8": "隔 8 层", "alt14_odd": "隔 14 层(奇)", "alt14_even": "隔 14 层(偶)"}
tags = ["EN", "ZH"]
base = data["baseline"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

# (a) ppl 对数坐标：每臂两根柱（前灰后蓝），每语言一组
w = 0.13
x = np.arange(len(arms))
for j, t in enumerate(tags):
    b_ppl = [data["arms"][a]["before"][t]["ppl"] for a in arms]
    a_ppl = [data["arms"][a]["after"][t]["ppl"] for a in arms]
    off = (j - 0.5) * 2 * w
    ax1.bar(x + off - w / 2, b_ppl, w, color="#9aa5b1",
            label=f"{t} 重训前" if j == 0 else None)
    ax1.bar(x + off + w / 2, a_ppl, w, color="#2b6cb0",
            label=f"{t} 重训后" if j == 0 else None)
    for xi, v in zip(x + off - w / 2, b_ppl):
        ax1.text(xi, v * 1.12, f"{v:.0f}", ha="center", fontsize=7, rotation=90)
    for xi, v in zip(x + off + w / 2, a_ppl):
        ax1.text(xi, v * 1.12, f"{v:.0f}", ha="center", fontsize=7, rotation=90)
for t in tags:
    ax1.axhline(base[t]["ppl"], color="#38a169", ls="--", lw=1.0, alpha=0.7)
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels([alabel[a] for a in arms])
ax1.set_ylabel("困惑度 ppl（对数坐标）")
ax1.set_title("(a) 隔层臂重训前后困惑度（绿虚线为基线）")
ax1.legend(frameon=False, fontsize=8, ncol=2)
ax1.grid(alpha=0.25, axis="y")

# (b) 余弦 / top5：每臂重训前后
metrics = ["cosine", "top5_overlap"]
mlabel = {"cosine": "logits 余弦", "top5_overlap": "top5 重叠"}
xx = np.arange(len(arms))
for k, m in enumerate(metrics):
    off = (k - 0.5) * 2 * w
    bv = [np.mean([data["arms"][a]["before"][t][m] for t in tags]) for a in arms]
    av = [np.mean([data["arms"][a]["after"][t][m] for t in tags]) for a in arms]
    ax2.bar(xx + off - w / 2, bv, w, color="#9aa5b1",
            label=f"{mlabel[m]} 前" if k == 0 else None)
    ax2.bar(xx + off + w / 2, av, w, color="#2b6cb0",
            label=f"{mlabel[m]} 后" if k == 0 else None)
    for xi, v in zip(xx + off - w / 2, bv):
        ax2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    for xi, v in zip(xx + off + w / 2, av):
        ax2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
ax2.set_xticks(xx)
ax2.set_xticklabels([alabel[a] for a in arms])
ax2.set_ylabel("指标值（EN/ZH 平均）")
ax2.set_ylim(0, 1.0)
ax2.set_title("(b) 重训前后余弦与 top5 重叠")
ax2.legend(frameon=False, fontsize=8, ncol=2)
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig14_retrain_interleave.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
