# -*- coding: utf-8 -*-
"""E23 配图：单层/两层/三层同参蒸馏对照——困惑度、拟合余弦与层级提速。"""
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

data = json.load(open(BASE / "exp_layer_depth.json", encoding="utf-8"))
routes = list(data["routes"].keys())
rlabels = {
    "single": "单层 768", "two": "两层 595", "three": "三层 512", "ctrl": "随机对照",
}
base = data["baseline"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(routes))
w = 0.36

for j, t in enumerate(["EN", "ZH"]):
    ppl = [data["routes"][r]["after"][t]["ppl"] for r in routes]
    off = (j - 0.5) * w
    ax1.bar(x + off, ppl, w, color=["#2b6cb0", "#38a169"][j],
            label={"EN": "英文", "ZH": "中文"}[t])
    for xi, v in zip(x + off, ppl):
        ax1.text(xi, v * 1.04, f"{v:.1f}", ha="center", fontsize=7)
for t, c in zip(["EN", "ZH"], ["#2b6cb0", "#38a169"]):
    ax1.axhline(base[t]["ppl"], color=c, ls="--", lw=1.0, alpha=0.7)
ax1.set_xticks(x)
ax1.set_xticklabels([rlabels[r] for r in routes], rotation=18, ha="right", fontsize=8)
ax1.set_ylabel("困惑度 ppl")
ax1.set_title("(a) 各臂端到端困惑度（虚线为基线）")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

train = [data["routes"][r]["train"]["cosine"] if data["routes"][r]["train"] else 0 for r in routes]
val = [data["routes"][r]["val"]["cosine"] if data["routes"][r]["val"] else 0 for r in routes]
real = [data["routes"][r]["real_heldout"]["cosine"] or 0 for r in routes]
sp = [data["routes"][r]["microbench_speedup_vs_baseline"] for r in routes]
xx = np.arange(len(routes))
bw = 0.25
ax2.bar(xx - bw, train, bw, color="#2b6cb0", label="训练余弦")
ax2.bar(xx, val, bw, color="#63b3ed", label="验证余弦")
ax2.bar(xx + bw, real, bw, color="#dd6b20", label="真实留出余弦")
ax2b = ax2.twinx()
ax2b.plot(xx, sp, "o--", color="#805ad5", lw=1.4, label="层级提速（×）")
for xi, v in zip(xx, sp):
    ax2b.text(xi, v + 0.4, f"{v:.1f}×", ha="center", fontsize=7, color="#805ad5")
for xi, vals in zip(xx, zip(train, val, real)):
    for k, v in enumerate(vals):
        ax2.text(xi + (k - 1) * bw, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
ax2.set_xticks(xx)
ax2.set_xticklabels([rlabels[r] for r in routes], rotation=18, ha="right", fontsize=8)
ax2.set_ylabel("余弦")
ax2b.set_ylabel("层级提速（倍）", color="#805ad5")
ax2.set_ylim(-0.05, 1.1)
ax2b.set_ylim(0, 12)
ax2.set_title("(b) 拟合余弦与层级微基准提速")
l1, la1 = ax2.get_legend_handles_labels()
l2, la2 = ax2b.get_legend_handles_labels()
ax2.legend(l1 + l2, la1 + la2, frameon=False, fontsize=7.5, ncol=2, loc="upper left")
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig19_layer_depth.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
