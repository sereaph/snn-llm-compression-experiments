# -*- coding: utf-8 -*-
"""E24 配图：偏移层小层 vs E23 plain MLP——困惑度、拟合余弦与层级提速。"""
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

data = json.load(open(BASE / "exp_offset_layer.json", encoding="utf-8"))
ref = data["e23_plain_mlp_reference"]

# 汇总臂：名字 -> (拟合余弦, 层级提速, EN ppl, ZH ppl)
arms = [
    ("单层 MLP", ref["single"]),
    ("两层 MLP", ref["two"]),
    ("三层 MLP", ref["three"]),
    ("偏移层", data["routes"]["off"]),
    ("随机对照", ref["ctrl"]),
    ("偏移对照", data["routes"]["off_ctrl"]),
]
labels = [a[0] for a in arms]
cos = [a[1]["real_heldout"]["cosine"] or 0 for a in arms]
sp = [a[1]["microbench_speedup_vs_baseline"] for a in arms]
en = [a[1]["after"]["EN"]["ppl"] for a in arms]
zh = [a[1]["after"]["ZH"]["ppl"] for a in arms]
base_en = data["baseline"]["EN"]["ppl"]
base_zh = data["baseline"]["ZH"]["ppl"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(arms))
w = 0.36
ax1.bar(x - w / 2, en, w, color="#2b6cb0", label="英文")
ax1.bar(x + w / 2, zh, w, color="#38a169", label="中文")
for xi, v in zip(x - w / 2, en):
    ax1.text(xi, v * 1.04, f"{v:.1f}", ha="center", fontsize=7)
for xi, v in zip(x + w / 2, zh):
    ax1.text(xi, v * 1.04, f"{v:.1f}", ha="center", fontsize=7)
ax1.axhline(base_en, color="#2b6cb0", ls="--", lw=1.0, alpha=0.7)
ax1.axhline(base_zh, color="#38a169", ls="--", lw=1.0, alpha=0.7)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
ax1.set_ylabel("困惑度 ppl")
ax1.set_title("(a) 各臂端到端困惑度（虚线为基线）")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

bw = 0.5
ax2.bar(x, cos, bw, color="#dd6b20", label="真实留出余弦")
ax2b = ax2.twinx()
ax2b.plot(x, sp, "o--", color="#805ad5", lw=1.4, label="层级提速（×）")
for xi, v in zip(x, sp):
    ax2b.text(xi, v + 0.3, f"{v:.1f}×", ha="center", fontsize=7, color="#805ad5")
for xi, v in zip(x, cos):
    ax2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
ax2.set_xticks(x)
ax2.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
ax2.set_ylabel("余弦")
ax2b.set_ylabel("层级提速（倍）", color="#805ad5")
ax2.set_ylim(-0.05, 1.0)
ax2b.set_ylim(0, 12)
ax2.set_title("(b) 拟合余弦与层级微基准提速")
l1, la1 = ax2.get_legend_handles_labels()
l2, la2 = ax2b.get_legend_handles_labels()
ax2.legend(l1 + l2, la1 + la2, frameon=False, fontsize=7.5, ncol=2, loc="upper left")
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig20_offset_layer.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
