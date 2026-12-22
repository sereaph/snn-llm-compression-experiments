# -*- coding: utf-8 -*-
"""E19 配图：嵌入压缩各路线重训/分解前后 ppl（对数）、验证余弦与体积占比。"""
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

data = json.load(open(BASE / "exp_embed_compress.json", encoding="utf-8"))
routes = list(data["routes"].keys())
rlabels = {
    "svd_r64": "SVD r64", "svd_r128": "SVD r128", "svd_r256": "SVD r256",
    "fresh_h128": "小层 h128 蒸馏", "fresh_h256": "小层 h256 蒸馏",
    "fresh_h128_untrained": "小层 h128 随机对照",
}
tags = ["EN", "ZH"]
base = data["baseline"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(routes))
w = 0.36

# (a) ppl 对数
for j, t in enumerate(tags):
    ppl = [data["routes"][r]["after"][t]["ppl"] for r in routes]
    off = (j - 0.5) * w
    ax1.bar(x + off, ppl, w, color=["#2b6cb0", "#38a169"][j],
            label={"EN": "英文", "ZH": "中文"}[t])
    for xi, v in zip(x + off, ppl):
        ax1.text(xi, v * 1.12, f"{v:.0f}", ha="center", fontsize=7, rotation=90)
for t, c in zip(tags, ["#2b6cb0", "#38a169"]):
    ax1.axhline(base[t]["ppl"], color=c, ls="--", lw=1.0, alpha=0.7)
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels([rlabels[r] for r in routes], rotation=20, ha="right", fontsize=8)
ax1.set_ylabel("困惑度 ppl（对数坐标）")
ax1.set_title("(a) 各路线端到端困惑度（虚线为基线）")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

# (b) 验证余弦 + 体积占比
cos = [data["routes"][r]["val"]["cosine"] or 0 for r in routes]
size = [data["routes"][r]["size_rel_vs_original"] for r in routes]
ax2.bar(x - w / 2, cos, w, color="#2b6cb0", label="验证集余弦")
ax2b = ax2.twinx()
ax2b.bar(x + w / 2, size, w, color="#dd6b20", label="参数占原嵌入比例")
for xi, v in zip(x - w / 2, cos):
    ax2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)
for xi, v in zip(x + w / 2, size):
    ax2b.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7.5)
ax2.set_xticks(x)
ax2.set_xticklabels([rlabels[r] for r in routes], rotation=20, ha="right", fontsize=8)
ax2.set_ylabel("验证集余弦", color="#2b6cb0")
ax2b.set_ylabel("参数占原嵌入比例", color="#dd6b20")
ax2.set_ylim(-0.1, 0.7)
ax2b.set_ylim(0, 0.4)
ax2.set_title("(b) 拟合余弦与体积占比")
l1, la1 = ax2.get_legend_handles_labels()
l2, la2 = ax2b.get_legend_handles_labels()
ax2.legend(l1 + l2, la1 + la2, frameon=False, fontsize=8, loc="upper left")
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig15_embed_compress.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
