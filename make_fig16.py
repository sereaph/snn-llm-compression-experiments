# -*- coding: utf-8 -*-
"""E20 配图：小网络代理嵌入蒸馏各路线困惑度（对数）、验证余弦与体积占比。"""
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

data = json.load(open(BASE / "exp_embed_surrogate.json", encoding="utf-8"))
routes = list(data["routes"].keys())
rlabels = {
    "svd_r256": "SVD r256", "hash_mlp": "哈希 MLP 蒸馏",
    "hash_snn": "哈希 SNN 蒸馏", "hash_mlp_untrained": "哈希 MLP 随机",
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
ax1.set_xticklabels([rlabels[r] for r in routes], rotation=18, ha="right", fontsize=8)
ax1.set_ylabel("困惑度 ppl（对数坐标）")
ax1.set_title("(a) 各路线端到端困惑度（虚线为基线）")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

# (b) 验证余弦 + 体积占比
rand = [data["routes"][r]["fit"]["rand_heldout"]["cosine"] or 0 for r in routes]
real = [data["routes"][r]["fit"]["real_tokens"]["cosine"] or 0 for r in routes]
size = [data["routes"][r]["size_rel_vs_original"] for r in routes]
xx = np.arange(len(routes))
ax2.bar(xx - w, rand, w / 2, color="#2b6cb0", label="随机留出余弦")
ax2.bar(xx - w / 2, real, w / 2, color="#63b3ed", label="真实 token 余弦")
ax2b = ax2.twinx()
ax2b.bar(xx + w / 2, size, w, color="#dd6b20", label="参数占原嵌入比例")
for xi, v in zip(xx - w, rand):
    ax2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
for xi, v in zip(xx - w / 2, real):
    ax2.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=7)
for xi, v in zip(xx + w / 2, size):
    ax2b.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
ax2.set_xticks(xx)
ax2.set_xticklabels([rlabels[r] for r in routes], rotation=18, ha="right", fontsize=8)
ax2.set_ylabel("验证余弦", color="#2b6cb0")
ax2b.set_ylabel("参数占原嵌入比例", color="#dd6b20")
ax2.set_ylim(-0.1, 0.8)
ax2b.set_ylim(0, 0.3)
ax2.set_title("(b) 拟合余弦与体积占比")
l1, la1 = ax2.get_legend_handles_labels()
l2, la2 = ax2b.get_legend_handles_labels()
ax2.legend(l1 + l2, la1 + la2, frameon=False, fontsize=8, loc="upper left")
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig16_embed_surrogate.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
