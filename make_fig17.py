# -*- coding: utf-8 -*-
"""E21 配图：可逆 iNN 代理各路线端到端困惑度、拟合余弦与头级旁路 top5。"""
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

data = json.load(open(BASE / "exp_embed_inn.json", encoding="utf-8"))
routes = list(data["routes"].keys())
rlabels = {
    "svd_r256": "SVD r256", "inn_coupling": "INN 耦合",
    "hash_mlp": "HashMLP", "inn_untrained": "INN 随机",
}
base = data["baseline"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))
x = np.arange(len(routes))
w = 0.36

# (a) ppl 对数
for j, t in enumerate(["EN", "ZH"]):
    ppl = [data["routes"][r]["after"][t]["ppl"] for r in routes]
    off = (j - 0.5) * w
    ax1.bar(x + off, ppl, w, color=["#2b6cb0", "#38a169"][j],
            label={"EN": "英文", "ZH": "中文"}[t])
    for xi, v in zip(x + off, ppl):
        ax1.text(xi, v * 1.12, f"{v:.0f}", ha="center", fontsize=7, rotation=90)
for t, c in zip(["EN", "ZH"], ["#2b6cb0", "#38a169"]):
    ax1.axhline(base[t]["ppl"], color=c, ls="--", lw=1.0, alpha=0.7)
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels([rlabels[r] for r in routes], rotation=18, ha="right", fontsize=8)
ax1.set_ylabel("困惑度 ppl（对数坐标）")
ax1.set_title("(a) 各路线端到端困惑度（虚线为基线）")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

# (b) 拟合余弦 + 头级旁路 top5
fit_r = [data["routes"][r]["fit"]["rand_heldout"]["cosine"] or 0 for r in routes]
fit_l = [data["routes"][r]["fit"]["real_tokens"]["cosine"] or 0 for r in routes]
bp_r = [data["routes"][r]["head_bypass"]["rand_heldout"]["top5_overlap"] for r in routes]
bp_l = [data["routes"][r]["head_bypass"]["real_tokens"]["top5_overlap"] for r in routes]
xx = np.arange(len(routes))
bw = 0.2
ax2.bar(xx - 1.5 * bw, fit_r, bw, color="#2b6cb0", label="拟合余弦·随机")
ax2.bar(xx - 0.5 * bw, fit_l, bw, color="#63b3ed", label="拟合余弦·真实")
ax2.bar(xx + 0.5 * bw, bp_r, bw, color="#dd6b20", label="旁路 top5·随机")
ax2.bar(xx + 1.5 * bw, bp_l, bw, color="#ed8936", label="旁路 top5·真实")
for xi, vals in zip(xx, zip(fit_r, fit_l, bp_r, bp_l)):
    for k, v in enumerate(vals):
        ax2.text(xi + (k - 1.5) * bw, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
ax2.set_xticks(xx)
ax2.set_xticklabels([rlabels[r] for r in routes], rotation=18, ha="right", fontsize=8)
ax2.set_ylabel("余弦 / top5 重叠")
ax2.set_ylim(-0.05, 0.8)
ax2.set_title("(b) 拟合余弦与头级旁路 top5（不经主干）")
ax2.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper right")
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig17_embed_inn.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
