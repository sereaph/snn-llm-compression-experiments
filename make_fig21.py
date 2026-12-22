# -*- coding: utf-8 -*-
"""E25 配图：收缩比（小层/大层参数）扫描——拟合余弦、端到端 ppl 与层级提速。"""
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

data = json.load(open(BASE / "exp_contraction.json", encoding="utf-8"))
order = ["r5", "r10", "r17", "r25", "r33"]
routes = data["routes"]
ratio = [routes[n]["param_ratio"] * 100 for n in order]
cos = [routes[n]["real_heldout"]["cosine"] or 0 for n in order]
en = [routes[n]["after"]["EN"]["ppl"] for n in order]
zh = [routes[n]["after"]["ZH"]["ppl"] for n in order]
sp = [routes[n]["microbench_speedup_vs_baseline"] for n in order]
mac = [routes[n]["mac"] for n in order]
base_en = data["baseline"]["EN"]["ppl"]
base_zh = data["baseline"]["ZH"]["ppl"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.6))

ax1.plot(ratio, cos, "o-", color="#dd6b20", lw=1.6, label="真实留出余弦")
for x, v in zip(ratio, cos):
    ax1.text(x, v + 0.015, f"{v:.3f}", ha="center", fontsize=8, color="#dd6b20")
ax1.set_xlabel("收缩比（小层参数 / 大层 FFN 参数，%）")
ax1.set_ylabel("拟合余弦", color="#dd6b20")
ax1.set_ylim(0, 0.65)
ax1b = ax1.twinx()
ax1b.plot(ratio, en, "s--", color="#2b6cb0", lw=1.3, label="英文 ppl")
ax1b.plot(ratio, zh, "^--", color="#38a169", lw=1.3, label="中文 ppl")
ax1b.axhline(base_en, color="#2b6cb0", ls=":", lw=1.0, alpha=0.7)
ax1b.axhline(base_zh, color="#38a169", ls=":", lw=1.0, alpha=0.7)
ax1b.set_ylabel("困惑度 ppl")
ax1b.set_ylim(70, 115)
ax1.set_title("(a) 拟合余弦与端到端困惑度随收缩比")
l1, la1 = ax1.get_legend_handles_labels()
l2, la2 = ax1b.get_legend_handles_labels()
ax1.legend(l1 + l2, la1 + la2, frameon=False, fontsize=7.5, ncol=2, loc="lower right")
ax1.grid(alpha=0.25)

ax2.bar([x - 0.6 for x in ratio], sp, width=1.2, color="#805ad5", label="层级提速（×）")
for x, v in zip(ratio, sp):
    ax2.text(x - 0.6, v + 0.5, f"{v:.1f}×", ha="center", fontsize=8, color="#805ad5")
ax2.set_xlabel("收缩比（小层参数 / 大层 FFN 参数，%）")
ax2.set_ylabel("层级提速（倍）", color="#805ad5")
ax2.set_ylim(0, 28)
ax2c = ax2.twinx()
ax2c.plot(ratio, np.array(mac) / 1e6, "o-", color="#2b6cb0", lw=1.3, label="小层 MAC（M）")
for x, v in zip(ratio, mac):
    ax2c.text(x, v / 1e6 + 0.12, f"{v/1e6:.2f}", ha="center", fontsize=7.5, color="#2b6cb0")
ax2c.set_ylabel("MAC（百万）", color="#2b6cb0")
ax2c.set_ylim(0, 3.6)
ax2.set_title("(b) 层级提速与 MAC 随收缩比")
l3, la3 = ax2.get_legend_handles_labels()
l4, la4 = ax2c.get_legend_handles_labels()
ax2.legend(l3 + l4, la3 + la4, frameon=False, fontsize=7.5, loc="upper right")
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig21_contraction.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
