# -*- coding: utf-8 -*-
"""E26 配图：跨层普适性 + 拐点加密扫描——拟合余弦、端到端 ppl、层级提速随收缩比。"""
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

data = json.load(open(BASE / "exp_contraction2.json", encoding="utf-8"))
layers = ["13", "20"]
labels = {"13": "第 13 层", "20": "第 20 层"}
colors = {"13": "#2b6cb0", "20": "#dd6b20"}

ratio_keys = ["r5", "r7", "r10", "r13", "r15", "r17", "r25", "r33"]
ratio_pct = [5, 7, 10, 13, 15, 17, 25, 33]

def arm(layer, key, field=None):
    d = data["routes"][layer]["routes"][key]
    if field is None:
        return d
    return d[field]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))

# (a) 拟合余弦
for L in layers:
    cos = [arm(L, k)["real_heldout"]["cosine"] or 0 for k in ratio_keys]
    ax1.plot(ratio_pct, cos, "o-", color=colors[L], lw=1.6, label=labels[L])
    for x, v in zip(ratio_pct, cos):
        ax1.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=7, color=colors[L])
ax1.set_xlabel("收缩比（小层参数 / 大层 FFN，%）")
ax1.set_ylabel("真实留出余弦")
ax1.set_title("(a) 拟合余弦随收缩比（两层位）")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25)
ax1.set_ylim(0, 0.75)

# (b) 端到端 ppl
markers = {"EN": "s", "ZH": "^"}
lstyle = {"13": "-", "20": "--"}
for L in layers:
    for t in ["EN", "ZH"]:
        ppl = [arm(L, k)["after"][t]["ppl"] for k in ratio_keys]
        ax2.plot(ratio_pct, ppl, marker=markers[t], ls=lstyle[L], color=colors[L],
                 lw=1.3, label=f"{labels[L]} {'英文' if t=='EN' else '中文'}")
base_en = data["routes"]["13"]["baseline"]["EN"]["ppl"]
base_zh = data["routes"]["13"]["baseline"]["ZH"]["ppl"]
ax2.axhline(base_en, color="#2b6cb0", ls=":", lw=1.0, alpha=0.6)
ax2.axhline(base_zh, color="#38a169", ls=":", lw=1.0, alpha=0.6)
ax2.set_xlabel("收缩比（小层参数 / 大层 FFN，%）")
ax2.set_ylabel("困惑度 ppl")
ax2.set_title("(b) 端到端困惑度随收缩比")
ax2.legend(frameon=False, fontsize=7, ncol=2)
ax2.grid(alpha=0.25)

# (c) 层级提速
for L in layers:
    sp = [arm(L, k)["microbench_speedup_vs_baseline"] for k in ratio_keys]
    ax3.plot(ratio_pct, sp, "o-", color=colors[L], lw=1.6, label=labels[L])
    for x, v in zip(ratio_pct, sp):
        ax3.text(x, v + 0.6, f"{v:.1f}", ha="center", fontsize=7, color=colors[L])
ax3.set_xlabel("收缩比（小层参数 / 大层 FFN，%）")
ax3.set_ylabel("层级提速（倍）")
ax3.set_title("(c) 层级提速随收缩比")
ax3.legend(frameon=False, fontsize=9)
ax3.grid(alpha=0.25)
ax3.set_ylim(0, 32)

fig.tight_layout()
out = FIG / "fig22_contraction2.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
