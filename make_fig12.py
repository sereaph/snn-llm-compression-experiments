# -*- coding: utf-8 -*-
"""E15 配图：隔层 vs 连续替换的困惑度（对数）与端到端加速对照。"""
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

data = json.load(open(BASE / "exp_interleave.json", encoding="utf-8"))
res = data["results"]
contig = data["contiguous_e14"]

# 顺序：基线，连续 8，隔层 8，连续 14，隔层 14（奇），隔层 14（偶）
order = ["baseline", "last8", "alt8", "last14", "alt14_odd", "alt14_even"]
src = {"last8": contig["last8"], "last14": contig["last14"]}
label = {"baseline": "基线", "last8": "连续·8层", "alt8": "隔层·8层",
         "last14": "连续·14层", "alt14_odd": "隔层·14(奇)",
         "alt14_even": "隔层·14(偶)"}
tags = ["EN", "ZH"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.4))
x = np.arange(len(order))
w = 0.36
colors = {"EN": "#2b6cb0", "ZH": "#38a169"}

def get(a, t, k):
    if a in src:
        return src[a][t][k]
    return res[a][t][k]

for j, t in enumerate(tags):
    ppl = [get(a, t, "ppl") for a in order]
    bars = ax1.bar(x + (j - 0.5) * w, ppl, w, label=t, color=colors[t])
    for b, v in zip(bars, ppl):
        ax1.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.0f}",
                 ha="center", fontsize=7.5)
ax1.set_yscale("log")
ax1.set_xticks(x)
ax1.set_xticklabels([label[a] for a in order], fontsize=8)
ax1.set_ylabel("困惑度 ppl（对数坐标）")
ax1.set_title("(a) 替换后困惑度：隔层 vs 连续")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

for j, t in enumerate(tags):
    sp = [1.0 if a == "baseline" else get(a, t, "decode_speedup") for a in order]
    bars = ax2.bar(x + (j - 0.5) * w, sp, w, label=t, color=colors[t])
    for b, v in zip(bars, sp):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                 ha="center", fontsize=7.5)
ax2.axhline(1.0, color="gray", ls="--", lw=0.8)
ax2.set_xticks(x)
ax2.set_xticklabels([label[a] for a in order], fontsize=8)
ax2.set_ylabel("解码加速比（相对各自基线）")
ax2.set_ylim(0.9, 1.25)
ax2.set_title("(b) 端到端解码加速")
ax2.legend(frameon=False, fontsize=9)
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig12_interleave.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
