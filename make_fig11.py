# -*- coding: utf-8 -*-
"""E14 配图：各替换臂端到端解码时延 + 困惑度（对数坐标）对照。"""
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

data = json.load(open(BASE / "exp_multilayer.json", encoding="utf-8"))
arms = ["baseline", "last4", "last8", "last14", "first8"]
label = {"baseline": "基线", "last4": "后 4 层", "last8": "后 8 层",
         "last14": "后 14 层", "first8": "前 8 层"}
tags = ["EN", "ZH"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

x = np.arange(len(arms))
w = 0.36
for j, t in enumerate(tags):
    ms = [data["results"][a][t]["decode_ms_median"] for a in arms]
    bars = ax1.bar(x + (j - 0.5) * w, ms, w, label=t,
                   color="#2b6cb0" if t == "EN" else "#38a169")
    for b, v in zip(bars, ms):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}",
                 ha="center", fontsize=8)
ax1.set_xticks(x)
ax1.set_xticklabels([label[a] for a in arms])
ax1.set_ylabel("解码中位时延 / (ms/token)")
ax1.set_ylim(0, 160)
ax1.set_title("(a) 端到端解码时延")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

for j, t in enumerate(tags):
    ppl = [data["results"][a][t]["ppl"] for a in arms]
    bars = ax2.bar(x + (j - 0.5) * w, ppl, w, label=t,
                   color="#2b6cb0" if t == "EN" else "#38a169")
    for b, v in zip(bars, ppl):
        ax2.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.0f}",
                 ha="center", fontsize=7.5)
ax2.set_yscale("log")
ax2.set_xticks(x)
ax2.set_xticklabels([label[a] for a in arms])
ax2.set_ylabel("困惑度 ppl（对数坐标）")
ax2.set_title("(b) 替换后困惑度")
ax2.legend(frameon=False, fontsize=9)
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig11_multilayer.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
