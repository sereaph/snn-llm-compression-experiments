# -*- coding: utf-8 -*-
"""E13 配图：端到端解码时延对照 + FFN 层级微基准（时延与 MAC 占比）。"""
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

data = json.load(open(BASE / "demo_speed_results.json", encoding="utf-8"))
arms = ["baseline", "mlp512", "lr64"]
arm_label = {"baseline": "基线 fp32", "mlp512": "MLP-512 替换", "lr64": "低秩 r=64 替换"}
tags = ["EN", "ZH"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

# (a) 端到端解码中位时延
x = np.arange(len(arms))
w = 0.36
for j, t in enumerate(tags):
    vals = [data["baseline"][t]["decode_ms_median"] if a == "baseline"
            else data["modified"][a][t]["decode_ms_median"] for a in arms]
    bars = ax1.bar(x + (j - 0.5) * w, vals, w, label=t,
                   color="#2b6cb0" if t == "EN" else "#38a169")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}",
                 ha="center", fontsize=8)
ax1.set_xticks(x)
ax1.set_xticklabels([arm_label[a] for a in arms])
ax1.set_ylabel("解码中位时延 / (ms/token)")
ax1.set_ylim(0, 160)
ax1.set_title("(a) 端到端自回归续写时延")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25, axis="y")

# (b) 层级微基准：单次调用时延 + MAC 占比
micro = data["micro"]
names = ["original", "mlp512", "lr64"]
lab = ["原始 FFN", "MLP-512", "低秩 r=64"]
ms = [micro[n]["ms_per_call"] for n in names]
ratio = [micro[n]["mac_ratio_vs_original"] for n in names]
xc = np.arange(len(names))
b1 = ax2.bar(xc - w / 2, ms, w, color="#718096", label="单次调用时延 / ms")
ax2b = ax2.twinx()
b2 = ax2b.bar(xc + w / 2, ratio, w, color="#ed8936", label="MAC 占原始比例")
for b, v in zip(b1, ms):
    ax2.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}",
             ha="center", fontsize=8)
for b, v in zip(b2, ratio):
    ax2b.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.2f}",
              ha="center", fontsize=8, color="#ed8936")
ax2.set_xticks(xc)
ax2.set_xticklabels(lab)
ax2.set_ylabel("FFN 单次调用时延 / ms", color="#718096")
ax2b.set_ylabel("MAC 占原始比例", color="#ed8936")
ax2b.set_ylim(0, 1.1)
ax2.set_title("(b) 替换层级微基准")
l1, lb1 = ax2.get_legend_handles_labels()
l2, lb2 = ax2b.get_legend_handles_labels()
ax2.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8.5, loc="upper right")
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig10_speed_demo.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
