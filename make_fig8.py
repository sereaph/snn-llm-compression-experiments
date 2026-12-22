# -*- coding: utf-8 -*-
"""E11 配图：低秩秩扫描拟合质量 + 替换后困惑度对照。"""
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

data = json.load(open(BASE / "exp_layer_prune.json", encoding="utf-8"))
ranks = [r["r"] for r in data["ranks"]]
pre = [r["pre_finetune"]["val"]["cosine"] for r in data["ranks"]]
post = [r["post_finetune"]["val"]["cosine"] for r in data["ranks"]]
energy = [np.mean(list(r["svd_energy"].values())) for r in data["ranks"]]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

ax1.plot(ranks, pre, "s--", color="#718096", label="SVD 截断（未微调）验证余弦")
ax1.plot(ranks, post, "o-", color="#2b6cb0", label="SVD + 微调验证余弦")
ax1b = ax1.twinx()
ax1b.plot(ranks, energy, "^:", color="#c53030", label="保留奇异值能量（均值）")
ax1b.set_ylabel("保留能量占比", color="#c53030")
ax1b.set_ylim(0, 1)
ax1.axhline(0, color="gray", lw=0.8)
ax1.set_xlabel("截断秩 r")
ax1.set_ylabel("logits 余弦")
ax1.set_title("(a) 低秩拟合质量与保留能量")
ax1.set_xticks(ranks)
l1, lb1 = ax1.get_legend_handles_labels()
l2, lb2 = ax1b.get_legend_handles_labels()
ax1.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=8.5)
ax1.grid(alpha=0.25)

tags = ["EN", "ZH"]
base = [data["baseline_ppl"][t] for t in tags]
trained = [data["swapped_trained"]["by"][t]["ppl_cand"] for t in tags]
control = [data["swapped_control"]["by"][t]["ppl_cand"] for t in tags]
x = np.arange(len(tags))
w = 0.26
ax2.bar(x - w, base, w, label="完整模型基线", color="#718096")
ax2.bar(x, trained, w, label="微调低秩小层 r=64", color="#2b6cb0")
ax2.bar(x + w, control, w, label="未微调 SVD 对照", color="#ed8936")
ax2.set_xticks(x)
ax2.set_xticklabels(tags)
ax2.set_ylabel("困惑度 ppl")
ax2.set_title("(b) 单层替换后困惑度")
ax2.legend(frameon=False, fontsize=9)
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig8_layer_prune.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
