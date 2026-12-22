# -*- coding: utf-8 -*-
"""E10 配图：小层拟合质量随中间维变化 + 替换后困惑度对照。"""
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

# 中文字体
for cand in ["Microsoft YaHei", "SimHei", "SimSun"]:
    if any(cand in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [cand]
        break
plt.rcParams["axes.unicode_minus"] = False

data = json.load(open(BASE / "exp_layer_fit.json", encoding="utf-8"))
ranks = data["ranks"]
hs = [r["h"] for r in ranks]
train_cos = [r["train"]["cosine"] for r in ranks]
val_cos = [r["val"]["cosine"] for r in ranks]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

# 左：拟合余弦
ax1.plot(hs, train_cos, "o-", color="#2b6cb0", label="训练集余弦")
ax1.plot(hs, val_cos, "s--", color="#c53030", label="验证集余弦")
ax1.axhline(0, color="gray", lw=0.8)
ax1.set_xlabel("小层中间维 h")
ax1.set_ylabel("logits 余弦")
ax1.set_title("(a) 随机数据拟合质量")
ax1.set_xticks(hs)
ax1.legend(frameon=False)
ax1.grid(alpha=0.25)

# 右：替换后困惑度
tags = ["EN", "ZH"]
base = [data["baseline_ppl"][t] for t in tags]
trained = [data["swapped_trained"]["by"][t]["ppl_cand"] for t in tags]
control = [data["swapped_control"]["by"][t]["ppl_cand"] for t in tags]
x = np.arange(len(tags))
w = 0.26
ax2.bar(x - w, base, w, label="完整模型基线", color="#718096")
ax2.bar(x, trained, w, label="训练小层 h=512", color="#2b6cb0")
ax2.bar(x + w, control, w, label="未训练对照", color="#ed8936")
ax2.set_xticks(x)
ax2.set_xticklabels(tags)
ax2.set_ylabel("困惑度 ppl")
ax2.set_title("(b) 单层替换后困惑度")
ax2.legend(frameon=False, fontsize=9)
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig7_layer_fit.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
