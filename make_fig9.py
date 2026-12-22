# -*- coding: utf-8 -*-
"""E12 配图：真实留出样本拟合余弦（数据配方 × 架构）+ 替换后困惑度相对变化。"""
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

data = json.load(open(BASE / "exp_layer_calib.json", encoding="utf-8"))
runs = data["runs"]

archs = ["mlp512", "lr64"]
arch_label = {"mlp512": "MLP-512（从头）", "lr64": "低秩 r=64（SVD）"}
recipes = ["G", "C", "R"]
rec_label = {"G": "标准高斯 N(0,1)", "C": "逐维校准高斯", "R": "真实样本增广"}
colors = {"G": "#718096", "C": "#ed8936", "R": "#2b6cb0"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))

# (a) 真实留出余弦
x = np.arange(len(archs))
w = 0.26
for i, r in enumerate(recipes):
    vals = [runs[f"{a}_{r}"]["real_heldout"]["cosine"] for a in archs]
    bars = ax1.bar(x + (i - 1) * w, vals, w, label=rec_label[r], color=colors[r])
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                 ha="center", fontsize=8)
ax1.set_xticks(x)
ax1.set_xticklabels([arch_label[a] for a in archs])
ax1.set_ylabel("真实留出样本余弦")
ax1.set_ylim(0, 0.8)
ax1.set_title("(a) 不同数据配方在真实激活上的拟合")
ax1.legend(frameon=False, fontsize=8.5)
ax1.grid(alpha=0.25, axis="y")

# (b) 替换后 ppl 相对变化（%）
conds = [("mlp512", "C"), ("mlp512", "R"), ("mlp512", "ctrl"),
         ("lr64", "C"), ("lr64", "R"), ("lr64", "ctrl")]
cond_label = ["MLP 校准", "MLP 真实", "MLP 对照", "低秩 校准", "低秩 真实", "低秩 对照"]
en, zh = [], []
for a, k in conds:
    if k == "ctrl":
        en.append(data["swapped_control"][a]["EN"]["ppl_rel"] * 100)
        zh.append(data["swapped_control"][a]["ZH"]["ppl_rel"] * 100)
    else:
        en.append(data["swapped_trained"][a][k]["EN"]["ppl_rel"] * 100)
        zh.append(data["swapped_trained"][a][k]["ZH"]["ppl_rel"] * 100)
xc = np.arange(len(conds))
w2 = 0.38
ax2.bar(xc - w2 / 2, en, w2, label="EN", color="#2b6cb0")
ax2.bar(xc + w2 / 2, zh, w2, label="ZH", color="#38a169")
ax2.axhline(0, color="gray", lw=0.8)
ax2.set_xticks(xc)
ax2.set_xticklabels(cond_label, rotation=25, ha="right", fontsize=8)
ax2.set_ylabel("困惑度相对变化 / %")
ax2.set_title("(b) 小层替换进模型后的困惑度")
ax2.legend(frameon=False, fontsize=9)
ax2.grid(alpha=0.25, axis="y")

fig.tight_layout()
out = FIG / "fig9_layer_calib.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
