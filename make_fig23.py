# -*- coding: utf-8 -*-
"""E27 配图：隔层蒸馏收缩比扫描——平均层级拟合余弦、端到端 ppl、FFN MAC 占比。"""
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

data = json.load(open(BASE / "exp_interleave_contraction.json", encoding="utf-8"))
ratio_keys = ["r5", "r7", "r10", "r13", "r15", "r17", "r25", "r33"]
ratio_pct = [5, 7, 10, 13, 15, 17, 25, 33]


def mean_cos(name):
    pl = data["routes"][name]["per_layer"]
    vals = [pl[k]["real_heldout"]["cosine"] for k in pl]
    return float(np.mean(vals))


cos = [mean_cos(k) for k in ratio_keys]
ppl_en = [data["routes"][k]["after"]["EN"]["ppl"] for k in ratio_keys]
ppl_zh = [data["routes"][k]["after"]["ZH"]["ppl"] for k in ratio_keys]
mac = [data["routes"][k]["mac_ratio_vs_baseline"] for k in ratio_keys]

base_en = data["baseline"]["EN"]["ppl"]
base_zh = data["baseline"]["ZH"]["ppl"]

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.4))

# (a) 平均层级拟合余弦
ax1.plot(ratio_pct, cos, "o-", color="#2b6cb0", lw=1.6, label="隔层 8 层平均")
for x, v in zip(ratio_pct, cos):
    ax1.text(x, v + 0.012, f"{v:.3f}", ha="center", fontsize=7, color="#2b6cb0")
ax1.set_xlabel("收缩比（小层参数 / 大层 FFN，%）")
ax1.set_ylabel("真实留出余弦（逐层平均）")
ax1.set_title("(a) 层级拟合余弦随收缩比")
ax1.legend(frameon=False, fontsize=9)
ax1.grid(alpha=0.25)
ax1.set_ylim(0, 0.75)

# (b) 端到端 ppl
ax2.plot(ratio_pct, ppl_en, "s-", color="#dd6b20", lw=1.3, label="英文")
ax2.plot(ratio_pct, ppl_zh, "^-", color="#38a169", lw=1.3, label="中文")
ax2.axhline(base_en, color="#dd6b20", ls=":", lw=1.0, alpha=0.6)
ax2.axhline(base_zh, color="#38a169", ls=":", lw=1.0, alpha=0.6)
ax2.set_xlabel("收缩比（小层参数 / 大层 FFN，%）")
ax2.set_ylabel("困惑度 ppl")
ax2.set_title("(b) 端到端困惑度随收缩比")
ax2.legend(frameon=False, fontsize=9)
ax2.grid(alpha=0.25)

# (c) FFN MAC 占比
ax3.plot(ratio_pct, mac, "o-", color="#6b46c1", lw=1.6)
for x, v in zip(ratio_pct, mac):
    ax3.text(x, v + 0.008, f"{v:.3f}", ha="center", fontsize=7, color="#6b46c1")
ax3.axhline(1.0, color="gray", ls=":", lw=1.0, alpha=0.6)
ax3.set_xlabel("收缩比（小层参数 / 大层 FFN，%）")
ax3.set_ylabel("FFN MAC / 基线 FFN MAC")
ax3.set_title("(c) 理论 FFN MAC 占比随收缩比")
ax3.grid(alpha=0.25)
ax3.set_ylim(0.6, 1.05)

fig.tight_layout()
out = FIG / "fig23_interleave_contraction.png"
fig.savefig(out, dpi=300, bbox_inches="tight")
print("saved", out)
