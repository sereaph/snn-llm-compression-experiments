"""E1–E5 配图生成：读 activation_stats.json 等前置结果，输出 figs_report/ 下
fig1_activation、fig2_resolution、fig3_sparsity、fig4_cost、fig5_impl 五张图。
图内中文用 SimHei，负号单独设置；savefig 已包一层以统一 dpi 与紧凑边距。"""
import json, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pathlib

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9
plt.rcParams["axes.linewidth"] = 0.8

import re
_orig_savefig = matplotlib.figure.Figure.savefig


def latin_ticks(fig):
    for a in fig.get_axes():
        for lab in list(a.get_xticklabels()) + list(a.get_yticklabels()):
            t = lab.get_text().strip().replace("%", "").replace("x", "")
            if t and re.fullmatch(r"[0-9.\-]+", t):
                lab.set_fontfamily("Times New Roman")


def _savefig(self, *args, **kwargs):
    latin_ticks(self)
    return _orig_savefig(self, *args, **kwargs)


matplotlib.figure.Figure.savefig = _savefig


DPI = 300
OUT = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\figs_report")
OUT.mkdir(parents=True, exist_ok=True)
ST = json.load(open(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\activation_stats.json", encoding="utf-8"))

L = list(range(28))
neg = [ST[f"L{i:02d}.silu_out"]["frac_neg"] * 100 for i in L]
silu_mr = [ST[f"L{i:02d}.silu_out"]["absmax_over_rms"] for i in L]
down_mr = [ST[f"L{i:02d}.down_proj_in"]["absmax_over_rms"] for i in L]
up_mr = [ST[f"L{i:02d}.up_proj_in"]["absmax_over_rms"] for i in L]
o_mr = [ST[f"L{i:02d}.o_proj_in"]["absmax_over_rms"] for i in L]
rms_silu = [ST[f"L{i:02d}.silu_out"]["rms"] for i in L]

C1, C2, C3, C4 = "#1f4e79", "#c0504d", "#4f81bd", "#77933c"

# ================= 图1 激活分布随层变化 =================
fig, ax = plt.subplots(figsize=(6.0, 2.7))
ax.bar(L, neg, color=C1, alpha=0.75, width=0.7, label="SiLU 输出负值占比")
ax.set_xlabel("Transformer 层序号")
ax.set_ylabel("负值占比 (%)")
ax.set_xlim(-0.8, 27.8)
ax.set_ylim(0, 100)
ax.yaxis.set_major_locator(MaxNLocator(5))
ax.grid(axis="y", ls=":", lw=0.6, color="0.8")
ax.set_axisbelow(True)

ax2 = ax.twinx()
ax2.plot(L, silu_mr, color=C2, lw=1.4, marker="o", ms=2.6, label="SiLU 输出 max/rms")
ax2.plot(L, down_mr, color=C3, lw=1.4, marker="s", ms=2.6, label="down_proj 输入 max/rms")
ax2.plot(L, o_mr, color=C4, lw=1.2, ls="--", label="o_proj 输入 max/rms")
ax2.set_ylabel("动态范围 max/rms")
ax2.set_ylim(0, 60)

h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, 1.22),
          ncol=4, fontsize=7.2, frameon=False, handlelength=1.4, columnspacing=1.2)
fig.tight_layout()
fig.savefig(OUT / "fig1_activation.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# ================= 图2 量化分辨率 =================
T = np.array([4, 8, 16, 32, 64, 128, 256])
fig, ax = plt.subplots(figsize=(5.2, 2.7))
for name, mr, c, m in [("down_proj 输入 (21.2)", 21.2, C3, "o"),
                       ("up_proj 输入 (23.2)", 23.2, C4, "s"),
                       ("o_proj 输入 (10.1)", 10.1, C1, "^")]:
    xs = T if mr > 15 else T[:5]
    ax.plot(xs, xs / mr, marker=m, ms=3.5, lw=1.4, color=c, label=name)
ax.axhline(1, color=C2, ls="--", lw=1.0)
ax.fill_between(T, 0, 1, color=C2, alpha=0.06)
ax.set_xscale("log", base=2)
ax.set_xticks(T)
ax.set_xticklabels([str(t) for t in T])
ax.set_xlabel("时间步 T")
ax.set_ylabel("典型激活可分级的量化级数")
ax.set_ylim(0, 16)
ax.set_xlim(3, 300)
ax.grid(ls=":", lw=0.6, color="0.85")
ax.set_axisbelow(True)
h, lb = ax.get_legend_handles_labels()
thr = ax.plot([], [], color=C2, ls="--", lw=1.0)[0]
ax.legend(h + [thr], lb + ["1 个量化级（信息临界）"],
          loc="upper left", fontsize=7.2, frameon=False)
fig.tight_layout()
fig.savefig(OUT / "fig2_resolution.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# ================= 图3 稀疏度与耗时 =================
sp = np.array([95, 90, 80, 70, 50, 30, 10])
step_ms = np.array([0.032, 0.047, 0.073, 0.470, 0.792, 1.133, 1.480])
T8 = step_ms * 8
dense = 0.158

fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.5))
a1.plot(sp, step_ms, marker="o", color=C1, lw=1.4, ms=4)
a1.axhline(dense, color=C2, ls="--", lw=1.0)
a1.text(88, dense + 0.11, "稠密单次 0.158 ms", color=C2, fontsize=7, ha="left")
a1.set_xlabel("输入稀疏度 (%)")
a1.set_ylabel("单步耗时 (ms)")
a1.invert_xaxis()
a1.set_ylim(0, 1.7)
a1.grid(ls=":", lw=0.6, color="0.85")
a1.set_axisbelow(True)
a1.annotate("缓存断崖\n(204→307 活跃行)", xy=(75, 0.47), xytext=(78, 1.05),
            fontsize=7, color=C2, ha="center",
            arrowprops=dict(arrowstyle="->", color=C2, lw=0.8))

a2.bar(range(len(sp)), T8 / dense, color=[C2 if v > 1 else C4 for v in T8 / dense], width=0.6)
a2.axhline(1, color="black", lw=0.9)
a2.set_xticks(range(len(sp)))
a2.set_xticklabels([f"{int(v)}%" for v in sp], fontsize=7)
a2.set_xlabel("输入稀疏度")
a2.set_ylabel("T=8 总耗时 / 稠密")
a2.set_ylim(0, 90)
a2.grid(axis="y", ls=":", lw=0.6, color="0.85")
a2.set_axisbelow(True)
for i, v in enumerate(T8 / dense):
    a2.text(i, v * 1.12, f"{v:.1f}x", ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig3_sparsity.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# ================= 图4 T·r 代价热力图 =================
Tv = np.array([4, 8, 16, 32, 64])
Rv = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
M = np.outer(Tv, Rv)
fig, ax = plt.subplots(figsize=(4.4, 2.9))
im = ax.imshow(M, cmap="RdYlGn_r", norm=matplotlib.colors.LogNorm(vmin=0.2, vmax=52),
               aspect="auto", origin="lower")
for i in range(len(Tv)):
    for j in range(len(Rv)):
        v = M[i, j]
        ax.text(j, i, f"{v:.2f}x", ha="center", va="center", fontsize=7.4,
                color="white" if v >= 12 else "black")
ax.set_xticks(range(len(Rv)))
ax.set_xticklabels([f"{r:g}" for r in Rv])
ax.set_yticks(range(len(Tv)))
ax.set_yticklabels([str(t) for t in Tv])
ax.set_xlabel("平均发放率 r")
ax.set_ylabel("时间步 T")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("相对稠密 GEMM 的等效工作量", fontsize=7.2)
fig.tight_layout()
fig.savefig(OUT / "fig4_cost.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

# ================= 图5 实现对比 =================
fig, (b1, b2) = plt.subplots(1, 2, figsize=(6.0, 2.5))
names = ["fp32\nLinear", "int8\n动态量化", "popcount\n位打包(T=8)"]
vals = [0.177, 0.239, 1.270]
cols = [C4, "#bfbfbf", C2]
b1.bar(names, vals, color=cols, width=0.55)
b1.set_ylabel("单次前向耗时 (ms)")
b1.set_ylim(0, 1.6)
b1.grid(axis="y", ls=":", lw=0.6, color="0.85")
b1.set_axisbelow(True)
for i, v in enumerate(vals):
    b1.text(i, v + 0.04, f"{v:.3f}", ha="center", fontsize=7.4)
b1.set_title("耗时对比（同一 1024→3072 层）", fontsize=8)

b2.bar(["fp32 权重", "二值位打包"], [12.0, 0.38], color=[C1, C4], width=0.45)
b2.set_ylabel("权重体积 (MB)")
b2.set_ylim(0, 13.5)
b2.grid(axis="y", ls=":", lw=0.6, color="0.85")
b2.set_axisbelow(True)
for i, v in enumerate([12.0, 0.38]):
    b2.text(i, v + 0.45, f"{v:g} MB", ha="center", fontsize=7.4)
b2.text(0.5, 6.5, "压缩 32 倍", ha="center", fontsize=8, color=C2)
b2.set_title("权重内存对比", fontsize=8)
fig.tight_layout()
fig.savefig(OUT / "fig5_impl.png", dpi=DPI, bbox_inches="tight")
plt.close(fig)

print("figs saved:", sorted(p.name for p in OUT.glob("*.png")))
# 校验数据摘要
print("neg mean/min/max", np.mean(neg).round(1), np.min(neg).round(1), np.max(neg).round(1))
print("down_mr mean/max", np.mean(down_mr).round(1), np.max(down_mr).round(1))
print("silu_mr mean/max", np.mean(silu_mr).round(1), np.max(silu_mr).round(1))
print("up_mr mean/max", np.mean(up_mr).round(1), np.max(up_mr).round(1))
print("o_mr mean/max", np.mean(o_mr).round(1), np.max(o_mr).round(1))
