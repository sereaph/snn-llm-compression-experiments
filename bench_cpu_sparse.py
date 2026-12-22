"""E3 CPU 微基准：单 token 一次 GEMM（in=1024, out=3072）在稠密 numpy fp32、
稠密 torch fp32（MKL）与“按活跃输入累加权重行”的脉冲稀疏实现之间的耗时对比，
并给出 T 步率编码的等效工作量判据（T*(1-s) < 1 才可能打赢稠密）。仅打印结果。"""
import numpy as np, time, torch

rng = np.random.default_rng(0)
torch.set_num_threads(8)

IN, OUT = 1024, 3072          # Qwen3-0.6B 的 up_proj 形状
REP = 200

W = rng.standard_normal((OUT, IN), dtype=np.float32)      # 按 out×in 存, 行连续
WT = np.ascontiguousarray(W)
x = rng.standard_normal((1, IN), dtype=np.float32)
xT = np.ascontiguousarray(x[0])

# ---- 1. 稠密 numpy fp32 (单 token) ----
def dense_np():
    return x @ W.T

# ---- 2. 稠密 torch fp32 (MKL) ----
Wt = torch.from_numpy(W)
xt = torch.from_numpy(x)

def dense_torch():
    return torch.mm(xt, Wt.t())

# ---- 3. 脉冲稀疏: W_T[idx].sum(0)  (每步只累加活跃输入对应的行) ----
def sparse_step(k):
    idx = rng.integers(0, IN, k)
    return WT[idx].sum(0)

def bench(fn, rep=REP, warm=20):
    for _ in range(warm): fn()
    t = time.perf_counter()
    for _ in range(rep): fn()
    return (time.perf_counter() - t) / rep

print(f"shape: in={IN} out={OUT}   (单 token 一次 GEMM)\n")
td_np = bench(dense_np)
td_th = bench(dense_torch)
print(f"稠密 numpy fp32 : {td_np*1e3:8.3f} ms   ({2*IN*OUT/td_np/1e9:6.1f} GFLOP/s)")
print(f"稠密 torch fp32 : {td_th*1e3:8.3f} ms   ({2*IN*OUT/td_th/1e9:6.1f} GFLOP/s)")

print(f"\n{'稀疏度':>8}{'活跃输入k':>10}{'单步耗时':>11}{'T=8总耗时':>12}{'vs稠密numpy':>13}")
base = td_np
rows = []
for s in [0.95, 0.9, 0.8, 0.7, 0.5, 0.3, 0.1]:
    k = max(1, int(IN * (1 - s)))
    ts = bench(lambda: sparse_step(k))
    t8 = ts * 8
    print(f"{s*100:7.1f}%{k:10d}{ts*1e3:9.3f}ms{t8*1e3:10.3f}ms{t8/base:12.2f}x")
    rows.append((s, t8))

print("\n[判据] T=8 时脉冲实现要打赢稠密 fp32，需要满足 8*(1-s) < 1，即稀疏度 > 87.5%")
best = min(rows, key=lambda r: r[1])
print(f"[最优测试点] 稀疏度 {best[0]*100:.0f}% 时 T=8 总耗时 = {best[1]*1e3:.3f} ms, 相对稠密 {best[1]/base:.2f}x")

# ---- 4. 模拟真实发放率下的 T 步代价 (rate coding: 每步活跃比例 = r) ----
print("\n[rate coding 代价模型] 相对稠密 GEMM 的等效工作量 = T * r")
print(f"{'T':>4}{'r=0.05':>10}{'r=0.1':>9}{'r=0.2':>9}{'r=0.4':>9}{'r=0.8':>9}")
for T in [4, 8, 16, 32, 64]:
    vals = [f"{T*r:8.2f}x" for r in [0.05, 0.1, 0.2, 0.4, 0.8]]
    print(f"{T:>4}" + "".join(f"{v:>9}" for v in vals))
