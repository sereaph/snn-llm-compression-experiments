"""E5 CPU 微基准：稠密 fp32 Linear vs int8 动态量化 vs 位打包 popcount 脉冲实现，
比较单步与 T=8 累计耗时，并给出权重内存占用（fp32 → 位打包）。仅打印结果。"""
import numpy as np, time, torch, torch.nn as nn

rng = np.random.default_rng(1)
IN, OUT, REP = 1024, 3072, 100

def bench(fn, rep=REP, warm=15):
    for _ in range(warm): fn()
    t = time.perf_counter()
    for _ in range(rep): fn()
    return (time.perf_counter() - t) / rep

x = rng.standard_normal((1, IN), dtype=np.float32)
W = rng.standard_normal((OUT, IN), dtype=np.float32)

# --- 基线 A: 稠密 fp32 (torch MKL) ---
Wt = torch.from_numpy(W); xt = torch.from_numpy(x)
lin = nn.Linear(IN, OUT, bias=False)
with torch.no_grad(): lin.weight.copy_(Wt)
t_fp32 = bench(lambda: lin(xt))

# --- 基线 B: int8 动态量化 ---
qlin = torch.ao.quantization.quantize_dynamic(lin, {nn.Linear}, dtype=torch.qint8)
t_int8 = bench(lambda: qlin(xt))
print(f"稠密 fp32 Linear : {t_fp32*1e3:8.3f} ms")
print(f"int8 动态量化    : {t_int8*1e3:8.3f} ms   ({t_fp32/t_int8:.2f}x vs fp32)")

# --- 位打包 popcount 内核 (二值权重 + 脉冲输入, XNOR-popcount) ---
Wbin = (rng.random((OUT, IN)) > 0.5).astype(np.uint32)      # 二值权重 (需训练得到)
NB = IN // 32
sh = np.arange(32, dtype=np.uint32)
Wpack = (Wbin.reshape(OUT, NB, 32) << sh).sum(-1).astype(np.uint32)   # (OUT, NB)

def make_spike_bits(rate):
    b = (rng.random(IN) < rate).astype(np.uint32)
    return (b.reshape(NB, 32) << sh).sum(-1).astype(np.uint32)

def popcount_step(bits):
    return np.bitwise_count(Wpack & bits).sum(axis=1)

print(f"\n{'每步发放率':>10}{'活跃脉冲数':>11}{'单步耗时':>11}{'T=8总耗时':>12}{'vs fp32':>9}{'vs int8':>9}")
for rate in [0.4, 0.2, 0.1, 0.05, 0.02]:
    bits = make_spike_bits(rate)
    ts = bench(lambda: popcount_step(bits), rep=REP)
    t8 = ts * 8
    print(f"{rate:9.2f}{int(rate*IN):11d}{ts*1e3:9.3f}ms{t8*1e3:10.3f}ms{t8/t_fp32:8.2f}x{t8/t_int8:8.2f}x")

# 稠密(全 1) 位打包: 相当于无稀疏时的上限
bits_full = np.full(NB, 0xFFFFFFFF, dtype=np.uint32)
ts_full = bench(lambda: popcount_step(bits_full), rep=REP)
print(f"\n全激活(无稀疏) 单步 {ts_full*1e3:.3f} ms, T=8 = {ts_full*8*1e3:.3f} ms"
      f"  ({ts_full*8/t_fp32:.2f}x vs fp32, {ts_full*8/t_int8:.2f}x vs int8)")
print(f"权重内存: fp32 {W.nbytes/1024**2:.1f} MB  ->  位打包 {Wpack.nbytes/1024**2:.2f} MB"
      f"  (压缩 {W.nbytes/Wpack.nbytes:.0f}x)")
