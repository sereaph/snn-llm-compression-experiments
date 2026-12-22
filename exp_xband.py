# -*- coding: utf-8 -*-
"""
实验 E8：X 型双对角带状剪枝（放粗带宽，置零条目凑到总量约 25%，剩余约 3/4）
掩码（归一化坐标 u=i/(m-1), v=j/(n-1)）：
  主带 |u-v| <= b；反对角带 |u+v-1| <= b；带内置零。
口径：不重训；保形置零测前向精度（置零权重不参与贡献，等价于未重训剪枝的前向行为）。
局限：稠密布局下权重字节数未减少；物理内缩/稀疏存储的体积与 GEMM 收益未测。
"""
import json, time, math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
torch.set_num_threads(8)
torch.manual_seed(0)

CONTEXTS = {
    "EN": ("The purpose of this document is to explore whether a pretrained transformer "
           "language model can be converted into a spiking neural network by mapping "
           "fixed activations onto spike rates."),
    "ZH": ("本文将考察一个预训练语言模型能否通过把固定激活映射为脉冲发放率的方式，"
           "被转换为脉冲神经网络。"),
}

print("loading model (eager) ...")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
V = model.config.vocab_size
ce = torch.nn.CrossEntropyLoss()


def forward(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    lg = out.logits[0, -1].detach().float()
    loss = ce(out.logits[:, :-1, :].reshape(-1, V), ids[:, 1:].reshape(-1)).item()
    top1 = int(lg.argmax())
    top5 = [int(x) for x in torch.topk(lg, 5).indices]
    return {"logits": lg.numpy(), "loss": loss, "ppl": math.exp(loss),
            "top1": top1, "top5": top5}


def compare(base, cand):
    bl, cl = torch.from_numpy(base["logits"]), torch.from_numpy(cand["logits"])
    diff = (cl - bl).abs()
    return {
        "ppl_base": base["ppl"], "ppl_cand": cand["ppl"],
        "ppl_delta": cand["ppl"] - base["ppl"],
        "ppl_rel": (cand["ppl"] - base["ppl"]) / base["ppl"],
        "top1_same": bool(cand["top1"] == base["top1"]),
        "top5_overlap": len(set(cand["top5"]) & set(base["top5"])) / 5,
        "cosine": F.cosine_similarity(bl, cl, dim=0).item(),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "base_top1": tok.decode([base["top1"]]),
        "cand_top1": tok.decode([cand["top1"]]),
        "base_top5": [tok.decode([t]) for t in base["top5"]],
        "cand_top5": [tok.decode([t]) for t in cand["top5"]],
    }


# ---------- 形状层面二分带宽 b，使置零占比 ≈25% ----------
def band_fraction_square(b, n=1024):
    i = np.arange(n) / (n - 1)
    U, Vv = np.meshgrid(i, i, indexing="ij")
    mask = (np.abs(U - Vv) <= b) | (np.abs(U + Vv - 1) <= b)
    return mask.mean()

lo, hi = 0.0, 0.2
for _ in range(30):
    mid = (lo + hi) / 2
    if band_fraction_square(mid) < 0.25:
        lo = mid
    else:
        hi = mid
B = (lo + hi) / 2
print(f"选定带宽 b={B:.4f}（方形网格置零占比 {band_fraction_square(B)*100:.2f}%）")


def apply_band(param, b):
    """对 W[m,n] 行向施加 X 双对角带内置零，返回置零条目数。"""
    m, n = param.shape
    v = np.arange(n) / (n - 1)
    zeroed = 0
    with torch.no_grad():
        w = param.detach().cpu().numpy()
        for i in range(m):
            u = i / (m - 1)
            mask = (np.abs(u - v) <= b) | (np.abs(u + v - 1) <= b)
            zeroed += int(mask.sum())
            w[i, mask] = 0.0
        param.copy_(torch.from_numpy(w))
    return zeroed


# ---------- 基线 ----------
baseline = {}
print("\n===== 基线 =====")
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    baseline[tag] = forward(ids)
    dt = (time.perf_counter() - t0) * 1000
    b = baseline[tag]
    print(f"  {tag}  {dt:.1f} ms  ppl={b['ppl']:.4f}  top1={b['top1']!r}")

# ---------- 施加 X 带状掩码 ----------
print("\n===== 施加 X 双对角带状掩码 =====")
total_params = 0
total_zeroed = 0
per_module = {}
for name, param in model.named_parameters():
    if param.ndim != 2:
        continue
    cnt = param.numel()
    total_params += cnt
    z = apply_band(param, B)
    total_zeroed += z
    key = name.split(".")[1] if name.startswith("model.layers") else "embed"
    per_module.setdefault(key, [0, 0])
    per_module[key][0] += z
    per_module[key][1] += cnt

print(f"  置零 {total_zeroed:,} / {total_params:,} = {total_zeroed/total_params*100:.2f}%")
print(f"  剩余参数比例 {(1-total_zeroed/total_params)*100:.2f}%")

variant = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    variant[tag] = forward(ids)
    dt = (time.perf_counter() - t0) * 1000
    cmpv = compare(baseline[tag], variant[tag])
    cmpv["latency_ms"] = dt
    variant[tag] = cmpv
    print(f"  {tag}  {dt:.1f} ms  ppl={variant[tag]['ppl_cand']:.4f}"
          f"（Δ{cmpv['ppl_delta']:+.4f}, {cmpv['ppl_rel']*100:+.1f}%）  "
          f"top1 一致={cmpv['top1_same']}  top5 重叠={cmpv['top5_overlap']*100:.0f}%  "
          f"余弦={cmpv['cosine']:.6f}  max|Δ|={cmpv['max_abs_diff']:.3e}")

results = {
    "bandwidth_b": B,
    "mask_definition": "main |u-v|<=b OR anti |u+v-1|<=b, u=i/(m-1), v=j/(n-1)",
    "total_params": total_params,
    "total_zeroed": total_zeroed,
    "zeroed_fraction": total_zeroed / total_params,
    "remaining_fraction": 1 - total_zeroed / total_params,
    "per_module": {k: {"zeroed": z, "params": c, "fraction": z / c}
                   for k, (z, c) in per_module.items()},
    "baseline_ppl": {t: baseline[t]["ppl"] for t in baseline},
    "variant_xband": variant,
    "limitation": "保形置零；稠密布局权重字节未减少，物理内缩与稀疏存储的体积/GEMM 收益未测；未重训。",
}

OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_xband_results.json"
json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
