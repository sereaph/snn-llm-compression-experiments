# -*- coding: utf-8 -*-
"""
实验 E37a：1.7B 共享嵌入表离线画像（免语料）。

目的：在 E19–E22 已证“替换式嵌入压缩走死”的基础上，从嵌入/词表侧找尚未验证的
压缩杠杆。本脚本只做离线统计，不加载整网、不训练、不依赖训练语料：

1. 核对 lm_head 与输入嵌入是否 tied（同权）；
2. 对嵌入矩阵做 SVD 秩扫描：累积能量、固定提示词真实 token 的重建余弦、
   低秩因子参数量 / bf16 权重体积 / 输出头 MAC 账；
3. 全词表近邻余弦分布，统计近重复（高余弦）token 比例，给出词表合并潜力的
   初步上界（不做贪心聚类，合并质量需语料验证）。

口径与局限：
- 仅从 safetensors 读取嵌入矩阵，教师整网不驻留；CPU fp32 统计。
- 重建余弦只在两条固定提示词的少量真实 token 上测，单次测量；未见 token 与
  跨文本泛化未验。
- 近邻余弦高只代表嵌入向量接近，不等于可安全合并 token；合并对 LM 质量的影响
  必须在导入语料后做端到端评测。
"""
import gc
import json
import pathlib
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_e37_embed_profile.json"

torch.set_num_threads(8)
torch.manual_seed(0)

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

RANKS = [32, 64, 128, 192, 256, 384, 512, 768, 1024]
NN_CHUNK = 4096
NN_THRESHOLDS = [0.90, 0.95, 0.97, 0.99]


def load_tensor(shard: pathlib.Path, key: str) -> torch.Tensor:
    with safe_open(shard, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def recon_metrics(E: torch.Tensor, ids: torch.Tensor, U: torch.Tensor,
                  S: torch.Tensor, Vh: torch.Tensor, r: int) -> dict:
    Ar = U[:, :r] * S[:r].unsqueeze(0)      # [V, r]
    Br = Vh[:r, :]                          # [r, d]
    approx = Ar[ids] @ Br
    target = E[ids]
    m = torch.isfinite(approx).all(dim=1) & torch.isfinite(target).all(dim=1)
    approx, target = approx[m], target[m]
    if approx.shape[0] == 0:
        return {"cosine": None, "rel_l2": None, "n": 0}
    cos = F.cosine_similarity(approx, target, dim=1).mean().item()
    rel_l2 = ((approx - target).norm(dim=1) /
              target.norm(dim=1).clamp_min(1e-9)).mean().item()
    return {"cosine": cos, "rel_l2": rel_l2, "n": int(approx.shape[0])}


def main():
    t0 = time.perf_counter()
    idx = json.load(open(pathlib.Path(MP) / "model.safetensors.index.json",
                         encoding="utf-8"))["weight_map"]
    embed_shard = pathlib.Path(MP) / idx["model.embed_tokens.weight"]
    head_shard = pathlib.Path(MP) / idx["lm_head.weight"]

    print("loading embed_tokens.weight ...")
    E = load_tensor(embed_shard, "model.embed_tokens.weight").float()
    V, d = E.shape

    # 核对 lm_head 是否与嵌入同权（tied）
    head = load_tensor(head_shard, "lm_head.weight").float()
    tied = bool(torch.equal(E, head))
    max_diff = float((E - head).abs().max().item())
    head_close = bool(torch.allclose(E, head, atol=1e-6))
    del head
    gc.collect()

    print(f"vocab={V}, hidden={d}, embed params={E.numel():,}, "
          f"tied={tied}, allclose={head_close}, max_diff={max_diff:.2e}")

    # 真实 token（两条固定提示词）
    tok = AutoTokenizer.from_pretrained(MP)
    uniq = torch.unique(torch.cat([
        tok(text, return_tensors="pt").input_ids[0]
        for text in PROMPTS.values()]))
    print(f"unique real tokens={len(uniq)}")

    # ---------------- SVD 秩扫描 ----------------
    print("running SVD (CPU fp32) ...")
    svd_t0 = time.perf_counter()
    U, S, Vh = torch.linalg.svd(E, full_matrices=False)
    svd_wall = time.perf_counter() - svd_t0
    print(f"SVD done in {svd_wall:.1f}s; singular values shape={tuple(S.shape)}")

    energy_all = float((S ** 2).sum().item())
    rank_rows = []
    for r in RANKS:
        energy = float((S[:r] ** 2).sum().item()) / energy_all
        met = recon_metrics(E, uniq, U, S, Vh, r)
        params = V * r + r * d
        head_mac_orig = V * d
        head_mac_low = V * r + r * d
        rank_rows.append({
            "rank": r,
            "retained_energy": energy,
            "recon_cosine": met["cosine"],
            "recon_rel_l2": met["rel_l2"],
            "recon_n": met["n"],
            "params": params,
            "params_rel_vs_embed": params / E.numel(),
            "bf16_mb": round(params * 2 / 1e6, 2),
            "head_mac_orig": head_mac_orig,
            "head_mac_low": head_mac_low,
            "head_mac_reduction": 1 - head_mac_low / head_mac_orig,
        })
        print(f"  r={r:4d} energy={energy:.3f} cos={met['cosine']} "
              f"params={params:,} headMAC×{head_mac_low / head_mac_orig:.3f}")

    # 参考秩处的累积能量（便于定位低秩冗余拐点）
    energy_curve = {str(r): float((S[:r] ** 2).sum().item()) / energy_all
                    for r in [16, 32, 64, 128, 256, 512, 1024, 1536, 2048]}

    # ---------------- 全词表近邻余弦分布 ----------------
    print("computing nearest-neighbor cosine (chunked) ...")
    En = F.normalize(E, dim=1)
    nn_cos = torch.empty(V, dtype=torch.float32)
    t_nn = time.perf_counter()
    for start in range(0, V, NN_CHUNK):
        end = min(start + NN_CHUNK, V)
        sim = En[start:end] @ En.T
        # 屏蔽自身（对角列号对应原始行号）
        row_idx = torch.arange(start, end)
        sim[torch.arange(end - start), row_idx] = -float("inf")
        nn_cos[start:end] = sim.max(dim=1).values
    nn_wall = time.perf_counter() - t_nn

    thr_counts = {f">{t}": int((nn_cos > t).sum().item()) for t in NN_THRESHOLDS}
    nn_summary = {
        "nn_wall_s": round(nn_wall, 2),
        "mean": float(nn_cos.mean().item()),
        "median": float(nn_cos.median().item()),
        "p10": float(nn_cos.quantile(0.10).item()),
        "p90": float(nn_cos.quantile(0.90).item()),
        "max": float(nn_cos.max().item()),
        "threshold_counts": thr_counts,
        "threshold_frac": {k: v / V for k, v in thr_counts.items()},
    }
    print(f"NN done in {nn_wall:.1f}s; mean={nn_summary['mean']:.4f} "
          f"median={nn_summary['median']:.4f}")
    for t in NN_THRESHOLDS:
        print(f"  cos>{t}: {thr_counts[f'>{t}']} ({nn_summary['threshold_frac'][f'>{t}']:.3f})")

    # ---------------- 资源基线账 ----------------
    total_params = 1_720_574_976  # E28 实测 1.7B 全模型
    embed_params = E.numel()
    report = {
        "model_path": MP,
        "device": "cpu",
        "dtype": "fp32 (statistics); teacher not resident",
        "config": {"vocab_size": V, "hidden_size": d,
                   "num_hidden_layers": 28, "intermediate_size": 6144},
        "tie_check": {"tied_equal": tied, "head_allclose": head_close,
                      "max_abs_diff": max_diff,
                      "note": "embed_tokens 与 lm_head 逐元素相同（tied）；展平余弦受大向量归约数值误差影响，不引用"},
        "embed_params": embed_params,
        "embed_bf16_mb": round(embed_params * 2 / 1e6, 2),
        "embed_frac_of_total": embed_params / total_params,
        "total_params_ref": total_params,
        "real_token_count": int(len(uniq)),
        "ranks": RANKS,
        "rank_scan": rank_rows,
        "energy_curve": energy_curve,
        "nearest_neighbor": nn_summary,
        "svd_wall_s": round(svd_wall, 2),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "limitations": [
            "重建余弦仅在两条固定提示词的少量真实 token 上单次测量，未见 token 与跨文本泛化未验",
            "近邻高余弦只代表向量接近，不等于可安全合并 token；合并对 LM 质量的影响需导入语料后端到端评测",
            "本脚本不训练、不整网前向；嵌入查表不耗 GEMM 算力，低秩只减输出头 GEMM 与权重体积",
        ],
    }
    json.dump(report, open(OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\nsaved", OUT)
    print(f"total wall {report['total_wall_s']}s")


if __name__ == "__main__":
    main()
