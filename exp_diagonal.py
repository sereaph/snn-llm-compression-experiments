# -*- coding: utf-8 -*-
"""
实验三：矩阵对角置零消融
变体 A —— 权重矩阵对角：每个线性层 W[out,in] 令 W[i,i]=0（非方阵取较短边长）。
变体 B —— 注意力分数矩阵对角：每层每头 QK^T 中 i=j 位置置 -inf，屏蔽自连接。
基线：完整模型首次前向。指标：困惑度、top-1/top-5 一致率、logits 余弦与绝对差。
"""
import json, time, math
import numpy as np
import torch
import torch.nn.functional as F
import transformers.models.qwen3.modeling_qwen3 as qm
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

apply_rotary_pos_emb = qm.apply_rotary_pos_emb
repeat_kv = qm.repeat_kv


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


# ---------------- 基线 ----------------
baseline = {}
print("\n===== 基线 =====")
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    baseline[tag] = forward(ids)
    dt = (time.perf_counter() - t0) * 1000
    b = baseline[tag]
    print(f"  {tag}  {dt:.1f} ms  ppl={b['ppl']:.4f}  top1={b['top1']!r}")

results = {"baseline_ppl": {t: baseline[t]["ppl"] for t in baseline}}

# ---------------- 变体 B：注意力对角掩码（先做，避免被 A 污染） ----------------
print("\n===== 变体 B：注意力分数矩阵对角掩码 =====")


def masked_forward(attn, hidden_states, position_embeddings, attention_mask,
                   past_key_values=None, **kwargs):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, attn.layer_idx)
    key_states = repeat_kv(k, attn.num_key_value_groups)
    value_states = repeat_kv(v, attn.num_key_value_groups)
    scores = torch.matmul(q, key_states.transpose(2, 3)) * attn.scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    L = scores.shape[-1]
    diag = torch.zeros(L, L, dtype=scores.dtype, device=scores.device)
    diag[torch.arange(L), torch.arange(L)] = float("-inf")
    scores = scores + diag
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    weights = F.dropout(weights, p=0.0, training=attn.training)
    out = torch.matmul(weights, value_states).transpose(1, 2).contiguous()
    out = out.reshape(*input_shape, -1).contiguous()
    out = attn.o_proj(out)
    return out, weights


saved_forwards = []
for layer in model.model.layers:
    attn = layer.self_attn
    saved_forwards.append(attn.forward)

    def _patched(hidden_states, attention_mask, position_embeddings, past_key_values=None,
                 _attn=attn, **kwargs):
        return masked_forward(_attn, hidden_states, position_embeddings, attention_mask,
                              past_key_values=past_key_values, **kwargs)

    attn.forward = _patched

variantB = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    variantB[tag] = forward(ids)
    dt = (time.perf_counter() - t0) * 1000
    cmpB = compare(baseline[tag], variantB[tag])
    cmpB["latency_ms"] = dt
    results.setdefault("variant_B", {})[tag] = cmpB
    print(f"  {tag}  {dt:.1f} ms  ppl={variantB[tag]['ppl']:.4f}（Δ{cmpB['ppl_delta']:+.4f}, "
          f"{cmpB['ppl_rel']*100:+.1f}%）  top1 一致={cmpB['top1_same']}  "
          f"top5 重叠={cmpB['top5_overlap']*100:.0f}%  余弦={cmpB['cosine']:.6f}  "
          f"max|Δ|={cmpB['max_abs_diff']:.3e}")

for layer, fwd in zip(model.model.layers, saved_forwards):
    layer.self_attn.forward = fwd

# ---------------- 变体 A：权重对角置零 ----------------
print("\n===== 变体 A：权重矩阵对角置零 =====")
zeroed = 0
total = 0
per_layer = []
for name, param in model.named_parameters():
    if param.ndim == 2:
        out, inn = param.shape
        k = min(out, inn)
        total += param.numel()
        zeroed += k
        with torch.no_grad():
            param[torch.arange(k), torch.arange(k)] = 0.0
        per_layer.append({"name": name, "shape": list(param.shape), "diag_zeroed": k})
print(f"  置零对角条目 {zeroed:,} / 二维参数 {total:,}（占 {zeroed/total*100:.3f}%）")

variantA = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    t0 = time.perf_counter()
    variantA[tag] = forward(ids)
    dt = (time.perf_counter() - t0) * 1000
    cmpA = compare(baseline[tag], variantA[tag])
    cmpA["latency_ms"] = dt
    results.setdefault("variant_A", {})[tag] = cmpA
    print(f"  {tag}  {dt:.1f} ms  ppl={variantA[tag]['ppl']:.4f}（Δ{cmpA['ppl_delta']:+.4f}, "
          f"{cmpA['ppl_rel']*100:+.1f}%）  top1 一致={cmpA['top1_same']}  "
          f"top5 重叠={cmpA['top5_overlap']*100:.0f}%  余弦={cmpA['cosine']:.6f}  "
          f"max|Δ|={cmpA['max_abs_diff']:.3e}")

results["weight_diag"] = {"zeroed": zeroed, "total_2d": total,
                          "fraction": zeroed / total, "per_layer": per_layer}

OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_diag_results.json"
json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
