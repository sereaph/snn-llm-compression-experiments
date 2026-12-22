# -*- coding: utf-8 -*-
"""
实验：同一上下文重复前向的稳定性
形式：完整模型结构不变，对同一段上下文连续前向 N 次，以第 1 次为基线，
      比较 logits 一致率、top-1/top-5 命中、困惑度极差与时延。
指标：精度为主（困惑度、top-1/top-5 一致率、logits 余弦），附带时延。
"""
import json, time, math
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
torch.set_num_threads(8)
torch.manual_seed(0)

N_RUN = 10
CONTEXTS = {
    "EN": ("The purpose of this document is to explore whether a pretrained transformer "
           "language model can be converted into a spiking neural network by mapping "
           "fixed activations onto spike rates."),
    "ZH": ("本文将考察一个预训练语言模型能否通过把固定激活映射为脉冲发放率的方式，"
           "被转换为脉冲神经网络。"),
}

print("loading model ...")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32)
model.eval()
V = model.config.vocab_size
print(f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M  vocab={V}\n")

ce = torch.nn.CrossEntropyLoss()
results = {}

for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    n = ids.shape[1]
    print(f"===== 上下文 {tag}  词元数={n} =====")

    runs = []
    with torch.no_grad():
        for r in range(N_RUN):
            t0 = time.perf_counter()
            out = model(ids, use_cache=False)
            dt = time.perf_counter() - t0
            lg = out.logits[0, -1].detach().float()
            shift_lg = out.logits[:, :-1, :]
            shift_lb = ids[:, 1:]
            loss = ce(shift_lg.reshape(-1, V), shift_lb.reshape(-1)).item()
            ppl = math.exp(loss)
            top1 = int(lg.argmax())
            top5 = [int(x) for x in torch.topk(lg, 5).indices]
            runs.append({
                "dt": dt, "loss": loss, "ppl": ppl,
                "top1": top1, "top5": top5,
                "logits": lg.numpy(),
            })
            print(f"  run {r:2d}  {dt*1000:7.1f} ms  ppl={ppl:.4f}  top1={tok.decode([top1])!r}")

    base = runs[0]
    base_lg = torch.from_numpy(base["logits"])
    metrics = {
        "n_tokens": n,
        "latency_ms_mean": float(np.mean([x["dt"] for x in runs]) * 1000),
        "latency_ms_std": float(np.std([x["dt"] for x in runs]) * 1000),
        "ppl_min": min(x["ppl"] for x in runs),
        "ppl_max": max(x["ppl"] for x in runs),
        "ppl_range": max(x["ppl"] for x in runs) - min(x["ppl"] for x in runs),
        "loss_range": max(x["loss"] for x in runs) - min(x["loss"] for x in runs),
        "top1_baseline": base["top1"],
        "top1_baseline_text": tok.decode([base["top1"]]),
        "top5_baseline": base["top5"],
        "top5_baseline_text": [tok.decode([t]) for t in base["top5"]],
        "top1_agree": 0,
        "top5_agree": 0,
        "max_abs_logits_diff": [],
        "mean_abs_logits_diff": [],
        "cosine": [],
    }

    for x in runs[1:]:
        lg = torch.from_numpy(x["logits"])
        diff = (lg - base_lg).abs()
        cos = F.cosine_similarity(base_lg, lg, dim=0).item()
        metrics["max_abs_logits_diff"].append(float(diff.max()))
        metrics["mean_abs_logits_diff"].append(float(diff.mean()))
        metrics["cosine"].append(cos)
        metrics["top1_agree"] += int(x["top1"] == base["top1"])
        overlap = len(set(x["top5"]) & set(base["top5"]))
        metrics["top5_agree"] += overlap / 5

    k = N_RUN - 1
    metrics["top1_agree_rate"] = metrics["top1_agree"] / k
    metrics["top5_overlap_rate"] = metrics["top5_agree"] / k
    metrics["max_abs_logits_diff_max"] = max(metrics["max_abs_logits_diff"])
    metrics["max_abs_logits_diff_mean"] = float(np.mean(metrics["max_abs_logits_diff"]))
    metrics["mean_abs_logits_diff_mean"] = float(np.mean(metrics["mean_abs_logits_diff"]))
    metrics["cosine_mean"] = float(np.mean(metrics["cosine"]))
    metrics["cosine_min"] = min(metrics["cosine"])

    print(f"\n  基线 top-1: {metrics['top1_baseline_text']!r}")
    print(f"  基线 top-5: {metrics['top5_baseline_text']}")
    print(f"  时延: {metrics['latency_ms_mean']:.1f} ± {metrics['latency_ms_std']:.1f} ms")
    print(f"  困惑度: {metrics['ppl_min']:.4f} ~ {metrics['ppl_max']:.4f}  极差={metrics['ppl_range']:.2e}")
    print(f"  top-1 一致率: {metrics['top1_agree_rate']*100:.1f}%   top-5 重叠率: {metrics['top5_overlap_rate']*100:.1f}%")
    print(f"  logits 最大绝对差: {metrics['max_abs_logits_diff_max']:.3e}   平均绝对差: {metrics['mean_abs_logits_diff_mean']:.3e}")
    print(f"  余弦相似度: 均值 {metrics['cosine_mean']:.6f}  最小 {metrics['cosine_min']:.6f}\n")

    results[tag] = metrics

# 跨上下文对照：确认模型不是对所有输入输出相同 logits
a = torch.from_numpy(runs[0]["logits"])
b = None
# 取另一条上下文首次 logits（重新加载 runs 不便，这里直接补算）
print("===== 跨上下文对照 =====")
other = CONTEXTS["ZH" if tag == "EN" else "EN"]
ids2 = tok(other, return_tensors="pt").input_ids
with torch.no_grad():
    lg2 = model(ids2, use_cache=False).logits[0, -1].detach().float()
cos_cross = F.cosine_similarity(a, lg2, dim=0).item()
print(f"EN 与 ZH 末次词元 logits 余弦: {cos_cross:.4f} （应明显小于同上下文重复值）")
results["cross_context_cosine"] = float(cos_cross)

OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_repeat_results.json"
json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved", OUT)
