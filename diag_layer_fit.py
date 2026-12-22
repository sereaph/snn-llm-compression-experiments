# -*- coding: utf-8 -*-
"""E10 诊断：目标层输出统计量与平凡预测基线，判断拟合失败是否为代码问题。"""
import json, torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_layer_fit_diag.json"
torch.set_num_threads(8)
torch.manual_seed(0)

CONTEXTS = {
    "EN": ("The purpose of this document is to explore whether a pretrained transformer "
           "language model can be converted into a spiking neural network by mapping "
           "fixed activations onto spike rates."),
    "ZH": ("本文将考察一个预训练语言模型能否通过把固定激活映射为脉冲发放率的方式，"
           "被转换为脉冲神经网络。"),
}

tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

LAYER = 13
mlp = model.model.layers[LAYER].mlp
d = model.config.hidden_size

N = 4096
X = torch.randn(N, d)
with torch.no_grad():
    Y = mlp(X)

perm = torch.randperm(N)
va = perm[int(0.9 * N):]
Yva = Y[va]

def metrics(y, yh):
    return {"cosine": F.cosine_similarity(y, yh, dim=1).mean().item(),
            "rel_l2": ((yh - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-9)).mean().item(),
            "mse": F.mse_loss(yh, y).item()}

mean_y = Y.mean(dim=0, keepdim=True)
diag = {
    "target_stats": {
        "mean_abs": float(Y.abs().mean()),
        "std": float(Y.std()),
        "rms": float(Y.pow(2).mean().sqrt()),
        "per_sample_norm_mean": float(Y.norm(dim=1).mean()),
        "var": float(Y.var()),
    },
    "val_zero_pred": metrics(Yva, torch.zeros_like(Yva)),
    "val_mean_pred": metrics(Yva, mean_y.expand_as(Yva)),
}

# 真实样本输入/输出分布
real = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    store = {}
    hk = mlp.register_forward_pre_hook(lambda m, inp, s=store: s.update(x=inp[0].detach()))
    with torch.no_grad():
        model(ids, use_cache=False)
    hk.remove()
    x = store["x"]
    with torch.no_grad():
        y = mlp(x)
    real[tag] = {
        "input": {"mean": float(x.mean()), "std": float(x.std()),
                  "rms": float(x.pow(2).mean().sqrt()), "neg_frac": float((x < 0).float().mean())},
        "output": {"mean": float(y.mean()), "std": float(y.std()),
                   "rms": float(y.pow(2).mean().sqrt())},
    }
diag["real"] = real

json.dump(diag, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(diag, ensure_ascii=False, indent=1))
print("\nsaved", OUT)
