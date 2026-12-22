# -*- coding: utf-8 -*-
"""
一次性导出脚本：按 E34/E35 同口径重训学生小层，落盘到 weights/，并写 config.json。

为什么要重训：E34/E35 进程结束后学生权重未持久化；本脚本用相同校准语料、超参与
随机种子重新训练，得到可装配的学生权重。记录在报告里的指标以 E34/E35 JSON 为准，
本脚本导出的权重用于下一步“复活”实验的装配起点。

运行（在 crippled_model 目录下）：
    python scripts/export_weights.py

产物：
    weights/ffn_students.pt   18 个 FFN 学生 state_dict
    weights/attn_students.pt  22 层 × 4 投影低秩学生 state_dict
    config.json                装配清单与模型元数据
"""
import json
import math
import pathlib
import sys
import time
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = pathlib.Path(__file__).resolve().parent
PACKAGE = HERE.parent
sys.path.insert(0, str(PACKAGE))

from crippled.modules import MLPStack, LowRank  # noqa: E402

MP = r"D:\models\Qwen3-1.7B"
WEIGHTS = PACKAGE / "weights"
WEIGHTS.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
FFN_H = 461
ATTN_H = 256

DELETE = [0, 2, 9, 14, 24, 27]
DISTILL = [3, 4, 6, 7, 8, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25]
UNTOUCHED = [1, 5, 10, 26]
KEPT = [l for l in range(28) if l not in DELETE]

CORPUS = [
    "Plants take in carbon dioxide from the air and water from the soil. With sunlight, "
    "their leaves turn these into sugar and oxygen, which supports growth and releases "
    "fresh air for animals to breathe.",
    "The street fills early with bicycles and buses. Vendors set out bread and fruit, "
    "people walk to the station, and the first light spreads over the rooftops.",
    "Long ago, people traded goods along rivers and mountain paths. Goods, words, and "
    "habits moved between towns, and settlements grew where routes met.",
    "The old house stood at the edge of the village. Its windows faced the hill, and "
    "every evening the wind carried the sound of bells from the pasture.",
    "Water changes into vapor when it warms, rises as cloud, and falls again as rain. "
    "This cycle repeats across rivers, fields, and oceans without stopping.",
    "春天田里翻土播种，夏天浇水除草，秋天收割晾晒，冬天修整农具。四季的劳作跟着"
    "节气走，收成好坏也看雨水和日照。",
    "清晨路上自行车和公交车挤在一起，路边摆着早点和水果。人们走向车站，天光慢慢"
    "爬上楼顶，城市一天就这样开始。",
    "老屋坐落在村子边上，窗户对着山坡。每到傍晚，风从牧场吹来，带着铃铛的声音，"
    "屋里的灯便一盏盏亮起来。",
    "水受热变成水汽上升，聚成云，再落成雨。这个循环在河流、田野和海洋之间反复"
    "进行，从不停止。",
    "饭后沿河边走一段，看落叶顺水漂远，听远处街市的人声。日子平淡，但风吹在身上"
    "让人觉得安稳。",
]


def fit_metrics(y, yh):
    m = torch.isfinite(y).all(dim=1) & torch.isfinite(yh).all(dim=1)
    n = int(m.sum())
    if n == 0:
        return {"cosine": None}
    y, yh = y[m], yh[m]
    return {"cosine": F.cosine_similarity(yh, y, dim=1).mean().item()}


def main():
    print("loading tokenizer / model ...")
    tok = AutoTokenizer.from_pretrained(MP)
    model = AutoModelForCausalLM.from_pretrained(
        MP, dtype=DTYPE, device_map=DEVICE, attn_implementation="eager",
        low_cpu_mem_usage=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg_m = model.config
    d = cfg_m.hidden_size
    inter = cfg_m.intermediate_size
    L = cfg_m.num_hidden_layers

    # ---- 抓取教师 I/O ----
    X_t, Y_t = [[] for _ in range(L)], [[] for _ in range(L)]
    A_x, A_q, A_k, A_v, A_oin, A_o = ([[] for _ in range(L)] for _ in range(6))
    hooks = []
    for l, layer in enumerate(model.model.layers):
        sa = layer.self_attn
        hooks.append(layer.mlp.register_forward_pre_hook(
            lambda m, i, s=X_t[l]: s.append(i[0].detach().reshape(-1, d))))
        hooks.append(layer.mlp.register_forward_hook(
            lambda m, i, o, s=Y_t[l]: s.append(o.detach().reshape(-1, d))))
        hooks.append(sa.q_proj.register_forward_pre_hook(
            lambda m, i, s=A_x[l]: s.append(i[0].detach().reshape(-1, d))))
        hooks.append(sa.q_proj.register_forward_hook(
            lambda m, i, o, s=A_q[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
        hooks.append(sa.k_proj.register_forward_hook(
            lambda m, i, o, s=A_k[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
        hooks.append(sa.v_proj.register_forward_hook(
            lambda m, i, o, s=A_v[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
        hooks.append(sa.o_proj.register_forward_pre_hook(
            lambda m, i, s=A_oin[l]: s.append(i[0].detach().reshape(-1, d))))
        hooks.append(sa.o_proj.register_forward_hook(
            lambda m, i, o, s=A_o[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
    for text in CORPUS:
        ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
        with torch.no_grad():
            model(ids, use_cache=False)
    for h in hooks:
        h.remove()

    def cat(v):
        return torch.cat(v, 0).reshape(-1, v[0].shape[-1]).cpu()

    X_t, Y_t = [cat(v) for v in X_t], [cat(v) for v in Y_t]
    A_x, A_q, A_k, A_v, A_oin, A_o = (
        [cat(v) for v in A_x], [cat(v) for v in A_q], [cat(v) for v in A_k],
        [cat(v) for v in A_v], [cat(v) for v in A_oin], [cat(v) for v in A_o])
    T = A_x[0].shape[0]
    print(f"calibration tokens T={T}")

    perm = torch.randperm(T)
    ntr = int(0.8 * T)
    tr_idx, va_idx = perm[:ntr], perm[ntr:]

    def train(X, Y, build):
        sigma = X.std(dim=0).clamp_min(1e-6)
        Xtr, Xva, Ytr, Yva = X[tr_idx], X[va_idx], Y[tr_idx], Y[va_idx]
        torch.manual_seed(1)
        sub = build().to(DEVICE)
        opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
        for _ in range(EPOCHS):
            sub.train()
            order = torch.randperm(ntr)
            for i in range(0, ntr, BS):
                bi = order[i:i + BS]
                x = Xtr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d, device=DEVICE)
                opt.zero_grad()
                F.mse_loss(sub(x), Ytr[bi]).backward()
                opt.step()
        sub.eval()
        with torch.no_grad():
            recon = fit_metrics(Y, sub(X))
        return sub, recon

    # ---- FFN 学生 ----
    ffn_sd = {}
    ffn_recon = {}
    t0 = time.perf_counter()
    for l in DISTILL:
        sub, recon = train(X_t[l].to(DEVICE), Y_t[l].to(DEVICE),
                           lambda: MLPStack(d, FFN_H))
        ffn_recon[str(l)] = recon
        for name, w in sub.state_dict().items():
            ffn_sd[f"L{l}.{name}"] = w.cpu()
        print(f"  FFN L{l} cos={recon['cosine']:.3f}")
    t_ffn = time.perf_counter() - t0

    # ---- 注意力低秩学生 ----
    attn_sd = {}
    attn_recon = {}
    t1 = time.perf_counter()
    for l in KEPT:
        sa = model.model.layers[l].self_attn
        specs = {
            "q": (A_x[l], A_q[l], sa.q_proj.weight.shape[1], sa.q_proj.weight.shape[0]),
            "k": (A_x[l], A_k[l], sa.k_proj.weight.shape[1], sa.k_proj.weight.shape[0]),
            "v": (A_x[l], A_v[l], sa.v_proj.weight.shape[1], sa.v_proj.weight.shape[0]),
            "o": (A_oin[l], A_o[l], sa.o_proj.weight.shape[1], sa.o_proj.weight.shape[0]),
        }
        attn_recon[str(l)] = {}
        for proj, (X, Y, in_f, out_f) in specs.items():
            sub, recon = train(X.to(DEVICE), Y.to(DEVICE),
                               lambda in_f=in_f, out_f=out_f: LowRank(in_f, out_f, ATTN_H))
            attn_recon[str(l)][proj] = recon
            for name, w in sub.state_dict().items():
                attn_sd[f"L{l}.{proj}.{name}"] = w.cpu()
        print(f"  Attn L{l} q/k/v/o saved")
    t_attn = time.perf_counter() - t1

    torch.save(ffn_sd, WEIGHTS / "ffn_students.pt")
    torch.save(attn_sd, WEIGHTS / "attn_students.pt")

    config = {
        "provenance": {
            "source_experiments": ["E34", "E35"],
            "source_json": ["exp_e34_delete_distill_combo.json",
                            "exp_e35_attn_lowrank_combo.json"],
            "note": "学生权重由本脚本按同口径重训导出；报告指标以 E34/E35 JSON 为准。",
        },
        "model_path": MP,
        "arch": {
            "layers": L, "hidden_size": d, "intermediate_size": inter,
            "vocab_size": cfg_m.vocab_size,
            "num_attention_heads": cfg_m.num_attention_heads,
            "num_key_value_heads": cfg_m.num_key_value_heads,
            "head_dim": getattr(cfg_m, "head_dim", d // cfg_m.num_attention_heads),
        },
        "ffn_bottleneck_h": FFN_H,
        "attn_bottleneck_h": ATTN_H,
        "delete_layers": DELETE,
        "distill_layers": DISTILL,
        "untouched_layers": UNTOUCHED,
        "kept_layers": KEPT,
        "training": {
            "epochs": EPOCHS, "batch_size": BS, "lr": LR, "alpha": ALPHA,
            "corpus_tokens": T, "corpus_passages": len(CORPUS),
        },
        "recon": {"ffn": ffn_recon, "attn": attn_recon},
        "training_wall_s": {"ffn": round(t_ffn, 2), "attn": round(t_attn, 2),
                            "total": round(t_ffn + t_attn, 2)},
    }
    with open(PACKAGE / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=1)

    print(f"\nsaved weights to {WEIGHTS}")
    print(f"training wall: FFN {t_ffn:.1f}s, attn {t_attn:.1f}s, total {t_ffn + t_attn:.1f}s")


if __name__ == "__main__":
    main()
