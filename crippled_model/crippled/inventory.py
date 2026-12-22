# -*- coding: utf-8 -*-
"""
残废模型参数 / 权重体积 / 理论 MAC 统计接口。

口径与 E34/E35 一致：
- 权重体积 = 参数 × 2 字节（bf16）。
- MAC/token 按线性层权重量估算（无偏置 Linear，一个权重对应一次乘加）；
  不含 softmax / RoPE / KV-cache 等开销。
- 删除整层同时移除其注意力与 FFN；蒸馏层仅替换 FFN，注意力保留教师；
  e35 臂在保留层把教师注意力投影换成低秩学生。
"""
import torch


def _layer_params(layer) -> int:
    return sum(p.numel() for p in layer.parameters())


def _attn_params(layer) -> int:
    return sum(p.numel() for p in layer.self_attn.parameters())


def _ffn_teacher_per_layer(cfg: dict) -> int:
    d = cfg["arch"]["hidden_size"]
    inter = cfg["arch"]["intermediate_size"]
    return 3 * d * inter


def _student_numel(module) -> int:
    return sum(p.numel() for p in module.parameters())


def summarize(model, cfg: dict, students: dict) -> dict:
    layers = model.model.layers
    n_total = sum(p.numel() for p in model.parameters())
    layer_params = [_layer_params(layer) for layer in layers]
    attn_params = [_attn_params(layer) for layer in layers]
    p_ffn = _ffn_teacher_per_layer(cfg)

    delete = set(cfg["delete_layers"])
    distill = set(cfg["distill_layers"])
    kept = [l for l in range(len(layers)) if l not in delete]

    def retained(arm: str) -> int:
        p = n_total
        if arm == "baseline":
            return p
        p -= sum(layer_params[l] for l in delete)
        for l in distill:
            p -= p_ffn
            p += _student_numel(students["ffn"][l])
        if arm == "e35combo":
            for l in kept:
                p -= attn_params[l]
                for proj in ("q", "k", "v", "o"):
                    p += _student_numel(students["attn"][(l, proj)])
        return p

    def mac(arm: str) -> int:
        tot = 0
        for l, layer in enumerate(layers):
            if l in delete and arm != "baseline":
                continue
            attn_mac = attn_params[l]
            ffn_mac = p_ffn
            if arm in ("e34combo", "e35combo") and l in distill:
                ffn_mac = _student_numel(students["ffn"][l])
            if arm == "e35combo":
                attn_mac = sum(
                    _student_numel(students["attn"][(l, proj)])
                    for proj in ("q", "k", "v", "o"))
            tot += attn_mac + ffn_mac
        return tot

    base_mac = mac("baseline")
    arms = {}
    for arm in ("baseline", "e34combo", "e35combo"):
        ret = retained(arm)
        m = mac(arm)
        arms[arm] = {
            "retained_params": ret,
            "param_ratio_vs_total": ret / n_total,
            "param_reduction": 1 - ret / n_total,
            "weight_gb_bf16": ret * 2 / 1e9,
            "mac_per_token": m,
            "mac_reduction": 1 - m / base_mac,
        }

    return {
        "total_params": n_total,
        "teacher_ffn_per_layer": p_ffn,
        "attn_params_per_layer": attn_params[0],
        "trainable_student_params": {
            "ffn": sum(_student_numel(s) for s in students["ffn"].values()),
            "attn": sum(_student_numel(s) for s in students["attn"].values()),
        },
        "arms": arms,
    }
