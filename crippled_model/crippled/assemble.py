# -*- coding: utf-8 -*-
"""
残废模型装配 / 恢复接口。

用法：
    from crippled.assemble import load_config, install_crippled, restore_original

    cfg = load_config(package_dir)
    handles, students = install_crippled(model, cfg, weights_dir)
    # ... 前向评测 / 复活训练 ...
    restore_original(model, handles)

装配规则（与 E34/E35 一致）：
- delete_layers：整层恒等跳过（注意力 + FFN 一并透传，无补偿参数）。
- distill_layers：FFN 换成 MLPStack 学生；注意力投影保留教师。
- kept_layers（未删除层）：Q/K/V/O 四个投影换成 LowRank 低秩学生。
- 未在删除/蒸馏清单的层，其 FFN 保留教师原样；注意力投影仍按 kept 规则低秩替换。

教师主干不随包复制；权重只含本包内学生小层。
"""
import pathlib
import json
import torch

from .modules import build_ffn_student, build_attn_student


def _identity(hidden_states, *args, **kwargs):
    return hidden_states


def load_config(package_dir: str | pathlib.Path) -> dict:
    package_dir = pathlib.Path(package_dir)
    with open(package_dir / "config.json", encoding="utf-8") as f:
        return json.load(f)


def _strip_prefix(state_dict: dict, prefix: str) -> dict:
    out = {}
    for k, v in state_dict.items():
        if k.startswith(prefix + "."):
            out[k[len(prefix) + 1:]] = v
    return out


def install_crippled(model, cfg: dict, weights_dir: str | pathlib.Path):
    """把残废结构装到已加载的教师模型上，返回 (handles, students)。"""
    weights_dir = pathlib.Path(weights_dir)
    layers = model.model.layers
    device = next(model.parameters()).device
    d = cfg["arch"]["hidden_size"]
    ffn_h = cfg["ffn_bottleneck_h"]
    attn_h = cfg["attn_bottleneck_h"]

    ffn_sd = torch.load(weights_dir / "ffn_students.pt", map_location="cpu")
    attn_sd = torch.load(weights_dir / "attn_students.pt", map_location="cpu")

    handles = {"layer_fwd": [], "mlp_fwd": [], "proj_fwd": {}}
    students = {"ffn": {}, "attn": {}}
    proj_map = (("q", "q_proj"), ("k", "k_proj"),
                ("v", "v_proj"), ("o", "o_proj"))

    for l, layer in enumerate(layers):
        handles["layer_fwd"].append(layer.forward)
        handles["mlp_fwd"].append(layer.mlp.forward)
        sa = layer.self_attn
        for _, proj in proj_map:
            handles["proj_fwd"][(l, proj)] = getattr(sa, proj).forward

        if l in cfg["delete_layers"]:
            layer.forward = _identity
            continue

        if l in cfg["distill_layers"]:
            sub = build_ffn_student(d, ffn_h)
            sd = _strip_prefix(ffn_sd, f"L{l}")
            sub.load_state_dict(sd)
            sub.to(device).eval()
            students["ffn"][l] = sub
            layer.mlp.forward = sub.forward

        # 保留层：注意力四投影低秩替换
        for proj_key, proj in proj_map:
            w = getattr(sa, proj).weight
            sub = build_attn_student(w.shape[1], w.shape[0], attn_h)
            sd = _strip_prefix(attn_sd, f"L{l}.{proj_key}")
            sub.load_state_dict(sd)
            sub.to(device).eval()
            students["attn"][(l, proj_key)] = sub
            getattr(sa, proj).forward = sub.forward

    return handles, students


def restore_original(model, handles: dict) -> None:
    """恢复装配前的原始 forward 引用。"""
    for l, layer in enumerate(model.model.layers):
        layer.forward = handles["layer_fwd"][l]
        layer.mlp.forward = handles["mlp_fwd"][l]
        for (ll, proj), fwd in handles["proj_fwd"].items():
            if ll == l:
                getattr(layer.self_attn, proj).forward = fwd
