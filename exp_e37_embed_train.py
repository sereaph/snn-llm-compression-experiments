# -*- coding: utf-8 -*-
"""
实验 E37b：嵌入/词表侧压缩的 CPU 训练脚手架（语料门控，本轮不实际训练）。

背景：E19–E22 已证“用共享小网络替换逐 token 嵌入”走死；E37a 离线画像显示嵌入表
低秩冗余有限、近重复 token 仅约 1.5%。本脚手架为语料导入后留下唯一尚有先验信号的
嵌入侧杠杆：**SVD 热启动的低秩因子微调**（输入嵌入与 lm_head 两端 tied 共享），
在教师嵌入行上做 MSE 蒸馏；另留 bottleneck 码表 + 桥接臂作对照。

CPU 口径（适配本机 15.6GB 内存、空闲约 3.7GB）：
- 训练阶段不加载 1.7B 整网、不做主干前向；只从 safetensors 读教师嵌入表作为冻结
  目标（fp32，约 1.24GB），可训因子与优化器状态驻留内存。
- 端到端 KD（对教师 logits）需离线先抓 logits 缓存，属下一阶段；本脚本只做嵌入行
  重建蒸馏，评测在固定提示词真实 token 上算重建余弦 / MSE，不跑主干。
- 无语料时在构造优化器前快速退出（FileNotFoundError），不占用资源。

用法（语料备好后）：
    python exp_e37_embed_train.py --mode svd_lowrank --rank 256 --epochs 30
    python exp_e37_embed_train.py --mode bottleneck --hidden 128 --epochs 30

局限：嵌入是逐 token 专属表示，小样本下瓶颈臂大概率记忆训练行、验证不迁移；
端到端恢复幅度、跨文本/多语言/长文本泛化均未验；bf16 教师表此处按 fp32 统计。
"""
import argparse
import gc
import json
import math
import pathlib
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
DATA_DIR = BASE / "crippled_model" / "data"

FIXED_PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}


def parse_args():
    p = argparse.ArgumentParser(description="嵌入侧 CPU 训练脚手架（语料门控）")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--mode", choices=["svd_lowrank", "bottleneck"],
                   default="svd_lowrank")
    p.add_argument("--rank", type=int, default=256, help="svd_lowrank 低秩瓶颈 r")
    p.add_argument("--hidden", type=int, default=128, help="bottleneck 码表维 h")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--max-len", type=int, default=256)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", default=str(BASE / "exp_e37_embed_train.json"))
    return p.parse_args()


def load_teacher_embed() -> torch.Tensor:
    """只取教师嵌入表作为冻结目标；不加载整网。"""
    idx = json.load(open(pathlib.Path(MP) / "model.safetensors.index.json",
                         encoding="utf-8"))["weight_map"]
    with safe_open(pathlib.Path(MP) / idx["model.embed_tokens.weight"],
                   framework="pt", device="cpu") as f:
        return f.get_tensor("model.embed_tokens.weight").float()


def scan_corpus(data_dir: pathlib.Path):
    files = [p for p in data_dir.iterdir()
             if p.suffix in (".txt", ".jsonl", ".pt")] if data_dir.exists() else []
    if not files:
        raise FileNotFoundError(
            f"数据集未备：{data_dir} 下没有 .txt/.jsonl/.pt 训练样本。"
            "请先按 crippled_model/data/README.md 准备语料，再运行本脚本。")
    return files


class SvdLowRank(nn.Module):
    """嵌入 ≈ A[V,r] · B[r,d]，两端 tied 共享；SVD 热启动后微调。"""

    def __init__(self, A: torch.Tensor, B: torch.Tensor):
        super().__init__()
        self.A = nn.Parameter(A.clone())
        self.B = nn.Parameter(B.clone())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.A[ids] @ self.B


class BottleneckEmbed(nn.Module):
    """码表 C[V,h] + 线性桥接 h→d（E19 新鲜瓶颈臂，对照用）。"""

    def __init__(self, V: int, d: int, h: int):
        super().__init__()
        self.code = nn.Embedding(V, h)
        self.proj = nn.Linear(h, d, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.proj(self.code(ids))


def recon_metrics(target: torch.Tensor, approx: torch.Tensor) -> dict:
    m = torch.isfinite(approx).all(dim=1) & torch.isfinite(target).all(dim=1)
    approx, target = approx[m], target[m]
    if approx.shape[0] == 0:
        return {"cosine": None, "rel_l2": None, "mse": None, "n": 0}
    return {
        "cosine": F.cosine_similarity(approx, target, dim=1).mean().item(),
        "rel_l2": ((approx - target).norm(dim=1) /
                   target.norm(dim=1).clamp_min(1e-9)).mean().item(),
        "mse": F.mse_loss(approx, target).item(),
        "n": int(approx.shape[0]),
    }


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    # 1) 语料门控：先确认有数据，再加载教师表，避免空跑占内存。
    files = scan_corpus(pathlib.Path(args.data_dir))
    print(f"corpus files: {[p.name for p in files]}")

    print("loading teacher embed table (frozen target, CPU) ...")
    E = load_teacher_embed()
    V, d = E.shape
    print(f"vocab={V}, hidden={d}, target params={E.numel():,}")

    # 2) 构造可训模型。SVD 臂先分解教师表热启动；瓶颈臂随机初始化。
    if args.mode == "svd_lowrank":
        print("SVD warm-start ...")
        U, S, Vh = torch.linalg.svd(E, full_matrices=False)
        r = args.rank
        A = U[:, :r] * S[:r].unsqueeze(0)
        B = Vh[:r, :]
        model = SvdLowRank(A, B)
        del U, S, Vh, A, B
    else:
        model = BottleneckEmbed(V, d, args.hidden)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params={trainable:,}")

    # TODO(E37b 复活阶段)：接入 tokenizer 与 DataLoader，把语料切成 max_len 窗口，
    # 展开成 token id 序列；当前数据集未备，下面训练循环不执行。
    # 评测固定提示词真实 token 的重建余弦 / MSE；端到端 KD 缓存钩子留待下一阶段。
    raise NotImplementedError(
        "训练循环待语料导入后补齐：tokenize/切块/DataLoader、按 token id 取教师行 "
        "做 MSE 蒸馏、固定提示词评测、因子落盘。本轮不做实际训练。")


if __name__ == "__main__":
    main()
