# -*- coding: utf-8 -*-
"""
残废模型包内的学生模块定义。

两类被压缩替换的小层：
- MLPStack：FFN 学生（d -> h -> d，SiLU 内部激活），对应 E32/E34/E35 的 FFN 蒸馏。
- LowRank：注意力投影低秩学生（in -> h -> out，无偏置、无内部激活），对应 E35 的
  Q/K/V/O 投影蒸馏。

教师主干（嵌入、未压缩层、RMSNorm、残差）不复制进本包，仍从原始 Qwen3 权重加载；
本包只保存“仍在生效的残废部分”——即上述学生小层权重与装配清单。
"""
import torch
import torch.nn as nn


class MLPStack(nn.Module):
    """FFN 瓶颈学生：fc1 -> SiLU -> fc2。"""

    def __init__(self, d: int, h: int):
        super().__init__()
        self.fc1 = nn.Linear(d, h, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(h, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.fc1.weight.dtype)
        out = self.fc2(self.act(self.fc1(x)))
        return out.to(torch.bfloat16)


class LowRank(nn.Module):
    """注意力投影低秩学生：down -> up，无内部激活。"""

    def __init__(self, in_f: int, out_f: int, h: int):
        super().__init__()
        self.down = nn.Linear(in_f, h, bias=False)
        self.up = nn.Linear(h, out_f, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.down.weight.dtype)
        return self.up(self.down(x)).to(torch.bfloat16)


def build_ffn_student(d: int, h: int) -> MLPStack:
    return MLPStack(d, h)


def build_attn_student(in_f: int, out_f: int, h: int) -> LowRank:
    return LowRank(in_f, out_f, h)
