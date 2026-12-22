# -*- coding: utf-8 -*-
"""残废模型独立包：装配接口、学生模块与统计工具。"""

from .modules import MLPStack, LowRank, build_ffn_student, build_attn_student
from .assemble import load_config, install_crippled, restore_original
from .inventory import summarize

__all__ = [
    "MLPStack",
    "LowRank",
    "build_ffn_student",
    "build_attn_student",
    "load_config",
    "install_crippled",
    "restore_original",
    "summarize",
]
