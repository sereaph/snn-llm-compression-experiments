# -*- coding: utf-8 -*-
"""经 ModelScope 下载 Qwen3-1.7B 权重到 D 盘（国内 CDN）。"""
from modelscope import snapshot_download

LOCAL = r"D:\models\Qwen3-1.7B"
p = snapshot_download(
    "Qwen/Qwen3-1.7B",
    local_dir=LOCAL,
    allow_patterns=[
        "config.json", "generation_config.json", "merges.txt", "vocab.json",
        "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "model.safetensors.index.json", "*.safetensors",
    ],
)
print("downloaded to", p)
