# -*- coding: utf-8 -*-
"""下载 Qwen3-1.7B 权重到 D 盘（走 hf-mirror），仅取推理所需文件。"""
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
from huggingface_hub import snapshot_download

LOCAL = r"D:\models\Qwen3-1.7B"
os.makedirs(LOCAL, exist_ok=True)

p = snapshot_download(
    "Qwen/Qwen3-1.7B",
    local_dir=LOCAL,
    allow_patterns=[
        "config.json", "generation_config.json", "tokenizer*",
        "vocab.json", "merges.txt", "special_tokens_map.json",
        "*.safetensors",
    ],
)
print("downloaded to", p)
