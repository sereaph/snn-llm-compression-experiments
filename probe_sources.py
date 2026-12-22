# -*- coding: utf-8 -*-
"""对比各源单连接 3s 吞吐：ModelScope / hf-mirror / USTC 基线。"""
import time, requests

def probe(name, url, rng=0, span=1 << 22):
    try:
        r = requests.get(url, headers={"Range": f"bytes={rng}-{rng+span-1}"},
                         stream=True, timeout=15)
        t0 = time.perf_counter(); n = 0
        for c in r.iter_content(1 << 16):
            n += len(c)
            if time.perf_counter() - t0 > 3:
                break
        dt = time.perf_counter() - t0
        print(f"{name:18s} status={r.status_code} {n/1e6/dt:.2f} MB/s  n={n}")
        r.close()
    except Exception as e:
        print(f"{name:18s} ERR {e}")

probe("modelscope", "https://modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00001-of-00002.safetensors")
probe("hf-mirror", "https://hf-mirror.com/Qwen/Qwen3-1.7B/resolve/main/model-00001-of-00002.safetensors")
# 基线：USTC 上一个 wheel（大文件不存在则小文件，仅测连通/握手）
probe("ustc-pypi", "https://mirrors.ustc.edu.cn/pypi/web/simple/")
