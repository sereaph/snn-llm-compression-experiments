# -*- coding: utf-8 -*-
"""探测 ModelScope resolve URL 是否支持 Range 分段，以及单/双连接吞吐。"""
import time, threading, requests

URL = "https://modelscope.cn/models/Qwen/Qwen3-1.7B/resolve/master/model-00001-of-00002.safetensors"

# 1) 头 + Range 探测
h = requests.get(URL, headers={"Range": "bytes=0-1023"}, stream=True, timeout=20)
print("status", h.status_code)
for k in ("Accept-Ranges", "Content-Range", "Content-Length", "ETag", "Content-Disposition"):
    print(k, "=", h.headers.get(k))
h.close()

TOTAL = int(h.headers.get("Content-Range", "/").split("/")[-1]) if h.headers.get("Content-Range") else None
print("total", TOTAL)

def seg(lo, hi, bucket):
    t0 = time.perf_counter(); n = 0
    r = requests.get(URL, headers={"Range": f"bytes={lo}-{hi}"}, stream=True, timeout=20)
    for chunk in r.iter_content(1 << 16):
        n += len(chunk)
        if time.perf_counter() - t0 > 3:
            break
    bucket.append((n, time.perf_counter() - t0))

# 单连接 3s
b = []; seg(0, 1 << 22, b)
print("single 3s:", round(b[0][0] / 1e6 / b[0][1], 2), "MB/s")

# 双连接并行各 3s
b1, b2 = [], []
t1 = threading.Thread(target=seg, args=(0, 1 << 22, b1))
t2 = threading.Thread(target=seg, args=(1 << 22, 2 << 22, b2))
t0 = time.perf_counter(); t1.start(); t2.start(); t1.join(); t2.join()
print("parallel seg1:", round(b1[0][0] / 1e6 / b1[0][1], 2), "MB/s",
      "seg2:", round(b2[0][0] / 1e6 / b2[0][1], 2), "MB/s")
