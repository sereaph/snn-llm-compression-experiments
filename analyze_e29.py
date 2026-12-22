# -*- coding: utf-8 -*-
"""E29 结果汇总打印：读 exp_e29_sequential.json，按层输出重建余弦、EN/ZH 的
ppl/相对变化/余弦/top5 与层级微基准提速。只做打印，不重跑实验、不产新文件。"""
import json, pathlib

BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
d = json.load(open(BASE / "exp_e29_sequential.json", encoding="utf-8"))
b = d["baseline"]
print("baseline EN", round(b["EN"]["ppl"], 2), "ZH", round(b["ZH"]["ppl"], 2))
print("L  recon  ENppl  ENrel  ENcos  ENtop5  ZHppl  ZHrel  ZHcos  ZHtop5  spd")
for l, v in d["layers"].items():
    e, z = v["after"]["EN"], v["after"]["ZH"]
    print(f"{int(l):2d} {v['teacher_recon']['cosine']:.3f} "
          f"{e['ppl']:7.2f} {e['ppl_rel_vs_baseline']:6.2f} {e['cosine']:6.3f} {e['top5_overlap']:6.3f} "
          f"{z['ppl']:7.2f} {z['ppl_rel_vs_baseline']:6.2f} {z['cosine']:6.3f} {z['top5_overlap']:6.3f} "
          f"{v['microbench_speedup_vs_teacher']:.2f}")

# 汇总：保留区间（EN/ZH ppl 相对基线 +20% 以内、余弦 >0.8）
keep = []
for l, v in d["layers"].items():
    e, z = v["after"]["EN"], v["after"]["ZH"]
    if e["ppl_rel_vs_baseline"] <= 0.2 and z["ppl_rel_vs_baseline"] <= 0.2 \
       and e["cosine"] > 0.8 and z["cosine"] > 0.8:
        keep.append(int(l))
print("keep layers (ppl<=+20%, cos>0.8):", keep)
print("avg recon cos:", round(sum(v["teacher_recon"]["cosine"] for v in d["layers"].values()) / len(d["layers"]), 3))
