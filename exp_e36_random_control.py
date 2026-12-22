# -*- coding: utf-8 -*-
"""
实验 E36：0 训练随机基线对照，判断残废模型是否“死透”、蒸馏是否留下信号。

四条臂：
- teacher：原始 1.7B 教师（基线，权重已预训练）。
- crippled：E35 combo 残废结构，学生为 E34/E35 蒸馏得到的权重（包内 weights/）。
- random_students：与 crippled 完全相同的压缩结构与层位，但学生随机初始化、未做任何
  蒸馏/训练；用于隔离“蒸馏带来的信号” vs “同尺寸随机小层本身的破坏”。
- random_full：按 Qwen3-1.7B 配置随机初始化的整网（不加载预训练权重、不训练），
  作为从零随机整网的参照。

评测：两条固定提示词（held-out），ppl / CE / logits 相对基线余弦 / top5 重叠 / 时延；
另算各臂 logits 与 crippled logits 的余弦，看随机臂与残废臂是否同分布。

局限：小样本、两条提示词单次测量；主干冻结口径仅适用于 crippled/random_students；
random_full 为随机权重不代表训练后模型；bf16；极端 ppl 不稳定，趋势以余弦/top5 为准。
"""
import json
import math
import time
import pathlib
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
PKG = BASE / "crippled_model"
OUT = BASE / "exp_e36_random_control.json"
BASE_LOGITS = BASE / "baseline_qwen17b_gpu_logits.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
N_GEN = 24
WARMUP = 1

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

import sys
sys.path.insert(0, str(PKG))
from crippled.modules import MLPStack, LowRank  # noqa: E402


def _identity(hidden_states, *args, **kwargs):
    return hidden_states


def build_students(cfg, device, seed=1, distilled=None):
    """按清单构造学生；distilled 为 None 时随机初始化，否则加载蒸馏权重。"""
    d = cfg["arch"]["hidden_size"]
    ffn_h = cfg["ffn_bottleneck_h"]
    attn_h = cfg["attn_bottleneck_h"]
    students = {"ffn": {}, "attn": {}}
    torch.manual_seed(seed)
    for l in cfg["distill_layers"]:
        sub = MLPStack(d, ffn_h).to(device)
        if distilled is not None:
            sub.load_state_dict(distilled["ffn"][l].state_dict())
        students["ffn"][l] = sub
    for l in cfg["kept_layers"]:
        sa_shape = None
        for proj_key, proj in (("q", "q_proj"), ("k", "k_proj"),
                               ("v", "v_proj"), ("o", "o_proj")):
            # 形状从配置推：q/o 出 d，k/v 出 kv_head*head_dim
            if proj_key in ("q", "o"):
                out_f = d
            else:
                out_f = cfg["arch"]["num_key_value_heads"] * cfg["arch"]["head_dim"]
            sub = LowRank(d, out_f, attn_h).to(device)
            if distilled is not None:
                sub.load_state_dict(distilled["attn"][(l, proj_key)].state_dict())
            students["attn"][(l, proj_key)] = sub
    return students


def install(model, cfg, students):
    layers = model.model.layers
    handles = {"layer_fwd": [], "mlp_fwd": [], "proj_fwd": {}}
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
            layer.mlp.forward = students["ffn"][l].forward
        for proj_key, proj in proj_map:
            getattr(sa, proj).forward = students["attn"][(l, proj_key)].forward
    return handles


def restore(model, handles):
    for l, layer in enumerate(model.model.layers):
        layer.forward = handles["layer_fwd"][l]
        layer.mlp.forward = handles["mlp_fwd"][l]
        for (ll, proj), fwd in handles["proj_fwd"].items():
            if ll == l:
                getattr(layer.self_attn, proj).forward = fwd


def ppl_prompt(model, ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).item()
    return math.exp(loss), loss


def generate(model, ids, n_gen=N_GEN):
    model(ids, use_cache=True)
    nxt = ids[:, -1:]
    past = None
    lats, logits = [], []
    for _ in range(n_gen):
        t0 = time.perf_counter()
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        torch.cuda.synchronize()
        lats.append(time.perf_counter() - t0)
        logits.append(out.logits[:, -1].detach().float())
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
    return lats, torch.cat(logits, dim=0)


def run_prompt(model, text):
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    ppl, loss = ppl_prompt(model, ids)
    for _ in range(WARMUP):
        generate(model, ids, n_gen=4)
    lats, logits = generate(model, ids)
    return {"prompt_tokens": int(ids.shape[1]), "ppl": ppl, "ce_loss": loss,
            "decode_ms_median": float(torch.tensor(lats).median() * 1000),
            "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
            "logits": logits}


def compare(base, cand):
    bl = base["logits"].to(cand["logits"].device)
    cos = F.cosine_similarity(bl, cand["logits"], dim=1).mean().item()
    top5_b = [set(torch.topk(x, 5).indices.tolist()) for x in bl]
    ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
          for x, t in zip(cand["logits"], top5_b)]
    return cos, float(sum(ov) / len(ov))


def cos_to(a, b):
    return F.cosine_similarity(a["logits"], b["logits"], dim=1).mean().item()


# ---------- 加载 ----------
print("loading tokenizer / teacher ...")
tok = AutoTokenizer.from_pretrained(MP)
teacher = AutoModelForCausalLM.from_pretrained(
    MP, dtype=DTYPE, device_map=DEVICE, attn_implementation="eager",
    low_cpu_mem_usage=True)
teacher.eval()
for p in teacher.parameters():
    p.requires_grad_(False)

with open(PKG / "config.json", encoding="utf-8") as f:
    cfg = json.load(f)

baseline_logits = torch.load(BASE_LOGITS)
baseline = {tag: run_prompt(teacher, text) for tag, text in PROMPTS.items()}
for tag in PROMPTS:
    baseline[tag]["logits"] = baseline_logits[tag]


def eval_model(model, tag):
    out = {}
    for t, text in PROMPTS.items():
        r = run_prompt(model, text)
        cos, ov = compare(baseline[t], r)
        out[t] = {k: v for k, v in r.items() if k != "logits"}
        out[t].update({"ppl_rel": (r["ppl"] - baseline[t]["ppl"]) / baseline[t]["ppl"],
                       "cosine": cos, "top5_overlap": ov,
                       "baseline_ppl": baseline[t]["ppl"]})
    return out


results = {}

# 1) teacher 基线
results["teacher"] = {"e2e": eval_model(teacher, "teacher")}

# 2) crippled（蒸馏学生）
from crippled.assemble import install_crippled  # noqa: E402

handles, distilled = install_crippled(teacher, cfg, PKG / "weights")
results["crippled"] = {"e2e": eval_model(teacher, "crippled")}
crippled_logits = {t: run_prompt(teacher, PROMPTS[t])["logits"] for t in PROMPTS}
restore(teacher, handles)

# 3) random_students（同结构随机初始化，未蒸馏）
rand_students = build_students(cfg, DEVICE, seed=1, distilled=None)
handles = install(teacher, cfg, rand_students)
results["random_students"] = {"e2e": eval_model(teacher, "random_students")}
rand_logits = {t: run_prompt(teacher, PROMPTS[t])["logits"] for t in PROMPTS}
restore(teacher, handles)

# 4) random_full（随机初始化整网，不加载预训练、不训练）
print("building random-init full model ...")
teacher.cpu()
torch.cuda.empty_cache()
rand_cfg = AutoConfig.from_pretrained(MP)
random_full = AutoModelForCausalLM.from_config(rand_cfg, dtype=DTYPE).to(DEVICE)
random_full.eval()
results["random_full"] = {"e2e": eval_model(random_full, "random_full")}
randfull_logits = {t: run_prompt(random_full, PROMPTS[t])["logits"] for t in PROMPTS}

# 两两 logits 余弦（相对 crippled）
pairwise = {}
for arm, logs in (("random_students", rand_logits), ("random_full", randfull_logits)):
    pairwise[arm] = {t: cos_to({"logits": logs[t]}, {"logits": crippled_logits[t]})
                     for t in PROMPTS}

report = {
    "model_path": MP, "device": DEVICE, "dtype": str(DTYPE),
    "config": cfg["arch"],
    "arms": ["teacher", "crippled", "random_students", "random_full"],
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                 for t in baseline},
    "results": results,
    "pairwise_cos_to_crippled": pairwise,
    "note": "random_students 与 crippled 同结构、同层位，仅学生权重初始化不同；"
            "random_full 为随机整网参照。单次测量，趋势以余弦/top5 为准。",
}
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("\n== 对照汇总 ==")
for arm in results:
    for t in PROMPTS:
        e = results[arm]["e2e"][t]
        print(f"  {arm:16s} {t} ppl={e['ppl']:.1f} cos={e['cosine']:.3f} "
              f"top5={e['top5_overlap']:.3f}")
print("\n pairwise cos to crippled:", pairwise)
print("\nsaved", OUT)
