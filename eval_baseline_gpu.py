# -*- coding: utf-8 -*-
"""
Qwen3-1.7B GPU 基线复测（作为后续蒸馏/转换对照）。

口径对齐 E26/E27：同两条提示词、N_GEN=24、warmup 1 次 4 token；
指标 ppl / CE loss / 解码中位-平均时延 / tok-per-s / 生成文本；
基线自身 logits 余弦=1、top5=1，仅供后续候选臂 compare() 对照。

环境：RTX 4050 Laptop 6GB，bf16（fp32 ≈6.8GB 放不下），eager 注意力。
注意：与 0.6B 的 fp32 CPU 基线存在 dtype/设备差异，跨规模比较须带限定。
"""
import json, math, time, pathlib
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT_JSON = BASE / "baseline_qwen17b_gpu.json"
OUT_PT = BASE / "baseline_qwen17b_gpu_logits.pt"

N_GEN = 24
WARMUP = 1
DEVICE = "cuda:0"
DTYPE = torch.bfloat16

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

print("loading tokenizer ...")
tok = AutoTokenizer.from_pretrained(MP)

print("loading model (bf16, cuda, eager) ...")
model = AutoModelForCausalLM.from_pretrained(
    MP, dtype=DTYPE, device_map=DEVICE, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

free, total = torch.cuda.mem_get_info(DEVICE)
cfg = model.config
report = {
    "model_path": MP,
    "device": DEVICE,
    "device_name": torch.cuda.get_device_name(0),
    "dtype": str(DTYPE),
    "cuda_runtime": torch.version.cuda,
    "vram_free_MB": round(free / 1024**2, 1),
    "vram_total_MB": round(total / 1024**2, 1),
    "config": {
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "num_hidden_layers": cfg.num_hidden_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_key_value_heads,
        "vocab_size": cfg.vocab_size,
        "tie_word_embeddings": getattr(cfg, "tie_word_embeddings", None),
    },
    "n_gen": N_GEN, "warmup": WARMUP,
    "prompts": PROMPTS,
    "results": {},
}

ce = torch.nn.CrossEntropyLoss()


def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    loss = ce(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).item()
    return math.exp(loss), loss


def generate(ids, n_gen=N_GEN):
    model(ids, use_cache=True)
    nxt = ids[:, -1:]
    past = None
    lats, gens, logits = [], [], []
    for _ in range(n_gen):
        t0 = time.perf_counter()
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        if DEVICE.startswith("cuda"):
            torch.cuda.synchronize()
        lats.append(time.perf_counter() - t0)
        lg = out.logits[:, -1].detach().float()
        logits.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        gens.append(tok.decode(nxt[0]))
    return lats, "".join(gens), torch.cat(logits, dim=0)


baseline_logits = {}
for tag, text in PROMPTS.items():
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    ppl, loss = ppl_prompt(ids)
    for _ in range(WARMUP):
        generate(ids, n_gen=4)
    lats, gens, logits = generate(ids)
    baseline_logits[tag] = logits.cpu()
    report["results"][tag] = {
        "prompt_tokens": int(ids.shape[1]),
        "ppl": ppl, "ce_loss": loss,
        "decode_ms_median": float(torch.tensor(lats).median() * 1000),
        "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
        "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
        "generated": gens,
    }
    print(tag, report["results"][tag])

# 记录权重/激活显存占用
if DEVICE.startswith("cuda"):
    report["vram_alloc_MB"] = round(torch.cuda.memory_allocated(0) / 1024**2, 1)
    report["vram_reserved_MB"] = round(torch.cuda.memory_reserved(0) / 1024**2, 1)

json.dump(report, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
torch.save(baseline_logits, OUT_PT)
print("\nsaved", OUT_JSON)
print("saved", OUT_PT)
