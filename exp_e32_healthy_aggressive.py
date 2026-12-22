# -*- coding: utf-8 -*-
"""
实验 E32：健康层的激进比值蒸馏（反过来验证）。

E29 在 r=0.17 下稳定的 18 个健康层（ppl ≤+20%、余弦 >0.8），本轮压到激进预算
r=0.05 / 0.10，看健康层在小瓶颈下是否也出问题；对照 E29 的 r=0.17。

口径：
- 1.7B / bf16 / cuda eager；仅蒸馏 FFN；嵌入/lm_head/注意力/RMSNorm/残差不动。
- 校准集沿用 E30 的 10 段通用中英文本（336 token）；原始两条提示词 held-out 评测。
- 单蒸，不做联训；30 轮、BS 512、AdamW 1e-3、R 增广 0.3σ。

局限：校准语料规模有限、单次测量；未整网重训/QAT；bf16；未测长文本/多语言/代码；
单层替换口径，未做 E29 式累计前缀前传。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_e32_healthy_aggressive.json"
E29_JSON = BASE / "exp_e29_sequential.json"
BASE_LOGITS = BASE / "baseline_qwen17b_gpu_logits.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1
RATIOS = [0.05, 0.10]
# E29 健康层（ppl ≤+20%、EN/ZH 余弦 >0.8）
LAYERS = [3, 4, 6, 7, 8, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25]

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

CORPUS = [
    "Plants take in carbon dioxide from the air and water from the soil. With sunlight, "
    "their leaves turn these into sugar and oxygen, which supports growth and releases "
    "fresh air for animals to breathe.",
    "The street fills early with bicycles and buses. Vendors set out bread and fruit, "
    "people walk to the station, and the first light spreads over the rooftops.",
    "Long ago, people traded goods along rivers and mountain paths. Goods, words, and "
    "habits moved between towns, and settlements grew where routes met.",
    "The old house stood at the edge of the village. Its windows faced the hill, and "
    "every evening the wind carried the sound of bells from the pasture.",
    "Water changes into vapor when it warms, rises as cloud, and falls again as rain. "
    "This cycle repeats across rivers, fields, and oceans without stopping.",
    "春天田里翻土播种，夏天浇水除草，秋天收割晾晒，冬天修整农具。四季的劳作跟着"
    "节气走，收成好坏也看雨水和日照。",
    "清晨路上自行车和公交车挤在一起，路边摆着早点和水果。人们走向车站，天光慢慢"
    "爬上楼顶，城市一天就这样开始。",
    "老屋坐落在村子边上，窗户对着山坡。每到傍晚，风从牧场吹来，带着铃铛的声音，"
    "屋里的灯便一盏盏亮起来。",
    "水受热变成水汽上升，聚成云，再落成雨。这个循环在河流、田野和海洋之间反复"
    "进行，从不停止。",
    "饭后沿河边走一段，看落叶顺水漂远，听远处街市的人声。日子平淡，但风吹在身上"
    "让人觉得安稳。",
]

print("loading tokenizer ...")
tok = AutoTokenizer.from_pretrained(MP)
print("loading 1.7B (bf16, cuda, eager) ...")
model = AutoModelForCausalLM.from_pretrained(
    MP, dtype=DTYPE, device_map=DEVICE, attn_implementation="eager",
    low_cpu_mem_usage=True,
)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

cfg = model.config
d, inter, V, L = cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size, cfg.num_hidden_layers
P_TEACHER = 3 * d * inter
ce = nn.CrossEntropyLoss()
print(f"layers={L}, hidden={d}, inter={inter}, vocab={V}, teacher FFN={P_TEACHER:,}")

# E29 r=0.17 参考（重建余弦 + 端到端 ppl/余弦），仅作对照挂接
e29 = json.load(open(E29_JSON, encoding="utf-8")) if E29_JSON.exists() else {}
e29_ref = {}
for l, v in e29.get("layers", {}).items():
    e, z = v["after"]["EN"], v["after"]["ZH"]
    e29_ref[int(l)] = {
        "r": 0.17, "recon_cos": v["teacher_recon"]["cosine"],
        "EN": {"ppl": e["ppl"], "cosine": e["cosine"], "ppl_rel": e["ppl_rel_vs_baseline"]},
        "ZH": {"ppl": z["ppl"], "cosine": z["cosine"], "ppl_rel": z["ppl_rel_vs_baseline"]},
    }


class MLPStack(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1 = nn.Linear(d, h, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        x = x.to(self.fc1.weight.dtype)
        out = self.fc2(self.act(self.fc1(x)))
        return out.to(torch.bfloat16)


def fit_metrics(y, yh):
    m = torch.isfinite(y).all(dim=1) & torch.isfinite(yh).all(dim=1)
    n = int(m.sum())
    out = {"finite_frac": n / y.shape[0] if y.shape[0] else None}
    if n == 0:
        out.update({"cosine": None, "rel_l2": None, "mse": None})
        return out
    y, yh = y[m], yh[m]
    out["cosine"] = F.cosine_similarity(yh, y, dim=1).mean().item()
    out["rel_l2"] = ((yh - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-9)).mean().item()
    out["mse"] = F.mse_loss(yh, y).item()
    return out


def capture_teacher(texts):
    X = {l: [] for l in range(L)}
    Y = {l: [] for l in range(L)}
    hooks = []
    for l, layer in enumerate(model.model.layers):
        def _pre(m, inp, store=X[l]):
            store.append(inp[0].detach().reshape(-1, d))
        def _fwd(m, inp, out, store=Y[l]):
            store.append(out.detach().reshape(-1, d))
        hooks.append(layer.mlp.register_forward_pre_hook(_pre))
        hooks.append(layer.mlp.register_forward_hook(_fwd))
    for text in texts:
        ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
        with torch.no_grad():
            model(ids, use_cache=False)
    for h in hooks:
        h.remove()
    X = {l: torch.cat(v, 0) for l, v in X.items()}
    Y = {l: torch.cat(v, 0) for l, v in Y.items()}
    return X, Y


print("capturing teacher corpus I/O ...")
Xc, Yc = capture_teacher(CORPUS)
print("corpus tokens per layer:", Xc[0].shape[0])
Xv, Yv = capture_teacher(list(PROMPTS.values()))

baseline_logits = torch.load(BASE_LOGITS)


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
        torch.cuda.synchronize()
        lats.append(time.perf_counter() - t0)
        logits.append(out.logits[:, -1].detach().float())
        nxt = logits[-1].argmax(-1, keepdim=True)
        gens.append(tok.decode(nxt[0]))
    return lats, "".join(gens), torch.cat(logits, dim=0)


def run_prompt(text):
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    ppl, loss = ppl_prompt(ids)
    for _ in range(WARMUP):
        generate(ids, n_gen=4)
    lats, gens, logits = generate(ids)
    return {"prompt_tokens": int(ids.shape[1]), "ppl": ppl, "ce_loss": loss,
            "decode_ms_median": float(torch.tensor(lats).median() * 1000),
            "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
            "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
            "generated": gens, "logits": logits}


def compare(base, cand):
    bl = base["logits"].to(cand["logits"].device)
    cos = F.cosine_similarity(bl, cand["logits"], dim=1).mean().item()
    top5_b = [set(torch.topk(x, 5).indices.tolist()) for x in bl]
    ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
          for x, t in zip(cand["logits"], top5_b)]
    return cos, float(sum(ov) / len(ov))


baseline = {tag: run_prompt(text) for tag, text in PROMPTS.items()}
for tag in PROMPTS:
    baseline[tag]["logits"] = baseline_logits[tag]


def eval_arm():
    res = {}
    for tag, text in PROMPTS.items():
        r = run_prompt(text)
        cos, ov = compare(baseline[tag], r)
        res[tag] = {k: v for k, v in r.items() if k != "logits"}
        res[tag].update({"ppl_rel_vs_baseline": (r["ppl"] - baseline[tag]["ppl"]) / baseline[tag]["ppl"],
                        "cosine": cos, "top5_overlap": ov, "baseline_ppl": baseline[tag]["ppl"],
                        "decode_speedup": baseline[tag]["decode_ms_median"] / r["decode_ms_median"]})
    return res


orig_fwd = {l: model.model.layers[l].mlp.forward for l in range(L)}
report = {
    "model_path": MP, "device": DEVICE, "dtype": str(DTYPE),
    "config": {"hidden_size": d, "intermediate_size": inter, "layers": L, "vocab": V},
    "teacher_ffn_params": P_TEACHER, "alpha": ALPHA, "epochs": EPOCHS,
    "batch_size": BS, "lr": LR, "ratios": RATIOS,
    "corpus_tokens": int(Xc[0].shape[0]), "corpus_passages": len(CORPUS),
    "layers": LAYERS,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"} for t in baseline},
    "e29_r017_reference": e29_ref, "results": {},
}

for layer in LAYERS:
    print(f"\n===== layer {layer} =====")
    X, Y = Xc[layer], Yc[layer]
    n = X.shape[0]
    perm = torch.randperm(n)
    ntr = int(0.8 * n)
    Xtr, Xva, Ytr, Yva = X[perm[:ntr]], X[perm[ntr:]], Y[perm[:ntr]], Y[perm[ntr:]]
    sigma = Xtr.std(dim=0).clamp_min(1e-6)
    layer_res = {}

    for r in RATIOS:
        h = int(round(r * 3 * inter / 2))
        torch.manual_seed(1)
        sub = MLPStack(d, h).to(DEVICE)
        opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
        history = []
        t0 = time.perf_counter()
        for ep in range(EPOCHS):
            sub.train()
            order = torch.randperm(ntr)
            ep_loss = 0.0
            for i in range(0, ntr, BS):
                bi = order[i:i + BS]
                x = Xtr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d, device=DEVICE)
                with torch.no_grad():
                    y = Ytr[bi]
                opt.zero_grad()
                loss = F.mse_loss(sub(x), y)
                loss.backward()
                opt.step()
                ep_loss += loss.item()
            sub.eval()
            with torch.no_grad():
                trm = fit_metrics(Ytr, sub(Xtr))
                vam = fit_metrics(Yva, sub(Xva))
            history.append({"epoch": ep + 1, "train_mse": ep_loss / max(1, math.ceil(ntr / BS)),
                            "val_cos": vam["cosine"], "train_cos": trm["cosine"]})
        wall = time.perf_counter() - t0

        with torch.no_grad():
            corpus_val = fit_metrics(Yva, sub(Xva))
            recon = fit_metrics(Yv[layer], sub(Xv[layer]))
        params = sum(x.numel() for x in sub.parameters())

        model.model.layers[layer].mlp.forward = sub.forward
        after = eval_arm()
        model.model.layers[layer].mlp.forward = orig_fwd[layer]

        layer_res[f"r{int(r*1000)}"] = {
            "r": r, "h": h, "params": params, "param_ratio": params / P_TEACHER,
            "train_wall_s": round(wall, 2), "train": trm, "corpus_val": corpus_val,
            "eval_recon": recon, "history": history, "after": after,
        }
        print(f"r={r:<5} h={h:<5} train={trm['cosine']:.3f} val={corpus_val['cosine']:.3f} "
              f"recon={recon['cosine']:.3f} EN ppl={after['EN']['ppl']:.1f} "
              f"cos={after['EN']['cosine']:.3f} ZH ppl={after['ZH']['ppl']:.1f} "
              f"cos={after['ZH']['cosine']:.3f}")

    report["results"][str(layer)] = layer_res

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
