# -*- coding: utf-8 -*-
"""
实验十五（E15）：隔一层换一层 vs 连续替换对照。

E14 的连续替换臂把末尾若干层整片换掉；本实验把同样数量的被替换层打散为
隔层排布，比较误差在残差流上的传播差异。数据口径与 E14 一致：
- 少量真实提示词前向抓各层 FFN 输入的逐维 μ、σ，生成校准合成 x = μ + σ⊙z；
- MLP-512 逐层独立拟合，无层间补偿、不整网重训；
- 两条提示词自回归续写，测端到端时延、吞吐、困惑度、logits 余弦与 top5 重叠。

对照设计（被替换层数相同）：
- 8 层：连续 last8 = 20..27（E14 已测，结果见 exp_multilayer.json）；
        隔层 alt8 = 12,14,16,18,20,22,24,26。
- 14 层：连续 last14 = 14..27（E14 已测）；
         隔层 alt14_even = 0,2,...,26；alt14_odd = 1,3,...,27。
本脚本只重跑基线与三条隔层臂；连续臂数值从 E14 结果读取用于对照。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
WDIR = BASE / "sub_weights"
WDIR.mkdir(parents=True, exist_ok=True)
OUT = BASE / "exp_interleave.json"
E14 = BASE / "exp_multilayer.json"

torch.set_num_threads(8)
torch.manual_seed(0)

N = 2048
EPOCHS = 20
BS = 512
N_GEN = 24
WARMUP = 2
H = 512

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

print("loading model (eager) ...")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

layers = model.model.layers
NL = len(layers)
d = model.config.hidden_size
inter = model.config.intermediate_size
ce = nn.CrossEntropyLoss()
print(f"layers={NL}, hidden={d}, intermediate={inter}")


class SmallFFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


# ---------------- 1. 抓取各层真实输入统计 ----------------
real = {i: [] for i in range(NL)}
hooks = []
for i, L in enumerate(layers):
    def mk(idx):
        def hook(m, inp, s=real[idx]):
            s.append(inp[0].detach().reshape(-1, d))
        return hook
    hooks.append(L.mlp.register_forward_pre_hook(mk(i)))

for text in PROMPTS.values():
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        model(ids, use_cache=False)
for h in hooks:
    h.remove()

stats = {}
for i in range(NL):
    X = torch.cat(real[i], dim=0)
    stats[i] = {"mu": X.mean(0), "sigma": X.std(0).clamp_min(1e-6)}
print(f"captured real inputs for {NL} layers")

# ---------------- 2. 隔层臂定义并训练所需小层 ----------------
ARMS = {
    "alt8": [12, 14, 16, 18, 20, 22, 24, 26],
    "alt14_even": list(range(0, NL, 2)),
    "alt14_odd": list(range(1, NL, 2)),
}
train_layers = sorted({i for v in ARMS.values() for i in v})
print("train layers:", train_layers)

subs = {}
for i in train_layers:
    cache = WDIR / f"layer_{i:02d}_mlp512.pt"
    torch.manual_seed(1)
    sub = SmallFFN(d, H)
    if cache.exists():
        sub.load_state_dict(torch.load(cache, map_location="cpu"))
    else:
        mu, sigma = stats[i]["mu"], stats[i]["sigma"]
        with torch.no_grad():
            X = mu + sigma * torch.randn(N, d)
            Y = layers[i].mlp(X)
        opt = torch.optim.AdamW(sub.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(EPOCHS):
            sub.train()
            order = torch.randperm(N)
            for b in range(0, N, BS):
                bi = order[b:b + BS]
                opt.zero_grad()
                F.mse_loss(sub(X[bi]), Y[bi]).backward()
                opt.step()
        sub.eval()
        torch.save(sub.state_dict(), cache)
    subs[i] = sub
    with torch.no_grad():
        Xv = torch.cat(real[i], dim=0)
        cos = F.cosine_similarity(layers[i].mlp(Xv), sub(Xv), dim=1).mean().item()
    stats[i]["sub_real_cos"] = cos
    print(f"  layer {i:02d} ready, real-fit cos={cos:.3f}")


# ---------------- 3. 端到端评测 ----------------
def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    loss = ce(out.logits[:, :-1, :].reshape(-1, model.config.vocab_size),
              ids[:, 1:].reshape(-1)).item()
    return math.exp(loss), loss


def autoregress(ids, n_gen=N_GEN):
    model(ids, use_cache=True)
    nxt = ids[:, -1:]
    past = None
    lats, gens, logits = [], [], []
    for _ in range(n_gen):
        t0 = time.perf_counter()
        out = model(nxt, past_key_values=past, use_cache=True)
        past = out.past_key_values
        lats.append(time.perf_counter() - t0)
        lg = out.logits[:, -1].detach().float()
        logits.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        gens.append(tok.decode(nxt[0]))
    return lats, gens, torch.cat(logits, dim=0)


orig_fwd = {i: layers[i].mlp.forward for i in range(NL)}


def eval_arm(layer_set):
    for i in layer_set:
        layers[i].mlp.forward = subs[i].forward
    res = {}
    for tag, text in PROMPTS.items():
        ids = tok(text, return_tensors="pt").input_ids
        ppl, loss = ppl_prompt(ids)
        for _ in range(WARMUP):
            autoregress(ids, n_gen=4)
        lats, gens, logits = autoregress(ids)
        res[tag] = {
            "prompt_tokens": ids.shape[1],
            "ppl": ppl, "ce_loss": loss,
            "decode_ms_median": float(torch.tensor(lats).median() * 1000),
            "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
            "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
            "generated": "".join(gens),
            "logits": logits,
        }
    for i in layer_set:
        layers[i].mlp.forward = orig_fwd[i]
    return res


print("\n== baseline ==")
baseline = eval_arm([])
arms = {"baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                     for t in baseline}}

for name, layer_set in ARMS.items():
    print(f"\n== {name} (n={len(layer_set)}, layers={layer_set}) ==")
    arm = eval_arm(layer_set)
    entry = {}
    for tag in PROMPTS:
        b, c = baseline[tag], arm[tag]
        cos = F.cosine_similarity(b["logits"], c["logits"], dim=1).mean().item()
        top5_b = [set(torch.topk(x, 5).indices.tolist()) for x in b["logits"]]
        ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
              for x, t in zip(c["logits"], top5_b)]
        entry[tag] = {
            **{k: v for k, v in c.items() if k != "logits"},
            "ppl_rel": (c["ppl"] - b["ppl"]) / b["ppl"],
            "cosine": float(cos),
            "top5_overlap": float(sum(ov) / len(ov)),
            "baseline_ppl": b["ppl"],
            "baseline_decode_ms_median": b["decode_ms_median"],
            "decode_speedup": b["decode_ms_median"] / c["decode_ms_median"],
        }
    arms[name] = entry

# 理论 MAC
orig_mac = 3 * d * inter
sub_mac = 3 * d * H
mac = {}
for name, layer_set in [("baseline", [])] + list(ARMS.items()):
    total = (NL - len(layer_set)) * orig_mac + len(layer_set) * sub_mac
    mac[name] = {"ffn_mac": total, "mac_ratio_vs_baseline": total / (NL * orig_mac)}

# 并入 E14 连续臂作对照（只读，不重跑）
e14 = json.load(open(E14, encoding="utf-8")) if E14.exists() else {}
contig = {}
for k in ("last8", "last14"):
    if k in e14.get("results", {}):
        contig[k] = e14["results"][k]

report = {"layers": NL, "d": d, "intermediate": inter, "hidden_sub": H,
          "N": N, "epochs": EPOCHS, "n_gen": N_GEN, "warmup": WARMUP,
          "arms": {k: v for k, v in ARMS.items()},
          "per_layer_real_cos": {str(i): round(stats[i]["sub_real_cos"], 4)
                                 for i in train_layers},
          "mac": mac, "results": arms, "contiguous_e14": contig}
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
