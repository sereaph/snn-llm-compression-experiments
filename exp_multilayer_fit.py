# -*- coding: utf-8 -*-
"""
实验十四（E14）：多层替换的端到端收益实测。

思路：
- 真实前向成本高，训练集不直接用真实样本，而是先用少量真实提示词前向一遍，
  抓取每个目标层 FFN 输入的逐维均值 μ、标准差 σ，再生成逐维校准的合成数据
  x = μ + σ⊙z（z~N(0,1)），让合成输入贴近真实边际分布。
- 为避免误差沿残差流累加，优先从靠后的层开始替换；扫描最后 4 / 8 / 14 层，
  并设前 8 层对照臂，比较替换位置对输出偏移的影响。
- 每条臂在真实自回归续写场景下测端到端解码时延、吞吐、困惑度、logits 余弦与
  top5 重叠；另统计理论 FFN MAC 缩减比例。

小层：MLP-512（门控/升维/降维三 Linear + SiLU），与实验十二/十三同构。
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
OUT = BASE / "exp_multilayer.json"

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
    stats[i] = {"mu": X.mean(0), "sigma": X.std(0).clamp_min(1e-6),
                "neg_frac": float((X < 0).float().mean()),
                "std": float(X.std())}
print(f"captured real inputs for {NL} layers")

# ---------------- 2. 定义替换臂并训练所需小层 ----------------
ARMS = {
    "last4": [NL - 4, NL - 3, NL - 2, NL - 1],
    "last8": list(range(NL - 8, NL)),
    "last14": list(range(NL - 14, NL)),
    "first8": list(range(0, 8)),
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
    # 真实留出拟合余弦（同批提示词，仅作内部诊断）
    with torch.no_grad():
        Xv = torch.cat(real[i], dim=0)
        cos = F.cosine_similarity(layers[i].mlp(Xv), sub(Xv), dim=1).mean().item()
    stats[i]["sub_real_cos"] = cos
    print(f"  layer {i:02d} trained, real-fit cos={cos:.3f}")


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


# 保存原始 forward
orig_fwd = {i: layers[i].mlp.forward for i in range(NL)}

print("\n== baseline ==")
baseline = eval_arm([])
arms = {"baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                     for t in baseline}}

for name, layer_set in ARMS.items():
    print(f"\n== {name} (layers {layer_set[0]}..{layer_set[-1]}, n={len(layer_set)}) ==")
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

# 理论 MAC 缩减
orig_mac = 3 * d * inter
sub_mac = 3 * d * H
mac = {}
for name, layer_set in [("baseline", [])] + list(ARMS.items()):
    total = (NL - len(layer_set)) * orig_mac + len(layer_set) * sub_mac
    mac[name] = {"ffn_mac": total, "mac_ratio_vs_baseline": total / (NL * orig_mac)}

report = {"layers": NL, "d": d, "intermediate": inter, "hidden_sub": H,
          "N": N, "epochs": EPOCHS, "n_gen": N_GEN, "warmup": WARMUP,
          "arms": {k: v for k, v in ARMS.items()},
          "per_layer_real_cos": {str(i): round(stats[i]["sub_real_cos"], 4)
                                 for i in train_layers},
          "mac": mac, "results": arms}
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
