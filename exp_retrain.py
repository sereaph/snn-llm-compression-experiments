# -*- coding: utf-8 -*-
"""
实验十七（E17）：低成本局部重训对照（不完全解冻）。

背景：E14/E15 的多层臂用校准高斯 C 逐层独立拟合，无层间补偿，多层替换后
困惑度严重退化。本项在不做整网完全解冻的前提下，先做开销最小的一档：
冻结主干全部原始权重，只训练被替换的小层，用真实增广（R 配方：真实抓取
样本 + 0.3σ 高斯噪声）对冻结教师做蒸馏，看重训后能否向基线恢复。

选择臂：last4（层 24–27）。它是多层臂中退化最轻的一档（E14：EN ppl 314、
ZH 395）；单层臂 E13 已用 R 配方训练过，多层臂更能观察低成本重训的边际。

口径与限制：
- 主干冻结，不放开相邻层权重，因此本档**不构成层间补偿**；真正的整网联合
  微调（解冻周边层 / 整网低学习率）开销大，本轮不做，列入未验证项。
- 两条短提示词、单次测量；R 样本量小；未做 QAT；跨文本泛化未验。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
WDIR = BASE / "sub_weights"
RDIR = WDIR / "retrain_last4"
RDIR.mkdir(parents=True, exist_ok=True)
OUT = BASE / "exp_retrain.json"

torch.set_num_threads(8)
torch.manual_seed(0)

EPOCHS = 20
BS = 256
ALPHA = 0.3
N_GEN = 24
WARMUP = 1
H = 512
ARM = [24, 25, 26, 27]

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

print("loading model (eager, CPU fp32) ...")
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
print(f"layers={NL}, hidden={d}, intermediate={inter}, arm={ARM}")


class SmallFFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


# ---------------- 1. 抓取目标层真实输入 ----------------
real = {i: [] for i in ARM}
hooks = []
for i in ARM:
    def mk(idx):
        def hook(m, inp, s=real[idx]):
            s.append(inp[0].detach().reshape(-1, d))
        return hook
    hooks.append(layers[i].mlp.register_forward_pre_hook(mk(i)))

for text in PROMPTS.values():
    ids = tok(text, return_tensors="pt").input_ids
    with torch.no_grad():
        model(ids, use_cache=False)
for h in hooks:
    h.remove()

data = {}
for i in ARM:
    X = torch.cat(real[i], dim=0)
    n = X.shape[0]
    perm = torch.randperm(n)
    ntr = int(0.8 * n)
    tr, va = X[perm[:ntr]], X[perm[ntr:]]
    mu = tr.mean(0)
    sigma = tr.std(0).clamp_min(1e-6)
    data[i] = {"tr": tr, "va": va, "mu": mu, "sigma": sigma, "n": n, "ntr": ntr}
    print(f"  layer {i:02d}: real tokens={n} (train {ntr}, val {n - ntr})")

# ---------------- 2. 载入 E14 缓存小层（重训前状态） ----------------
subs = {}
for i in ARM:
    cache = WDIR / f"layer_{i:02d}_mlp512.pt"
    sub = SmallFFN(d, H)
    sub.load_state_dict(torch.load(cache, map_location="cpu"))
    sub.eval()
    subs[i] = sub

trainable = sum(p.numel() for s in subs.values() for p in s.parameters())
print(f"trainable params (replacement FFNs only): {trainable:,}")


def val_cos(i):
    sub = subs[i]
    with torch.no_grad():
        return F.cosine_similarity(layers[i].mlp(data[i]["va"]),
                                   sub(data[i]["va"]), dim=1).mean().item()


before_cos = {i: val_cos(i) for i in ARM}
print("before retrain val cos:", {i: round(v, 4) for i, v in before_cos.items()})


# ---------------- 3. 低成本重训：冻结主干，只训小层 ----------------
def retrain():
    optim = {i: torch.optim.AdamW(subs[i].parameters(), lr=1e-3, weight_decay=1e-4)
             for i in ARM}
    history = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        ep_loss = 0.0
        for i in ARM:
            tr, mu, sigma = data[i]["tr"], data[i]["mu"], data[i]["sigma"]
            ntr = tr.shape[0]
            order = torch.randperm(ntr)
            subs[i].train()
            for b in range(0, ntr, BS):
                bi = order[b:b + BS]
                x = tr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d)
                with torch.no_grad():
                    y = layers[i].mlp(x)
                optim[i].zero_grad()
                F.mse_loss(subs[i](x), y).backward()
                optim[i].step()
            subs[i].eval()
            with torch.no_grad():
                ep_loss += F.mse_loss(subs[i](tr), layers[i].mlp(tr)).item()
        history.append({"epoch": ep + 1, "train_mse": ep_loss / len(ARM),
                        "val_cos": {i: round(val_cos(i), 4) for i in ARM}})
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep + 1:02d} train_mse={ep_loss / len(ARM):.4f} "
                  f"val_cos={history[-1]['val_cos']}")
    wall = time.perf_counter() - t0
    return history, wall


print("\n== cheap retrain (backbone frozen) ==")
history, wall_s = retrain()

after_cos = {i: val_cos(i) for i in ARM}
print("after retrain val cos:", {i: round(v, 4) for i, v in after_cos.items()})

# 保存重训后权重（不覆盖 E14 缓存）
for i in ARM:
    torch.save(subs[i].state_dict(), RDIR / f"layer_{i:02d}_mlp512.pt")

# ---------------- 4. 端到端评测 ----------------
orig_fwd = {i: layers[i].mlp.forward for i in range(NL)}


def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    loss = ce(out.logits[:, :-1, :].reshape(-1, model.config.vocab_size),
              ids[:, 1:].reshape(-1)).item()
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
        lats.append(time.perf_counter() - t0)
        lg = out.logits[:, -1].detach().float()
        logits.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
        gens.append(tok.decode(nxt[0]))
    return lats, "".join(gens), torch.cat(logits, dim=0)


def run_prompt(text):
    ids = tok(text, return_tensors="pt").input_ids
    ppl, loss = ppl_prompt(ids)
    for _ in range(WARMUP):
        generate(ids, n_gen=4)
    lats, gens, logits = generate(ids)
    return {
        "prompt_tokens": ids.shape[1],
        "ppl": ppl, "ce_loss": loss,
        "decode_ms_median": float(torch.tensor(lats).median() * 1000),
        "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
        "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
        "generated": gens,
        "logits": logits,
    }


def compare(base, cand):
    cos = F.cosine_similarity(base["logits"], cand["logits"], dim=1).mean().item()
    top5_b = [set(torch.topk(x, 5).indices.tolist()) for x in base["logits"]]
    ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
          for x, t in zip(cand["logits"], top5_b)]
    return cos, float(sum(ov) / len(ov))


def arm_eval():
    res = {}
    for tag, text in PROMPTS.items():
        r = run_prompt(text)
        res[tag] = {k: v for k, v in r.items() if k != "logits"}
        res[tag]["logits"] = r["logits"]
    return res


def apply_arm():
    for i in ARM:
        layers[i].mlp.forward = subs[i].forward


print("\n== baseline ==")
baseline = arm_eval()

# 重训前：用 E14 缓存状态（subs 已被重训覆盖，这里从缓存重载一份做 before 评测）
before_subs = {}
for i in ARM:
    s = SmallFFN(d, H)
    s.load_state_dict(torch.load(WDIR / f"layer_{i:02d}_mlp512.pt", map_location="cpu"))
    s.eval()
    before_subs[i] = s

print("== before retrain (E14 cache) ==")
for i in ARM:
    layers[i].mlp.forward = before_subs[i].forward
before = arm_eval()
for i in ARM:
    layers[i].mlp.forward = orig_fwd[i]

print("== after retrain ==")
apply_arm()
after = arm_eval()
for i in ARM:
    layers[i].mlp.forward = orig_fwd[i]


def pack(ref, cand):
    out = {}
    for tag in PROMPTS:
        b, c = ref[tag], cand[tag]
        cos, ov = compare(b, c)
        out[tag] = {
            **{k: v for k, v in c.items() if k != "logits"},
            "ppl_rel_vs_baseline": (c["ppl"] - b["ppl"]) / b["ppl"],
            "cosine": cos, "top5_overlap": ov,
            "baseline_ppl": b["ppl"],
            "baseline_decode_ms_median": b["decode_ms_median"],
            "decode_speedup": b["decode_ms_median"] / c["decode_ms_median"],
        }
    return out


report = {
    "arm": "last4", "layers": ARM, "recipe": "R: real samples + 0.3σ Gaussian augment",
    "backbone_frozen": True, "trainable_params": trainable,
    "epochs": EPOCHS, "batch_size": BS, "augment_alpha": ALPHA,
    "n_gen": N_GEN, "warmup": WARMUP, "retrain_wall_s": round(wall_s, 2),
    "per_layer_val_cos": {"before": before_cos, "after": after_cos},
    "history": history,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"} for t in baseline},
    "before": pack(baseline, before),
    "after": pack(baseline, after),
}
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
