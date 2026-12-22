# -*- coding: utf-8 -*-
"""
实验二十七（E27）：隔层（非相邻）蒸馏的收缩比扫描。

承接 E26 的单/两层位收缩比结论，把蒸馏小层布置到一组隔层位置
（alt8 = 12,14,16,18,20,22,24,26，与 E15 隔层臂一致，互不相邻），
在同一批收缩比下扫描，看误差沿残差流传播后，端到端困惑度/余弦/top5/
提速随收缩比如何变化，与 E26 单层、E15 固定 H=512 隔层臂对照。

大层 FFN 参数 P_T = 3·d·inter；小层 d→h→d，P_s = 2·d·h，r = P_s/P_T。
口径（沿用 E26 R 配方）：30 轮、BS 512、AdamW 1e-3、真实输入 +0.3σ 噪声增广；
拟合在真实留出样本上评估；端到端两条提示词自回归续写，测 ppl / logits 余弦 /
top5 重叠 / 解码速度，并统计理论 FFN MAC。

限制：74 真实 token（训练约 59）、单条校准集；仅 alt8 一组隔层排布；
逐层独立拟合、无层间补偿、未整网重训/QAT；两条提示词、单次测量；
CPU 线程抖动未做重复统计。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_interleave_contraction.json"

torch.set_num_threads(8)
torch.manual_seed(0)

LAYERS = [12, 14, 16, 18, 20, 22, 24, 26]
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1

# 目标收缩比 -> 瓶颈维 h（r = 2h/(3·inter) 反解取整），与 E26 一致
RATIOS = {0.05: 230, 0.07: 323, 0.10: 461, 0.13: 599,
          0.15: 691, 0.17: 783, 0.25: 1152, 0.33: 1521}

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
V = model.config.vocab_size
P_TEACHER = 3 * d * inter
ce = nn.CrossEntropyLoss()
print(f"layers={NL}, hidden={d}, intermediate={inter}, teacher FFN params={P_TEACHER:,}")


class MLPStack(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1 = nn.Linear(d, h, bias=False)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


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


def capture_real(mlp, d):
    real_x = []
    for text in PROMPTS.values():
        ids = tok(text, return_tensors="pt").input_ids
        store = {}
        hk = mlp.register_forward_pre_hook(
            lambda m, inp, s=store: s.update(x=inp[0].detach()))
        with torch.no_grad():
            model(ids, use_cache=False)
        hk.remove()
        real_x.append(store["x"].reshape(-1, d))
    return torch.cat(real_x, dim=0)


def train_one(mlp, sub, real_tr, real_va, ntr, sigma):
    opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
    history = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        sub.train()
        order = torch.randperm(ntr)
        ep_loss = 0.0
        for i in range(0, ntr, BS):
            bi = order[i:i + BS]
            x = real_tr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d)
            with torch.no_grad():
                y = mlp(x)
            opt.zero_grad()
            loss = F.mse_loss(sub(x), y)
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sub.eval()
        with torch.no_grad():
            trm = fit_metrics(mlp(real_tr), sub(real_tr))
            vam = fit_metrics(mlp(real_va), sub(real_va))
        history.append({"epoch": ep + 1,
                        "train_mse": ep_loss / max(1, math.ceil(ntr / BS)),
                        "val_cos": vam["cosine"], "train_cos": trm["cosine"]})
    wall = time.perf_counter() - t0
    sub.eval()
    with torch.no_grad():
        realm = fit_metrics(mlp(real_va), sub(real_va))
    return {"train": trm, "val": vam, "real_heldout": realm,
            "history": history, "train_wall_s": round(wall, 2)}


# ---------------- 端到端评测（复用全局 model） ----------------

def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    loss = ce(out.logits[:, :-1, :].reshape(-1, V),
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
    return {"prompt_tokens": ids.shape[1], "ppl": ppl, "ce_loss": loss,
            "decode_ms_median": float(torch.tensor(lats).median() * 1000),
            "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
            "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
            "generated": gens, "logits": logits}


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


def pack(ref, cand):
    out = {}
    for tag in PROMPTS:
        b, c = ref[tag], cand[tag]
        cos, ov = compare(b, c)
        out[tag] = {k: v for k, v in c.items() if k != "logits"}
        out[tag].update({"ppl_rel_vs_baseline": (c["ppl"] - b["ppl"]) / b["ppl"],
                         "cosine": cos, "top5_overlap": ov,
                         "baseline_ppl": b["ppl"],
                         "baseline_decode_ms_median": b["decode_ms_median"],
                         "decode_speedup": b["decode_ms_median"] / c["decode_ms_median"]})
    return out


orig_fwd = {i: layers[i].mlp.forward for i in range(NL)}

report = {
    "d": d, "intermediate": inter, "vocab": V, "layers_total": NL,
    "teacher_ffn_params": P_TEACHER, "arm_layers": LAYERS,
    "alpha": ALPHA, "epochs": EPOCHS, "batch_size": BS, "lr": LR,
    "n_gen": N_GEN, "warmup": WARMUP,
    "ratios": {f"r{int(k*100)}": v for k, v in RATIOS.items()},
    "per_layer_real": {}, "routes": {},
}

# 1. 逐层抓取真实输入并切分训练/留出
layer_data = {}
for i in LAYERS:
    mlp = layers[i].mlp
    X_real = capture_real(mlp, d)
    T = X_real.shape[0]
    sigma = X_real.std(dim=0).clamp_min(1e-6)
    perm = torch.randperm(T)
    ntr = int(0.8 * T)
    real_tr, real_va = X_real[perm[:ntr]], X_real[perm[ntr:]]
    real_stats = {
        "tokens": T, "mean": float(X_real.mean()), "std": float(X_real.std()),
        "rms": float(X_real.pow(2).mean().sqrt()),
        "neg_frac": float((X_real < 0).float().mean()),
        "per_dim_mean_absmax": float(X_real.mean(dim=0).abs().max()),
        "per_dim_std_min": float(sigma.min()), "per_dim_std_max": float(sigma.max()),
    }
    layer_data[i] = {"tr": real_tr, "va": real_va, "ntr": ntr, "sigma": sigma,
                     "stats": real_stats}
    report["per_layer_real"][str(i)] = real_stats
    print(f"layer {i}: {T} tokens, std={real_stats['std']:.3f}, "
          f"neg={real_stats['neg_frac']:.3f}")

# 2. 各收缩比逐层训练小层；缓存到 sub_dict[name][i]
sub_dict = {f"r{int(k*100)}": {} for k in RATIOS}
for ratio, h in RATIOS.items():
    name = f"r{int(ratio*100)}"
    print(f"\n== {name} h={h} ==")
    for i in LAYERS:
        mlp = layers[i].mlp
        ld = layer_data[i]
        torch.manual_seed(1)
        sub = MLPStack(d, h)
        res = train_one(mlp, sub, ld["tr"], ld["va"], ld["ntr"], ld["sigma"])
        params = sum(p.numel() for p in sub.parameters())
        sub_dict[name][i] = sub
        res.update({"h": h, "ratio_target": ratio, "params": params,
                    "param_ratio": params / P_TEACHER, "mac": 2 * d * h})
        report["routes"].setdefault(name, {"per_layer": {}, "h": h,
                                           "params_per_layer": params,
                                           "param_ratio_per_layer": params / P_TEACHER})
        report["routes"][name]["per_layer"][str(i)] = {
            k: v for k, v in res.items() if k != "history"}
        print(f"  layer {i:02d} real-cos="
              f"{res['real_heldout']['cosine'] if res['real_heldout']['cosine'] is not None else float('nan'):.3f}")

# 3. 未训练随机对照（h=461，第 10% 档）
ctrl_subs = {}
for i in LAYERS:
    torch.manual_seed(7)
    ctrl_subs[i] = MLPStack(d, 461)
report["routes"]["ctrl"] = {"kind": "control", "h": 461, "ratio_target": 0.10,
                            "per_layer": {}}
for i in LAYERS:
    mlp = layers[i].mlp
    va = layer_data[i]["va"]
    m = fit_metrics(mlp(va), ctrl_subs[i](va))
    report["routes"]["ctrl"]["per_layer"][str(i)] = {"real_heldout": m}

# 4. 基线端到端
print("\n== baseline ==")
baseline = arm_eval()
report["baseline"] = {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                      for t in baseline}

# 5. 逐臂绑定隔层小层并评测
def bind(layer_subs):
    for i, sub in layer_subs.items():
        layers[i].mlp.forward = sub.forward


def unbind(layer_set):
    for i in layer_set:
        layers[i].mlp.forward = orig_fwd[i]


def microbench_arm(layer_subs, reps=50):
    x = torch.randn(8, d)
    for sub in layer_subs.values():
        sub.eval()
    for _ in range(3):
        for sub in layer_subs.values():
            sub(x)
    t0 = time.perf_counter()
    for _ in range(reps):
        for sub in layer_subs.values():
            sub(x)
    return float((time.perf_counter() - t0) / reps * 1000)


for name, subs in sub_dict.items():
    print(f"\n== arm {name} ==")
    bind(subs)
    after = arm_eval()
    mb = microbench_arm(subs)
    unbind(LAYERS)
    entry = pack(baseline, after)
    n = len(LAYERS)
    sub_mac = 2 * d * report["routes"][name]["h"]
    total_mac = (NL - n) * P_TEACHER + n * sub_mac
    report["routes"][name].update({
        "microbench_ms": mb,
        "ffn_mac": total_mac,
        "mac_ratio_vs_baseline": total_mac / (NL * P_TEACHER),
        "after": entry,
    })

print("\n== arm ctrl (untrained) ==")
bind(ctrl_subs)
after = arm_eval()
unbind(LAYERS)
report["routes"]["ctrl"]["after"] = pack(baseline, after)
ctrl_mac = (NL - len(LAYERS)) * P_TEACHER + len(LAYERS) * 2 * d * 461
report["routes"]["ctrl"].update({
    "ffn_mac": ctrl_mac,
    "mac_ratio_vs_baseline": ctrl_mac / (NL * P_TEACHER),
})

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
