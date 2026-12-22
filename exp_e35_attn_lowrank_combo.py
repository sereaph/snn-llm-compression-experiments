# -*- coding: utf-8 -*-
"""
实验 E35：在 E34 combo 基础上，再用低秩蒸馏压注意力投影。

口径（与用户确认）：
- 注意力压缩：低秩蒸馏 Q/K/V/O 四个投影，保留 16 query 头 / 8 KV 头 / head_dim=128
  不变；每个投影换成 in->h->out 低秩学生（无偏置、无内部激活）。
- 删层判定：沿用 E29/E34 归类，不重设阈值；删除 L0/L2/L9/L14/L24/L27 共 6 层，
  18 个健康层蒸 FFN，L1/L5/L10/L26 保留教师原样。
- 装配基线：E34 combo（删 6 + 蒸 FFN 18）上继续叠注意力低秩蒸馏。
- 对照臂：baseline / e34combo（删6+蒸FFN）/ e35combo（再蒸注意力）。

训练口径同 E32/E34：336 token 通用中英 10 段，30 轮、BS 512、AdamW 1e-3、
R 增广 0.3σ；主干冻结，仅训小层。端到端两条提示词抽验 ppl/相对/logits 余弦/top5。

局限：小样本校准、两条提示词单次测量；未整网重训/QAT；bf16；注意力学生与 FFN
学生未联合训练；KV cache 未压缩；极端 ppl 单次不稳定，趋势以余弦/top5 为准。
"""
import json, math, time, pathlib, os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_e35_attn_lowrank_combo.json"
BASE_LOGITS = BASE / "baseline_qwen17b_gpu_logits.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1
FFN_H = 461      # r=0.05 FFN 瓶颈
ATT_H = 256      # 注意力投影低秩瓶颈（激进档）

DELETE = [0, 2, 9, 14, 24, 27]
DISTILL = [3, 4, 6, 7, 8, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 25]
UNTOUCHED = [1, 5, 10, 26]
KEPT = [l for l in range(28) if l not in DELETE]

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
d = cfg.hidden_size
inter = cfg.intermediate_size
V = cfg.vocab_size
L = cfg.num_hidden_layers
P_FFN = 3 * d * inter
ce = nn.CrossEntropyLoss()

n_total = sum(p.numel() for p in model.parameters())
layer_params = [sum(p.numel() for p in model.model.layers[l].parameters()) for l in range(L)]
attn_params_per_layer = [sum(p.numel() for p in model.model.layers[l].self_attn.parameters())
                         for l in range(L)]
print(f"layers={L}, hidden={d}, intermediate={inter}, total={n_total:,}")
print(f"per-layer attn params={attn_params_per_layer[0]:,}, ffn params={P_FFN:,}")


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


# ---------- 抓取校准语料：FFN I/O + 注意力投影 I/O ----------
print("capturing teacher I/O on corpus ...")
X_t = [[] for _ in range(L)]
Y_t = [[] for _ in range(L)]
# 注意力：x 为进入 q/k/v 的 hidden_states；q/k/v/o 为各投影输出；o_in 为 o_proj 输入
A_x = [[] for _ in range(L)]
A_q = [[] for _ in range(L)]
A_k = [[] for _ in range(L)]
A_v = [[] for _ in range(L)]
A_oin = [[] for _ in range(L)]
A_o = [[] for _ in range(L)]
hooks = []
for l, layer in enumerate(model.model.layers):
    sa = layer.self_attn
    hooks.append(layer.mlp.register_forward_pre_hook(
        lambda m, i, s=X_t[l]: s.append(i[0].detach().reshape(-1, d))))
    hooks.append(layer.mlp.register_forward_hook(
        lambda m, i, o, s=Y_t[l]: s.append(o.detach().reshape(-1, d))))
    hooks.append(sa.q_proj.register_forward_pre_hook(
        lambda m, i, s=A_x[l]: s.append(i[0].detach().reshape(-1, d))))
    hooks.append(sa.q_proj.register_forward_hook(
        lambda m, i, o, s=A_q[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
    hooks.append(sa.k_proj.register_forward_hook(
        lambda m, i, o, s=A_k[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
    hooks.append(sa.v_proj.register_forward_hook(
        lambda m, i, o, s=A_v[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
    hooks.append(sa.o_proj.register_forward_pre_hook(
        lambda m, i, s=A_oin[l]: s.append(i[0].detach().reshape(-1, d))))
    hooks.append(sa.o_proj.register_forward_hook(
        lambda m, i, o, s=A_o[l]: s.append(o.detach().reshape(-1, o.shape[-1]))))
for text in CORPUS:
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        model(ids, use_cache=False)
for h in hooks:
    h.remove()

def cat_cpu(v):
    return torch.cat(v, 0).reshape(-1, v[0].shape[-1]).cpu()

X_t = [cat_cpu(v) for v in X_t]
Y_t = [cat_cpu(v) for v in Y_t]
A_x = [cat_cpu(v) for v in A_x]
A_q = [cat_cpu(v) for v in A_q]
A_k = [cat_cpu(v) for v in A_k]
A_v = [cat_cpu(v) for v in A_v]
A_oin = [cat_cpu(v) for v in A_oin]
A_o = [cat_cpu(v) for v in A_o]
T = A_x[0].shape[0]
print(f"calibration tokens T={T}")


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


class LowRank(nn.Module):
    def __init__(self, in_f, out_f, h):
        super().__init__()
        self.down = nn.Linear(in_f, h, bias=False)
        self.up = nn.Linear(h, out_f, bias=False)

    def forward(self, x):
        x = x.to(self.down.weight.dtype)
        return self.up(self.down(x)).to(torch.bfloat16)


perm = torch.randperm(T)
ntr = int(0.8 * T)
tr_idx, va_idx = perm[:ntr], perm[ntr:]


def train_student(X, Y, build, tag):
    sigma = X.std(dim=0).clamp_min(1e-6)
    Xtr, Xva, Ytr, Yva = X[tr_idx], X[va_idx], Y[tr_idx], Y[va_idx]
    torch.manual_seed(1)
    sub = build().to(DEVICE)
    opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
    hist = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        sub.train()
        order = torch.randperm(ntr)
        ep_loss = 0.0
        for i in range(0, ntr, BS):
            bi = order[i:i + BS]
            x = Xtr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d, device=DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(sub(x), Ytr[bi])
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sub.eval()
        with torch.no_grad():
            trm = fit_metrics(Ytr, sub(Xtr))
            vam = fit_metrics(Yva, sub(Xva))
        hist.append({"epoch": ep + 1, "train_mse": ep_loss / max(1, math.ceil(ntr / BS)),
                     "val_cos": vam["cosine"], "train_cos": trm["cosine"]})
    wall = time.perf_counter() - t0
    with torch.no_grad():
        recon = fit_metrics(Y, sub(X))
    return sub, recon, wall, hist


# ---------- 训练 FFN 学生（18 健康层） ----------
print("\n===== train FFN students =====")
ffn_stu = {}
ffn_report = {}
t_ffn0 = time.perf_counter()
for l in DISTILL:
    sub, recon, wall, hist = train_student(
        X_t[l].to(DEVICE), Y_t[l].to(DEVICE),
        lambda: MLPStack(d, FFN_H), f"ffn{l}")
    ffn_stu[l] = sub
    ffn_report[str(l)] = {
        "h": FFN_H, "params": sum(p.numel() for p in sub.parameters()),
        "recon": recon, "train_wall_s": round(wall, 2), "history": hist,
    }
    print(f"  L{l} ffn recon cos={recon['cosine']:.3f} wall={wall:.2f}s")
t_ffn = time.perf_counter() - t_ffn0

# ---------- 训练注意力低秩学生（保留的 22 层 × 4 投影） ----------
print("\n===== train attention low-rank students =====")
attn_stu = {}   # (layer, proj) -> module
attn_report = {}
t_attn0 = time.perf_counter()
for l in KEPT:
    sa = model.model.layers[l].self_attn
    specs = {
        "q": (A_x[l], A_q[l], sa.q_proj.weight.shape[1], sa.q_proj.weight.shape[0]),
        "k": (A_x[l], A_k[l], sa.k_proj.weight.shape[1], sa.k_proj.weight.shape[0]),
        "v": (A_x[l], A_v[l], sa.v_proj.weight.shape[1], sa.v_proj.weight.shape[0]),
        "o": (A_oin[l], A_o[l], sa.o_proj.weight.shape[1], sa.o_proj.weight.shape[0]),
    }
    attn_report[str(l)] = {}
    for proj, (X, Y, in_f, out_f) in specs.items():
        sub, recon, wall, hist = train_student(
            X.to(DEVICE), Y.to(DEVICE),
            lambda in_f=in_f, out_f=out_f: LowRank(in_f, out_f, ATT_H),
            f"attn{l}.{proj}")
        attn_stu[(l, proj)] = sub
        attn_report[str(l)][proj] = {
            "in": in_f, "out": out_f, "h": ATT_H,
            "params": sum(p.numel() for p in sub.parameters()),
            "recon": recon, "train_wall_s": round(wall, 2),
        }
    rc = attn_report[str(l)]
    print(f"  L{l} q={rc['q']['recon']['cosine']:.3f} k={rc['k']['recon']['cosine']:.3f} "
          f"v={rc['v']['recon']['cosine']:.3f} o={rc['o']['recon']['cosine']:.3f}")
t_attn = time.perf_counter() - t_attn0
t_total = t_ffn + t_attn

# ---------- 端到端评测 ----------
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
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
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


baseline_logits = torch.load(BASE_LOGITS)
baseline = {tag: run_prompt(text) for tag, text in PROMPTS.items()}
for tag in PROMPTS:
    baseline[tag]["logits"] = baseline_logits[tag]


def eval_arm():
    out = {}
    for tag, text in PROMPTS.items():
        r = run_prompt(text)
        cos, ov = compare(baseline[tag], r)
        out[tag] = {k: v for k, v in r.items() if k != "logits"}
        out[tag].update({"ppl_rel": (r["ppl"] - baseline[tag]["ppl"]) / baseline[tag]["ppl"],
                         "cosine": cos, "top5_overlap": ov,
                         "baseline_ppl": baseline[tag]["ppl"]})
    return out


orig_layer_fwd = [model.model.layers[l].forward for l in range(L)]
orig_mlp_fwd = [model.model.layers[l].mlp.forward for l in range(L)]
orig_proj_fwd = {}
for l in KEPT:
    sa = model.model.layers[l].self_attn
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        orig_proj_fwd[(l, proj)] = getattr(sa, proj).forward


def identity_forward(hidden_states, *args, **kwargs):
    return hidden_states


def install(arm):
    for l in range(L):
        layer = model.model.layers[l]
        layer.forward = orig_layer_fwd[l]
        layer.mlp.forward = orig_mlp_fwd[l]
        sa = layer.self_attn
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(sa, proj).forward = orig_proj_fwd[(l, proj)] if (l, proj) in orig_proj_fwd \
                else getattr(sa, proj).forward
    if arm == "baseline":
        return
    for l in DELETE:
        model.model.layers[l].forward = identity_forward
    for l in DISTILL:
        model.model.layers[l].mlp.forward = ffn_stu[l].forward
    if arm == "e35combo":
        for l in KEPT:
            sa = model.model.layers[l].self_attn
            getattr(sa, "q_proj").forward = attn_stu[(l, "q")].forward
            getattr(sa, "k_proj").forward = attn_stu[(l, "k")].forward
            getattr(sa, "v_proj").forward = attn_stu[(l, "v")].forward
            getattr(sa, "o_proj").forward = attn_stu[(l, "o")].forward


def retained_params(arm):
    p = n_total
    if arm == "baseline":
        return p
    p -= sum(layer_params[l] for l in DELETE)
    for l in DISTILL:
        p -= P_FFN
        p += sum(q.numel() for q in ffn_stu[l].parameters())
    if arm == "e35combo":
        for l in KEPT:
            p -= attn_params_per_layer[l]
            for proj in ("q", "k", "v", "o"):
                p += sum(q.numel() for q in attn_stu[(l, proj)].parameters())
    return p


def mac_per_token(arm):
    tot = 0.0
    for l in range(L):
        if l in DELETE and arm != "baseline":
            continue
        attn_mac = attn_params_per_layer[l]
        ffn_mac = P_FFN
        if arm in ("e34combo", "e35combo") and l in DISTILL:
            ffn_mac = sum(q.numel() for q in ffn_stu[l].parameters())
        if arm == "e35combo":
            attn_mac = sum(q.numel() for q in attn_stu[(l, "q")].parameters()) \
                     + sum(q.numel() for q in attn_stu[(l, "k")].parameters()) \
                     + sum(q.numel() for q in attn_stu[(l, "v")].parameters()) \
                     + sum(q.numel() for q in attn_stu[(l, "o")].parameters())
        tot += attn_mac + ffn_mac
    return tot


base_mac = mac_per_token("baseline")
arms = ["baseline", "e34combo", "e35combo"]
results = {}
for arm in arms:
    print(f"\n===== arm {arm} =====")
    install(arm)
    retained = retained_params(arm)
    mac = mac_per_token(arm)
    e2e = eval_arm()
    results[arm] = {
        "retained_params": retained,
        "param_ratio_vs_total": retained / n_total,
        "param_reduction": 1 - retained / n_total,
        "weight_gb_bf16": retained * 2 / 1e9,
        "mac_per_token": mac,
        "mac_reduction": 1 - mac / base_mac,
        "e2e": e2e,
    }
    for tag in PROMPTS:
        e = e2e[tag]
        print(f"  {tag} ppl={e['ppl']:.1f} rel={e['ppl_rel']:+.2f} "
              f"cos={e['cosine']:.3f} top5={e['top5_overlap']:.3f}")

# 恢复原样
for l in range(L):
    model.model.layers[l].forward = orig_layer_fwd[l]
    model.model.layers[l].mlp.forward = orig_mlp_fwd[l]
    if l in KEPT:
        sa = model.model.layers[l].self_attn
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            getattr(sa, proj).forward = orig_proj_fwd[(l, proj)]

report = {
    "model_path": MP, "device": DEVICE, "dtype": str(DTYPE),
    "config": {"hidden_size": d, "intermediate_size": inter, "layers": L, "vocab": V},
    "ffn_bottleneck_h": FFN_H, "attn_bottleneck_h": ATT_H,
    "epochs": EPOCHS, "batch_size": BS, "lr": LR, "alpha": ALPHA,
    "corpus_tokens": T, "corpus_passages": len(CORPUS),
    "delete_layers": DELETE, "distill_layers": DISTILL, "untouched_layers": UNTOUCHED,
    "kept_layers": KEPT,
    "total_params": n_total, "teacher_ffn_per_layer": P_FFN,
    "attn_params_per_layer": attn_params_per_layer, "layer_params": layer_params,
    "training_wall_s": {"ffn": round(t_ffn, 2), "attn": round(t_attn, 2),
                        "total": round(t_total, 2)},
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"} for t in baseline},
    "ffn_report": ffn_report, "attn_report": attn_report, "arms": results,
}
json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
print(f"training wall: FFN {t_ffn:.1f}s, attn {t_attn:.1f}s, total {t_total:.1f}s")
