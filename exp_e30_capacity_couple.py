# -*- coding: utf-8 -*-
"""
实验 E30：1.7B 问题层扩容扩样 + 局部耦合重训。

承接 E29（顺序蒸馏，r=0.17，仅 74 token 两条提示词）暴露的异常层 L0/L2/L27。

口径（与用户确认）：
- 容量：r=0.25 单档，瓶颈 h=2304（学生 ≈9.42M 参数 / 教师 FFN 37.75M）。
- 扩样：构建普世 EN/ZH 多段校准语料（不含原始两条评测提示词），在教师前向上
  抓取各层 FFN 输入/输出；原始两条提示词只留作端到端评测。
- 两阶段：
  A. 问题层单独蒸馏：L0/L2/L27 各自在扩容语料上独立拟合（R 增广 0.3σ）。
  B. 局部耦合重训：±1 窗口 {0,1} / {1,2,3} / {26,27}，联合优化器训练窗口内
     小层；主干冻结；损失 = 窗口 FFN 输出 MSE + 校准文本 logit KL（温度蒸馏）。
- 仅蒸馏 FFN；嵌入/lm_head、注意力、RMSNorm、残差保持原样。

局限：校准语料规模仍有限、单条/单次测量；未整网重训/QAT；bf16；未测长文本、
多语言与代码；邻层小层为随机初始化联训，未复用教师权重。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_e30_capacity_couple.json"
BASE_LOGITS = BASE / "baseline_qwen17b_gpu_logits.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
ALPHA = 0.3
EPOCHS_A = 30
EPOCHS_B = 20
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1
R_TARGET = 0.25
KL_TEMP = 2.0
KL_WEIGHT = 1.0

# 原始两条提示词：仅评测，不进校准集
PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

# 普世校准语料：通用科普 / 日常 / 叙事 / 历史，多段中英，不含上面两条技术提示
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

PROBLEM = [0, 2, 27]
WINDOWS = {"w_L0": [0, 1], "w_L2": [1, 2, 3], "w_L27": [26, 27]}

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
H = int(round(R_TARGET * 3 * inter / 2))
ce = nn.CrossEntropyLoss()
print(f"layers={L}, hidden={d}, inter={inter}, vocab={V}, teacher FFN={P_TEACHER:,}, h={H}")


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


# ---------- 抓取教师 FFN I/O ----------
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
print("capturing teacher eval-prompt I/O (recon reference) ...")
Xv, Yv = capture_teacher(list(PROMPTS.values()))

# ---------- 端到端评测 ----------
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
    "r_target": R_TARGET, "bottleneck_h": H, "teacher_ffn_params": P_TEACHER,
    "alpha": ALPHA, "epochs_a": EPOCHS_A, "epochs_b": EPOCHS_B, "batch_size": BS,
    "lr": LR, "kl_temp": KL_TEMP, "kl_weight": KL_WEIGHT,
    "corpus_tokens": int(Xc[0].shape[0]), "corpus_passages": len(CORPUS),
    "problem_layers": PROBLEM, "windows": WINDOWS,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"} for t in baseline},
    "stage_a": {}, "stage_b": {},
}

# ---------- Stage A：问题层单独蒸馏（扩容语料 + 加宽） ----------
print("\n===== Stage A: standalone =====")
stage_a_subs = {}
for p in PROBLEM:
    X, Y = Xc[p], Yc[p]
    n = X.shape[0]
    perm = torch.randperm(n)
    ntr = int(0.8 * n)
    tr, va = perm[:ntr], perm[ntr:]
    Xtr, Xva, Ytr, Yva = X[tr], X[va], Y[tr], Y[va]
    sigma = Xtr.std(dim=0).clamp_min(1e-6)

    torch.manual_seed(1)
    sub = MLPStack(d, H).to(DEVICE)
    opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
    history = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS_A):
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
        recon = fit_metrics(Yv[p], sub(Xv[p]))
    params = sum(x.numel() for x in sub.parameters())

    model.model.layers[p].mlp.forward = sub.forward
    after = eval_arm()
    model.model.layers[p].mlp.forward = orig_fwd[p]

    stage_a_subs[p] = sub
    report["stage_a"][str(p)] = {
        "h": H, "params": params, "param_ratio": params / P_TEACHER,
        "train_wall_s": round(wall, 2), "corpus_val": corpus_val,
        "eval_recon": recon, "history": history, "after": after,
    }
    print(f"L{p} corpus_val cos={corpus_val['cosine']:.3f} eval_recon={recon['cosine']:.3f} "
          f"EN ppl={after['EN']['ppl']:.1f} cos={after['EN']['cosine']:.3f} "
          f"ZH ppl={after['ZH']['ppl']:.1f} cos={after['ZH']['cosine']:.3f}")

# ---------- Stage B：±1 窗口局部耦合重训 ----------
print("\n===== Stage B: coupled window retrain =====")


def forward_window(ids, win, no_grad):
    """前向一次，返回 logits 与窗口各层 FFN 输出（逐 token）。"""
    store = {l: [] for l in win}
    hooks = []
    for l in win:
        def _fwd(m, inp, out, idx=l):
            o = out.detach() if no_grad else out
            store[idx].append(o.reshape(-1, d))
        hooks.append(model.model.layers[l].mlp.register_forward_hook(_fwd))
    if no_grad:
        with torch.no_grad():
            out = model(ids, use_cache=False)
    else:
        out = model(ids, use_cache=False)
    for h in hooks:
        h.remove()
    outs = {l: torch.cat(v, 0) for l, v in store.items()}
    return out.logits, outs


for wname, win in WINDOWS.items():
    print(f"\n-- window {wname} {win} --")
    subs = {}
    for l in win:
        if l in stage_a_subs:
            subs[l] = stage_a_subs[l]
        else:
            torch.manual_seed(1)
            subs[l] = MLPStack(d, H).to(DEVICE)
    for l in win:
        model.model.layers[l].mlp.forward = subs[l].forward

    params = sum(x.numel() for s in subs.values() for x in s.parameters())
    opt = torch.optim.AdamW(sum((list(s.parameters()) for s in subs.values()), []),
                            lr=LR, weight_decay=1e-4)
    history = []
    t0 = time.perf_counter()

    for ep in range(EPOCHS_B):
        ep_mse, ep_kl, n_doc = 0.0, 0.0, 0
        for text in CORPUS:
            ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
            # 教师前向（恢复原始 mlp）取目标 logits 与 FFN 输出
            for l in win:
                model.model.layers[l].mlp.forward = orig_fwd[l]
            t_logits, t_out = forward_window(ids, win, True)
            # 学生前向
            for l in win:
                model.model.layers[l].mlp.forward = subs[l].forward
            s_logits, s_out = forward_window(ids, win, False)

            # FFN 输出 MSE（窗口各层逐 token）
            mse = sum(F.mse_loss(s_out[l].float(), t_out[l].float()) for l in win) / len(win)
            # logit KL 温度蒸馏
            tl = t_logits[:, :-1, :].float()
            sl = s_logits[:, :-1, :].float()
            log_p = F.log_softmax(sl / KL_TEMP, dim=-1)
            q = F.softmax(tl / KL_TEMP, dim=-1)
            kl = F.kl_div(log_p, q, reduction="batchmean") * (KL_TEMP ** 2)
            loss = mse + KL_WEIGHT * kl

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_mse += mse.item()
            ep_kl += kl.item()
            n_doc += 1
        history.append({"epoch": ep + 1, "mse": ep_mse / n_doc, "kl": ep_kl / n_doc})
        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  epoch {ep+1:02d} mse={ep_mse/n_doc:.4f} kl={ep_kl/n_doc:.4f}")

    wall = time.perf_counter() - t0
    after = eval_arm()
    # 留存状态后恢复原始
    state = {l: subs[l].state_dict() for l in win}
    for l in win:
        model.model.layers[l].mlp.forward = orig_fwd[l]

    report["stage_b"][wname] = {
        "window": win, "trainable_params": params, "retrain_wall_s": round(wall, 2),
        "history": history, "after": after,
        "state_keys": [f"layer_{l}" for l in win],
    }
    print(f"{wname} EN ppl={after['EN']['ppl']:.1f} cos={after['EN']['cosine']:.3f} "
          f"ZH ppl={after['ZH']['ppl']:.1f} cos={after['ZH']['cosine']:.3f}")

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
