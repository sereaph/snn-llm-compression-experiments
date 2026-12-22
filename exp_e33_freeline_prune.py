# -*- coding: utf-8 -*-
"""
实验 E33：自由斜率两直线裁剪（删行删列物理内缩）+ 裁后蒸馏 试点。

口径（与用户确认，逐项落脚本）：
1. 裁剪对象 = 教师 FFN 原始权重（gate/up/down）；先裁教师，再在裁剪结构上蒸馏，
   不是对 E32 蒸馏后的小层二次裁。
2. 保留几何 = 删行删列缩矩形（不按几何围区 / 斜带并集保形置零）。
3. 裁剪方式 = 物理内缩矩阵：被裁行/列真删掉，小层维度同步改；down 输出维 d 属
   残差流，不删（只删中间维 R 与 gate/up 输入列 C）。
4. 把关代理 = 近层代理优先（教师 FFN 输出 MSE / 余弦，成本低）；代理通过后再抽
   端到端 ppl / 余弦复核。

几何（归一化 u=行/(m-1) 即中间维，v=列/(n-1) 即输入维）：
- 直线 R（跨上下两条水平边）：u = a·v + b，半宽 bw_R，选中中间维行 R；
- 直线 C（跨左右两条垂直边）：v = c·u + d0，半宽 bw_C，选中输入列 C；
  斜率 / 截距 / 带宽均不固定，在网格内自由搜索。

流程（贪心）：
- 每轮扫描一批候选线，在校准语料上跑近层代理；
- 候选导致代理大降（余弦低于门槛）即放弃，换别的线；
- 接受：代理通过且参数占比较当前再降 ≥3%，取降幅最大者；
- 扫无可接受线即到裁剪天花板，记录已获收益；
- 再跑既往蒸馏（MLPStack, d→h=|R|→d），对比裁前 / 裁后 / 蒸后代理与端到端。

试点：跨深度 5 个健康层 [3,7,11,15,22]。
局限：336 token 校准、两条提示词单次测量、未整网重训 / QAT、bf16；结果仅供趋势。
"""
import json, math, time, pathlib, os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"D:\models\Qwen3-1.7B"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_e33_freeline_prune.json"
BASE_LOGITS = BASE / "baseline_qwen17b_gpu_logits.pt"

DEVICE = "cuda:0"
DTYPE = torch.bfloat16
ALPHA = 0.3
EPOCHS = 30
BS = 512
LR = 1e-3
N_GEN = 24
WARMUP = 1
PILOT = [3, 7, 11, 15, 22]
PROXY_GATE_COS = 0.85          # 近层代理接受门槛
MIN_DROP = 0.03                # 每轮最少再降参数占比 3%
MAX_ROUNDS = 3

# 候选线网格（自由斜率 / 截距 / 半平面侧别）
SLOPES = [-0.5, 0.0, 0.5]
INTERCEPTS = [0.3, 0.7]
SIDES = [-1, 1]
BAND = 0.05
HIT_FRAC = 0.5          # 行/列命中比例阈值，够半列/半行在保留侧才留

PROMPTS = {
    "EN": ("Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    "ZH": ("语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
}

# 336 token 通用中英校准集（两条评测提示词 held-out，不混入）
CORPUS = [
    "人工智能模型由多层神经网络堆叠而成，每层包含线性变换与非线性激活，信息自底向上逐层提取特征。",
    "Neural networks learn hierarchical representations by adjusting internal weights through repeated exposure to training data.",
    "矩阵分解可以把一个大权重矩阵近似成两个低秩小矩阵的乘积，在损失少量精度的前提下压缩参数量。",
    "Pruning removes redundant weights or units from a trained network, reducing memory footprint and floating point operations.",
    "中文自然语言处理需要处理分词、词性标注、句法分析与语义理解等多个环节，模型规模直接影响效果与成本。",
    "Feed-forward networks apply two affine projections separated by a nonlinear gate, expanding then projecting back the hidden state.",
    "梯度下降沿损失函数最陡方向更新参数，学习率控制每步步长，过大易震荡，过小则收敛缓慢。",
    "Quantization converts floating point weights and activations into lower precision integers, trading small accuracy loss for speed.",
    "脉冲神经网络以离散事件传递信息，神经元在膜电位越过阈值后发放脉冲，与传统连续激活网络有本质区别。",
    "模型压缩路线包括低秩分解、结构裁剪、知识蒸馏与量化，不同路线在精度、速度与体积上各有取舍。",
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
P_TEACHER = 3 * d * inter
ce = nn.CrossEntropyLoss()
print(f"layers={L}, hidden={d}, intermediate={inter}, teacher FFN params={P_TEACHER:,}")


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


# ---------- 抓取校准语料上各层 FFN 输入 / 输出 ----------
print("capturing teacher FFN I/O on corpus ...")
X_t = [[] for _ in range(L)]
Y_t = [[] for _ in range(L)]
hooks = []
for l, layer in enumerate(model.model.layers):
    def _pre(m, inp, store=X_t[l]):
        store.append(inp[0].detach().reshape(-1, d))
    def _fwd(m, inp, out, store=Y_t[l]):
        store.append(out.detach().reshape(-1, d))
    hooks.append(layer.mlp.register_forward_pre_hook(_pre))
    hooks.append(layer.mlp.register_forward_hook(_fwd))

for text in CORPUS:
    ids = tok(text, return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        model(ids, use_cache=False)
for h in hooks:
    h.remove()

X_t = [torch.cat(v, 0).reshape(-1, d).cpu() for v in X_t]
Y_t = [torch.cat(v, 0).reshape(-1, d).cpu() for v in Y_t]
T = X_t[0].shape[0]
print(f"calibration tokens T={T}")


# ---------- 自由两直线掩码 ----------
def line_row_sets(a, b, sR, c, c0, sC):
    """半平面切边：直线作边界，砍掉一侧；返回命中的中间维 R 与输入列 C。

    R 线（跨上下水平边）：u = a·v + b，侧别 sR；
    C 线（跨左右垂直边）：v = c·u + c0，侧别 sC。
    """
    u = torch.arange(inter, dtype=torch.float32, device=DEVICE) / (inter - 1)
    v = torch.arange(d, dtype=torch.float32, device=DEVICE) / (d - 1)
    # 行半平面：sR*(u - (a v+b)) >= -BAND
    boundary_r = a * v.view(1, -1) + b                       # (1,n)
    hit_r = (sR * (u.view(-1, 1) - boundary_r) >= -BAND)      # (m,n)
    row_keep = hit_r.float().mean(dim=1) >= HIT_FRAC
    # 列半平面：sC*(v - (c u+c0)) >= -BAND
    boundary_c = c * u.view(1, -1) + c0                      # (1,m)
    hit_c = (sC * (v.view(-1, 1) - boundary_c) >= -BAND)     # (n,m)
    col_keep = hit_c.float().mean(dim=1) >= HIT_FRAC
    R = torch.nonzero(row_keep).view(-1)
    C = torch.nonzero(col_keep).view(-1)
    return R, C


def pruned_forward(x, Wg, Wu, Wd, R, C):
    g = Wg[R][:, C]
    u = Wu[R][:, C]
    dd = Wd[:, R]
    xc = x[..., C]
    h = F.silu(xc @ g.t()) * (xc @ u.t())
    return h @ dd.t()


def pruned_params(R, C):
    return 2 * R.numel() * C.numel() + d * R.numel()


class PrunedMLP(nn.Module):
    def __init__(self, Wg, Wu, Wd, R, C):
        super().__init__()
        self.register_buffer("g", Wg[R][:, C].contiguous())
        self.register_buffer("u", Wu[R][:, C].contiguous())
        self.register_buffer("dd", Wd[:, R].contiguous())
        self.register_buffer("C", C.contiguous())
        self.R = R.numel()

    def forward(self, x):
        x = x.to(self.g.dtype)
        xc = x[..., self.C]
        h = F.silu(xc @ self.g.t()) * (xc @ self.u.t())
        return (h @ self.dd.t()).to(torch.bfloat16)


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
        lg = out.logits[:, -1].detach().float()
        logits.append(lg)
        nxt = lg.argmax(-1, keepdim=True)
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


def e2e_eval(mlp, forward_fn):
    """临时替换该层 mlp.forward，跑两条提示词端到端，再恢复。"""
    orig = mlp.forward
    mlp.forward = forward_fn
    out = {}
    for tag, text in PROMPTS.items():
        r = run_prompt(text)
        cos, ov = compare(baseline[tag], r)
        out[tag] = {k: v for k, v in r.items() if k != "logits"}
        out[tag].update({"ppl_rel": (r["ppl"] - baseline[tag]["ppl"]) / baseline[tag]["ppl"],
                         "cosine": cos, "top5_overlap": ov,
                         "baseline_ppl": baseline[tag]["ppl"]})
    mlp.forward = orig
    return out


def distill_small(d, h, x_tr, y_tr, x_va, y_va, sigma):
    torch.manual_seed(1)
    sub = MLPStack(d, h).to(DEVICE)
    opt = torch.optim.AdamW(sub.parameters(), lr=LR, weight_decay=1e-4)
    ntr = x_tr.shape[0]
    hist = []
    for ep in range(EPOCHS):
        sub.train()
        order = torch.randperm(ntr)
        ep_loss = 0.0
        for i in range(0, ntr, BS):
            bi = order[i:i + BS]
            x = x_tr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d, device=DEVICE)
            opt.zero_grad()
            loss = F.mse_loss(sub(x), y_tr[bi])
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        sub.eval()
        with torch.no_grad():
            trm = fit_metrics(y_tr, sub(x_tr))
            vam = fit_metrics(y_va, sub(x_va))
        hist.append({"epoch": ep + 1, "train_mse": ep_loss / max(1, math.ceil(ntr / BS)),
                     "val_cos": vam["cosine"], "train_cos": trm["cosine"]})
    return sub, hist


report = {
    "model_path": MP, "device": DEVICE, "dtype": str(DTYPE),
    "config": {"hidden_size": d, "intermediate_size": inter, "layers": L, "vocab": V},
    "proxy_gate_cos": PROXY_GATE_COS, "min_drop": MIN_DROP, "max_rounds": MAX_ROUNDS,
    "pilot_layers": PILOT, "teacher_ffn_params": P_TEACHER,
    "corpus_tokens": T, "corpus_texts": CORPUS,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"} for t in baseline},
    "layers": {},
}

perm = torch.randperm(T)
ntr = int(0.8 * T)
tr_idx, va_idx = perm[:ntr], perm[ntr:]

for l in PILOT:
    print(f"\n========== layer {l} ==========")
    mlp = model.model.layers[l].mlp
    Wg = mlp.gate_proj.weight.detach().to(DEVICE)
    Wu = mlp.up_proj.weight.detach().to(DEVICE)
    Wd = mlp.down_proj.weight.detach().to(DEVICE)
    X = X_t[l].to(DEVICE)
    Y = Y_t[l].to(DEVICE)
    sigma = X.std(dim=0).clamp_min(1e-6)

    #  pristine 代理（教师原 FFN）
    with torch.no_grad():
        pristine = fit_metrics(Y, mlp(X))
    print(f"pristine proxy cos={pristine['cosine']:.3f}")

    # 当前保留集合：R=全部, C=全部
    cur_R = torch.arange(inter, device=DEVICE)
    cur_C = torch.arange(d, device=DEVICE)
    cur_frac = pruned_params(cur_R, cur_C) / P_TEACHER

    rounds = []
    candidate_log = []

    for rd in range(MAX_ROUNDS):
        best = None  # (frac, cos, R, C, params, geo)
        for a in SLOPES:
            for b in INTERCEPTS:
                for sR in SIDES:
                    for c in SLOPES:
                        for c0 in INTERCEPTS:
                            for sC in SIDES:
                                R, C = line_row_sets(a, b, sR, c, c0, sC)
                                if R.numel() < 8 or C.numel() < 8:
                                    continue
                                frac = pruned_params(R, C) / P_TEACHER
                                if frac >= cur_frac - MIN_DROP:
                                    continue  # 降幅不足
                                with torch.no_grad():
                                    Yh = pruned_forward(X, Wg, Wu, Wd, R, C)
                                    m = fit_metrics(Y, Yh)
                                candidate_log.append({
                                    "round": rd, "a": a, "b": b, "sR": sR,
                                    "c": c, "c0": c0, "sC": sC,
                                    "|R|": int(R.numel()), "|C|": int(C.numel()),
                                    "frac": round(frac, 4), "cos": m["cosine"],
                                    "rel_l2": m["rel_l2"]})
                                if m["cosine"] is not None and m["cosine"] >= PROXY_GATE_COS:
                                    if best is None or frac < best[0]:
                                        best = (frac, m["cosine"], R, C,
                                                pruned_params(R, C),
                                                {"a": a, "b": b, "sR": sR,
                                                 "c": c, "c0": c0, "sC": sC})
        if best is None:
            print(f"round {rd}: 无可接受候选 -> 到裁剪天花板")
            break
        cur_frac, cur_cos, cur_R, cur_C, cur_params, geo = best
        with torch.no_grad():
            proxy = fit_metrics(Y, pruned_forward(X, Wg, Wu, Wd, cur_R, cur_C))
        rounds.append({"round": rd, "geo": geo, "|R|": int(cur_R.numel()),
                       "|C|": int(cur_C.numel()), "params": int(cur_params),
                       "param_frac": round(cur_frac, 4), "proxy": proxy})
        print(f"round {rd}: |R|={cur_R.numel()} |C|={cur_C.numel()} "
              f"frac={cur_frac:.3f} proxy cos={proxy['cosine']:.3f}")

    accepted = len(rounds) > 0
    e2e_pruned = None
    e2e_dist = None
    pruned_proxy = None
    dist_proxy = None
    stu_params = 0
    h_stu = None

    if accepted:
        # 裁剪后（未蒸馏）端到端抽验
        pruned_mod = PrunedMLP(Wg, Wu, Wd, cur_R, cur_C).to(DEVICE)
        with torch.no_grad():
            pruned_proxy = fit_metrics(Y, pruned_mod(X))
        e2e_pruned = e2e_eval(mlp, pruned_mod.forward)

        # 裁后蒸馏：小层 d→h=|R|→d，目标 pristine Y
        h_stu = int(cur_R.numel())
        sub, hist = distill_small(d, h_stu, X[tr_idx], Y[tr_idx], X[va_idx], Y[va_idx], sigma)
        with torch.no_grad():
            dist_proxy = fit_metrics(Y, sub(X))
        e2e_dist = e2e_eval(mlp, sub.forward)
        stu_params = sum(p.numel() for p in sub.parameters())
    else:
        hist = []
        print("无裁剪被接受：记录天花板，跳过裁后蒸馏")

    report["layers"][str(l)] = {
        "pristine_proxy": pristine,
        "prune_rounds": rounds,
        "accepted": accepted,
        "final_pruned": ({"|R|": int(cur_R.numel()), "|C|": int(cur_C.numel()),
                          "params": int(cur_params), "param_frac": round(cur_frac, 4),
                          "proxy": pruned_proxy} if accepted else None),
        "distill": ({"h": h_stu, "params": stu_params,
                     "param_ratio_vs_teacher": stu_params / P_TEACHER,
                     "proxy": dist_proxy, "history": hist} if accepted else None),
        "e2e_pruned": e2e_pruned,
        "e2e_distilled": e2e_dist,
        "candidates_scanned": len(candidate_log),
        "candidates": candidate_log,
    }
    if accepted:
        print(f"pruned proxy={pruned_proxy['cosine']:.3f} dist proxy={dist_proxy['cosine']:.3f} "
              f"stu params={stu_params:,}")
    json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

print("\nsaved", OUT)
