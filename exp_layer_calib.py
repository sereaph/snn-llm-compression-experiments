# -*- coding: utf-8 -*-
"""
实验十二（E12）：按真实层输入分布校准训练集，重跑两条小层路线。

前两项实验（E10 随机初始化 MLP、E11 低秩删参）都用 N(0,1) 随机高斯作训练集，
与真实层输入分布差距大。本项先用少量真实样本前向，抓取目标层输入的均值/方差/
负偏等统计，据此生成三种训练数据并对照：
  G —— 标准高斯 N(0,1)（复现 E10/E11 口径）；
  C —— 校准高斯：按真实输入逐维均值 μ、标准差 σ 缩放；
  R —— 真实输入加高斯增广（小样本，每轮叠加 α·σ·z）。

两条架构：SmallFFN（中间维 512，随机初始化）、LowRankFFN（秩 64，SVD 初始化）。
拟合指标：逐样本余弦、相对 L2、MSE；另在真实留出样本上评估迁移。替换进模型后
与完整模型基线比较 ppl、top1/top5、余弦、绝对差，并含随机/未微调对照。
"""
import json, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_layer_calib.json"
torch.set_num_threads(8)
torch.manual_seed(0)

ALPHA = 0.3
EPOCHS = 30
BS = 512
N = 4096

CONTEXTS = {
    "EN": ("The purpose of this document is to explore whether a pretrained transformer "
           "language model can be converted into a spiking neural network by mapping "
           "fixed activations onto spike rates."),
    "ZH": ("本文将考察一个预训练语言模型能否通过把固定激活映射为脉冲发放率的方式，"
           "被转换为脉冲神经网络。"),
}

print("loading model (eager) ...")
tok = AutoTokenizer.from_pretrained(MP)
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32,
                                             attn_implementation="eager")
model.eval()
for p in model.parameters():
    p.requires_grad_(False)

LAYER = 13
mlp = model.model.layers[LAYER].mlp
d = model.config.hidden_size
inter = model.config.intermediate_size
ce = nn.CrossEntropyLoss()
print(f"target layer={LAYER}, hidden={d}, intermediate={inter}")


# ---------------- 架构 ----------------
class SmallFFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


class LowRankFFN(nn.Module):
    def __init__(self, d, inter, r):
        super().__init__()
        self.g1 = nn.Linear(d, r, bias=False)
        self.g2 = nn.Linear(r, inter, bias=False)
        self.u1 = nn.Linear(d, r, bias=False)
        self.u2 = nn.Linear(r, inter, bias=False)
        self.d1 = nn.Linear(inter, r, bias=False)
        self.d2 = nn.Linear(r, d, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        g = self.g2(self.act(self.g1(x)))
        u = self.u2(self.u1(x))
        return self.d2(self.d1(self.act(g) * u))


def svd_init(lin1, lin2, W, r):
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    A = S[:r].unsqueeze(1) * Vh[:r, :]
    B = U[:, :r]
    lin1.weight.data.copy_(A)
    lin2.weight.data.copy_(B)


def fit_metrics(y, yh):
    m = torch.isfinite(y).all(dim=1) & torch.isfinite(yh).all(dim=1)
    total = y.shape[0]
    y, yh, n = y[m], yh[m], int(m.sum())
    out = {"finite_frac": n / total if total else None}
    if n == 0:
        out.update({"cosine": None, "rel_l2": None, "mse": None})
        return out
    cos = F.cosine_similarity(y, yh, dim=1).mean().item()
    rel = ((yh - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-9)).mean().item()
    out.update({"cosine": cos, "rel_l2": rel, "mse": F.mse_loss(yh, y).item()})
    return out


# ---------------- 抓取真实层输入 ----------------
real_x = []
for text in CONTEXTS.values():
    ids = tok(text, return_tensors="pt").input_ids
    store = {}
    hk = mlp.register_forward_pre_hook(lambda m, inp, s=store: s.update(x=inp[0].detach()))
    with torch.no_grad():
        model(ids, use_cache=False)
    hk.remove()
    real_x.append(store["x"].reshape(-1, d))
X_real = torch.cat(real_x, dim=0)
T = X_real.shape[0]

mu = X_real.mean(dim=0)
sigma = X_real.std(dim=0).clamp_min(1e-6)
real_stats = {
    "tokens": T,
    "mean": float(X_real.mean()), "std": float(X_real.std()),
    "rms": float(X_real.pow(2).mean().sqrt()),
    "neg_frac": float((X_real < 0).float().mean()),
    "per_dim_mean_absmax": float(mu.abs().max()),
    "per_dim_std_min": float(sigma.min()), "per_dim_std_max": float(sigma.max()),
}
print("real input stats:", real_stats)

perm = torch.randperm(T)
ntr = int(0.8 * T)
real_tr, real_va = X_real[perm[:ntr]], X_real[perm[ntr:]]

# 合成数据集 G / C
with torch.no_grad():
    Xg = torch.randn(N, d)
    Yg = mlp(Xg)
    Xc = mu + sigma * torch.randn(N, d)
    Yc = mlp(Xc)
sp = torch.randperm(N)
tr, va = sp[:int(0.9 * N)], sp[int(0.9 * N):]


def train_one(sub, recipe):
    opt = torch.optim.AdamW(sub.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        sub.train()
        if recipe == "R":
            order = torch.randperm(ntr)
            for i in range(0, ntr, BS):
                bi = order[i:i + BS]
                x = real_tr[bi] + ALPHA * sigma * torch.randn(bi.numel(), d)
                with torch.no_grad():
                    y = mlp(x)
                opt.zero_grad()
                loss = F.mse_loss(sub(x), y)
                loss.backward()
                opt.step()
        else:
            Xd, Yd = (Xg, Yg) if recipe == "G" else (Xc, Yc)
            order = torch.randperm(N)
            for i in range(0, N, BS):
                bi = order[i:i + BS]
                opt.zero_grad()
                loss = F.mse_loss(sub(Xd[bi]), Yd[bi])
                loss.backward()
                opt.step()
    sub.eval()
    with torch.no_grad():
        if recipe == "R":
            trm = fit_metrics(mlp(real_tr), sub(real_tr))
            vam = fit_metrics(mlp(real_va), sub(real_va))
        else:
            trm = fit_metrics(Yd[tr], sub(Xd[tr]))
            vam = fit_metrics(Yd[va], sub(Xd[va]))
        realm = fit_metrics(mlp(real_va), sub(real_va))
    return {"train": trm, "val": vam, "real_heldout": realm}


# ---------------- 训练矩阵：架构 × 数据 ----------------
ARCHS = ["mlp512", "lr64"]
RECIPES = ["G", "C", "R"]
results = {"layer": LAYER, "d": d, "intermediate": inter,
           "real_stats": real_stats, "alpha": ALPHA, "epochs": EPOCHS,
           "runs": {}}
trained = {}

for arch in ARCHS:
    trained[arch] = {}
    for recipe in RECIPES:
        torch.manual_seed(1)
        if arch == "mlp512":
            sub = SmallFFN(d, 512)
        else:
            sub = LowRankFFN(d, inter, 64)
            svd_init(sub.g1, sub.g2, mlp.gate_proj.weight.detach(), 64)
            svd_init(sub.u1, sub.u2, mlp.up_proj.weight.detach(), 64)
            svd_init(sub.d1, sub.d2, mlp.down_proj.weight.detach(), 64)
        metrics = train_one(sub, recipe)
        results["runs"][f"{arch}_{recipe}"] = metrics
        trained[arch][recipe] = sub
        rv = metrics["real_heldout"]
        vc = metrics["val"].get("cosine")
        print(f"{arch} {recipe}: real-val cos={rv['cosine']:.4f} "
              f"rel_l2={rv['rel_l2']:.4f} mse={rv['mse']:.4e} | "
              f"val cos={vc if vc is not None else 'NA'}")


# ---------------- 替换评测 ----------------
def forward(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    lg = out.logits[0, -1].detach().float()
    loss = ce(out.logits[:, :-1, :].reshape(-1, model.config.vocab_size),
              ids[:, 1:].reshape(-1)).item()
    top1 = int(lg.argmax())
    top5 = [int(x) for x in torch.topk(lg, 5).indices]
    return {"logits": lg.numpy(), "loss": loss, "ppl": math.exp(loss),
            "top1": top1, "top5": top5}


def compare(base, cand):
    bl = torch.from_numpy(base["logits"])
    cl = torch.from_numpy(cand["logits"])
    diff = (cl - bl).abs()
    return {"ppl_base": base["ppl"], "ppl_cand": cand["ppl"],
            "ppl_rel": (cand["ppl"] - base["ppl"]) / base["ppl"],
            "top1_same": bool(cand["top1"] == base["top1"]),
            "top5_overlap": len(set(cand["top5"]) & set(base["top5"])) / 5,
            "cosine": F.cosine_similarity(bl, cl, dim=0).item(),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean())}


baseline = {t: forward(tok(text, return_tensors="pt").input_ids)
            for t, text in CONTEXTS.items()}
results["baseline_ppl"] = {t: baseline[t]["ppl"] for t in baseline}

orig_forward = mlp.forward
swapped = {}
for arch in ARCHS:
    swapped[arch] = {}
    for recipe in ["C", "R"]:
        sub = trained[arch][recipe]
        out = {}
        for tag, text in CONTEXTS.items():
            ids = tok(text, return_tensors="pt").input_ids
            mlp.forward = sub.forward
            out[tag] = compare(baseline[tag], forward(ids))
            mlp.forward = orig_forward
        swapped[arch][recipe] = out
results["swapped_trained"] = swapped

# 对照：随机初始化 MLP、未微调 SVD 低秩
controls = {}
torch.manual_seed(7)
ctrl_mlp = SmallFFN(d, 512)
torch.manual_seed(1)
ctrl_lr = LowRankFFN(d, inter, 64)
svd_init(ctrl_lr.g1, ctrl_lr.g2, mlp.gate_proj.weight.detach(), 64)
svd_init(ctrl_lr.u1, ctrl_lr.u2, mlp.up_proj.weight.detach(), 64)
svd_init(ctrl_lr.d1, ctrl_lr.d2, mlp.down_proj.weight.detach(), 64)
for name, ctrl in [("mlp512", ctrl_mlp), ("lr64", ctrl_lr)]:
    out = {}
    for tag, text in CONTEXTS.items():
        ids = tok(text, return_tensors="pt").input_ids
        mlp.forward = ctrl.forward
        out[tag] = compare(baseline[tag], forward(ids))
        mlp.forward = orig_forward
    controls[name] = out
results["swapped_control"] = controls

json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
