# -*- coding: utf-8 -*-
"""
实验十一（E11）：大层激进低秩删参 + 随机数据跟随拟合。

与 E10（随机初始化小层从头拟合）对照：本项先把冻结大层的三个权重矩阵做 SVD
低秩截断，删到指定秩，得到一个 I/O 不变、参数量更小的低秩小层；再在随机线性
无关数据上微调保留下来的因子，让小层跟随大层行为。

口径：
- 目标层换为第 6 层 FFN（区别于 E10 的第 13 层）。
- 低秩分解 W ≈ B·A，A 为 r×in、B 为 out×r；三矩阵各自截断到秩 r。
- 随机输入 X ~ N(0,1)，N=4096 列满秩；冻结大层产出目标 Y。
- 记录截断保留的奇异值能量占比；分别记录“仅 SVD 截断”与“SVD + 微调”两套指标。
- 拟合指标：逐样本余弦、相对 L2、MSE；90% 训练 / 10% 验证。
- 替换评测：与完整模型基线比较 ppl、top1/top5、余弦、绝对差；对照为未微调的 SVD 小层。
"""
import json, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_layer_prune.json"
torch.set_num_threads(8)
torch.manual_seed(0)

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

LAYER = 6
mlp = model.model.layers[LAYER].mlp
d = model.config.hidden_size
inter = model.config.intermediate_size
ce = nn.CrossEntropyLoss()
print(f"target layer={LAYER}, hidden={d}, intermediate={inter}")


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
    A = S[:r].unsqueeze(1) * Vh[:r, :]          # r x in
    B = U[:, :r]                                # out x r
    lin1.weight.data.copy_(A)
    lin2.weight.data.copy_(B)
    energy = float((S[:r] ** 2).sum() / (S ** 2).sum())
    return energy


def fit_metrics(y, yh):
    cos = F.cosine_similarity(y, yh, dim=1).mean().item()
    rel = ((yh - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-9)).mean().item()
    return {"cosine": cos, "rel_l2": rel, "mse": F.mse_loss(yh, y).item()}


# 随机线性无关数据
N = 4096
X = torch.randn(N, d)
with torch.no_grad():
    Y = mlp(X)
perm = torch.randperm(N)
n_train = int(0.9 * N)
tr, va = perm[:n_train], perm[n_train:]
Xtr, Xva, Ytr, Yva = X[tr], X[va], Y[tr], Y[va]

RANKS = [32, 64, 128]
EPOCHS = 30
BS = 512
orig_params = d * inter * 3

results = {"layer": LAYER, "d": d, "intermediate": inter,
           "random": {"N": N, "distribution": "N(0,1), full rank"},
           "orig_ffn_params": orig_params, "ranks": []}
subs = {}

for r in RANKS:
    torch.manual_seed(1)
    sub = LowRankFFN(d, inter, r)
    eg = svd_init(sub.g1, sub.g2, mlp.gate_proj.weight.detach(), r)
    eu = svd_init(sub.u1, sub.u2, mlp.up_proj.weight.detach(), r)
    ed = svd_init(sub.d1, sub.d2, mlp.down_proj.weight.detach(), r)

    with torch.no_grad():
        pre_tr = fit_metrics(Ytr, sub(Xtr))
        pre_va = fit_metrics(Yva, sub(Xva))

    opt = torch.optim.AdamW(sub.parameters(), lr=1e-3, weight_decay=1e-4)
    for ep in range(EPOCHS):
        sub.train()
        order = torch.randperm(n_train)
        for i in range(0, n_train, BS):
            bi = order[i:i + BS]
            opt.zero_grad()
            loss = F.mse_loss(sub(Xtr[bi]), Ytr[bi])
            loss.backward()
            opt.step()
    sub.eval()
    with torch.no_grad():
        post_tr = fit_metrics(Ytr, sub(Xtr))
        post_va = fit_metrics(Yva, sub(Xva))

    n_params = sum(p.numel() for p in sub.parameters())
    entry = {"r": r, "params": n_params, "param_ratio": n_params / orig_params,
             "svd_energy": {"gate": eg, "up": eu, "down": ed},
             "pre_finetune": {"train": pre_tr, "val": pre_va},
             "post_finetune": {"train": post_tr, "val": post_va}}
    results["ranks"].append(entry)
    subs[r] = sub
    print(f"r={r} params={n_params:,} ({n_params/orig_params*100:.1f}% of FFN) "
          f"energy g/u/d={eg:.3f}/{eu:.3f}/{ed:.3f} | "
          f"pre val cos={pre_va['cosine']:.4f} mse={pre_va['mse']:.4e} | "
          f"post val cos={post_va['cosine']:.4f} mse={post_va['mse']:.4e}")


# ---------------- 真实样本 + 替换评测 ----------------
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


baseline, real_fit = {}, {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    baseline[tag] = forward(ids)
    store = {}
    hk = mlp.register_forward_pre_hook(lambda m, inp, s=store: s.update(x=inp[0].detach()))
    with torch.no_grad():
        model(ids, use_cache=False)
    hk.remove()
    x = store["x"]
    with torch.no_grad():
        y = mlp(x)
    real_fit[tag] = {}
    for r, sub in subs.items():
        sub.eval()
        with torch.no_grad():
            real_fit[tag][str(r)] = fit_metrics(y, sub(x))

results["baseline_ppl"] = {t: baseline[t]["ppl"] for t in baseline}
results["real_fit"] = real_fit

# 替换：取中间秩 r=64 的微调小层；对照为同秩未微调 SVD 小层
SWAP_R = 64
trained = subs[SWAP_R]
orig_forward = mlp.forward

swapped = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    mlp.forward = trained.forward
    swapped[tag] = compare(baseline[tag], forward(ids))
    mlp.forward = orig_forward
results["swapped_trained"] = {"r": SWAP_R, "by": swapped}

# 未微调 SVD 对照（重新从 SVD 初始化，避免被微调污染）
torch.manual_seed(1)
control = LowRankFFN(d, inter, SWAP_R)
svd_init(control.g1, control.g2, mlp.gate_proj.weight.detach(), SWAP_R)
svd_init(control.u1, control.u2, mlp.up_proj.weight.detach(), SWAP_R)
svd_init(control.d1, control.d2, mlp.down_proj.weight.detach(), SWAP_R)
ctrl = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    mlp.forward = control.forward
    ctrl[tag] = compare(baseline[tag], forward(ids))
    mlp.forward = orig_forward
results["swapped_control"] = {"r": SWAP_R, "by": ctrl}

json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
