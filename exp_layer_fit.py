# -*- coding: utf-8 -*-
"""
实验十（E10）：单层小层拟合大层（瓶颈中间维压缩）

设想：取模型中一个代表层的 FFN（1024 -> 1024），用更小中间维的同构门控 MLP
作小层；在随机生成、线性无关的输入数据上拟合冻结大层的行为，预期充分拟合甚至
过拟合；随后把小层替换进模型，在真实 EN/ZH 样本上评测效果。

口径：
- 冻结大层全程不训练；小层可训练，AdamW，MSE 回归。
- 随机输入 X ~ N(0,1)，样本数 N > 输入维，保证列满秩、线性无关。
- 拟合指标：逐样本余弦、相对 L2（||ŷ-y||/||y||）、MSE；随机划分 90% 训练 / 10% 验证。
- 替换评测：与完整模型基线比较困惑度、top1/top5、logits 余弦、绝对差。
- 对照：未训练的同结构小层直接替换。
"""
import json, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
OUT = r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility\exp_layer_fit.json"
torch.set_num_threads(8)
torch.manual_seed(0)

CONTEXTS = {
    "EN": ("The purpose of this document is to explore whether a pretrained transformer "
           "language model can be converted into a spiking neural network by mapping "
           "fixed activations onto spike rates."),
    "ZH": ("本文将考察一个预训练语言模型能否通过把固定激活映射为脉冲发放率的方式，"
           "被转换为脉冲神经网络。"),
}

# ---------------- 加载 ----------------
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
print("mlp submodules:", [(n, tuple(m.weight.shape)) for n, m in mlp.named_children()
                          if hasattr(m, "weight")])


# ---------------- 小层：同构门控 MLP，中间维 h 缩小 ----------------
class SmallFFN(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.gate = nn.Linear(d, h, bias=False)
        self.up = nn.Linear(d, h, bias=False)
        self.down = nn.Linear(h, d, bias=False)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


def fit_metrics(y, yh):
    cos = F.cosine_similarity(y, yh, dim=1).mean().item()
    rel = ((yh - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-9)).mean().item()
    return {"cosine": cos, "rel_l2": rel, "mse": F.mse_loss(yh, y).item()}


# ---------------- 随机线性无关数据 ----------------
N = 4096
X = torch.randn(N, d)
with torch.no_grad():
    Y = mlp(X)

perm = torch.randperm(N)
n_train = int(0.9 * N)
tr, va = perm[:n_train], perm[n_train:]
Xtr, Xva, Ytr, Yva = X[tr], X[va], Y[tr], Y[va]

RANKS = [256, 512, 768]
EPOCHS = 30
BS = 512

subs = {}
results = {"layer": LAYER, "d": d, "intermediate": inter,
           "random": {"N": N, "distribution": "N(0,1), full rank"},
           "ranks": []}

for h in RANKS:
    torch.manual_seed(1)
    sub = SmallFFN(d, h)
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
        trm = fit_metrics(Ytr, sub(Xtr))
        vam = fit_metrics(Yva, sub(Xva))
    n_params = sum(p.numel() for p in sub.parameters())
    orig_params = d * inter * 3
    entry = {"h": h, "params": n_params,
             "orig_params": orig_params,
             "param_ratio": n_params / orig_params,
             "train": trm, "val": vam}
    results["ranks"].append(entry)
    subs[h] = sub
    print(f"h={h} params={n_params:,} ({n_params/orig_params*100:.1f}% of FFN) "
          f"val cos={vam['cosine']:.4f} rel_l2={vam['rel_l2']:.4f} "
          f"mse={vam['mse']:.4e}")


# ---------------- 真实样本：拟合质量 + 替换评测 ----------------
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


baseline = {}
real_fit = {}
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
    for h, sub in subs.items():
        sub.eval()
        with torch.no_grad():
            real_fit[tag][str(h)] = fit_metrics(y, sub(x))

results["baseline_ppl"] = {t: baseline[t]["ppl"] for t in baseline}
results["real_fit"] = real_fit

# 替换：选中间维 h=512 的训练小层；另做未训练对照
SWAP_H = 512
trained = subs[SWAP_H]

# 保存原始 forward，便于恢复
orig_forward = mlp.forward

swapped = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    mlp.forward = trained.forward
    swapped[tag] = forward(ids)
    mlp.forward = orig_forward
    swapped[tag] = compare(baseline[tag], swapped[tag])
results["swapped_trained"] = {"h": SWAP_H, "by": swapped}

# 未训练对照
torch.manual_seed(7)
control = SmallFFN(d, SWAP_H)
ctrl = {}
for tag, text in CONTEXTS.items():
    ids = tok(text, return_tensors="pt").input_ids
    mlp.forward = control.forward
    ctrl[tag] = forward(ids)
    mlp.forward = orig_forward
    ctrl[tag] = compare(baseline[tag], ctrl[tag])
results["swapped_control"] = {"h": SWAP_H, "by": ctrl}

json.dump(results, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
