# -*- coding: utf-8 -*-
"""
实验二十一（E21）：同维可逆耦合层（iNN）代理嵌入 + 输出层旁路诊断。

背景：E20 的哈希 MLP/DNN、IF-SNN 代理在全词表合成目标上仍拟合不动嵌入，
端到端崩溃。本项回答两个问题：
  1. 若把代理换成同维可逆耦合层（RealNVP 式加性耦合，前向 f / 逆向 f⁻¹，
     不降维、不压参数），可逆性本身能否保住嵌入几何；
  2. 端到端崩溃是否混入输出层不可逆性/主干漂移：在头级旁路口径下，
     不经 28 层前向、不挂任何代理输出头，直接用教师 lm_head 矩阵比对
     代理向量与教师向量的 logits/top5，隔离嵌入侧问题。

路线：
  SVD r256       —— 低秩裁剪基线（不重训，对照 E19/E20）；
  INN coupling   —— 哈希码 → 投影到 1024 → 两层交替加性耦合（可逆）；
  HashMLP        —— E20 同口径 DNN 对照，同轮次重训；
  INN 未训练     —— 随机对照，区分蒸馏收益与结构本身。

口径与限制：
- 合成目标来自教师原表随机词元；真实 token 仅分布内抽查；
- 输出侧 lm_head 全程教师表，头级旁路不经过主干；
- 单次测量；CPU；未做整网重训/QAT；未见 token 泛化未验。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_embed_inn.json"

torch.set_num_threads(8)
torch.manual_seed(0)

EPOCHS = 30
BS = 512
LR = 1e-3
N_SYN = 8192
N_VAL_RAND = 4096
N_GEN = 24
WARMUP = 1
K = 2048
HB = 64
NH = 2
HIDDEN = 256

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

embed = model.model.embed_tokens
E = embed.weight.detach()
V, d = E.shape
ce = nn.CrossEntropyLoss()
print(f"vocab={V}, hidden={d}, embed params={E.numel():,}")

id_seqs = {t: tok(text, return_tensors="pt").input_ids[0] for t, text in PROMPTS.items()}
real_ids = torch.unique(torch.cat(list(id_seqs.values())))
val_rand = torch.randperm(V)[:N_VAL_RAND]
print(f"real tokens={len(real_ids)}, held-out random={len(val_rand)}")


def buckets(ids):
    b0 = (ids.to(torch.long) * 1103515245 + 12345) % K
    b1 = (ids.to(torch.long) * 2654435761 + 67890) % K
    return b0, b1


# ---------------- 可逆加性耦合层 ----------------
class Coupling(nn.Module):
    """交替掩码的加性耦合：y_b = x_b + t(x_a)；可逆，逆向 x_b = y_b - t(x_a)。"""

    def __init__(self, dim, hidden, even=True):
        super().__init__()
        self.dim = dim
        self.even = even
        self.net = nn.Sequential(
            nn.Linear(dim // 2, hidden), nn.SiLU(),
            nn.Linear(hidden, dim // 2))
        idx = torch.arange(dim)
        if even:
            self.mask_a = (idx % 2 == 0)
            self.mask_b = (idx % 2 == 1)
        else:
            self.mask_a = (idx % 2 == 1)
            self.mask_b = (idx % 2 == 0)

    def _split(self, x):
        return x[..., self.mask_a], x[..., self.mask_b]

    def forward(self, x):
        xa, xb = self._split(x)
        t = self.net(xa)
        yb = xb + t
        y = torch.empty_like(x)
        y[..., self.mask_a] = xa
        y[..., self.mask_b] = yb
        return y

    def inverse(self, y):
        ya, yb = self._split(y)
        t = self.net(ya)
        xb = yb - t
        x = torch.empty_like(y)
        x[..., self.mask_a] = ya
        x[..., self.mask_b] = xb
        return x


class HashCodes(nn.Module):
    """双哈希码查表（与 E20 一致），供 INN 与 MLP 共用入口。"""

    def __init__(self):
        super().__init__()
        self.emb0 = nn.Embedding(K, HB)
        self.emb1 = nn.Embedding(K, HB)

    def forward(self, ids):
        b0, b1 = buckets(ids)
        return torch.cat([self.emb0(b0), self.emb1(b1)], dim=-1)


class INNProxyFull(nn.Module):
    def __init__(self, dim, hidden=HIDDEN):
        super().__init__()
        self.codes = HashCodes()
        self.proj = nn.Linear(HB * NH, dim)
        self.c1 = Coupling(dim, hidden, even=True)
        self.c2 = Coupling(dim, hidden, even=False)

    def forward(self, ids):
        z = self.proj(self.codes(ids))
        z = self.c1(z)
        z = self.c2(z)
        return z

    def inverse(self, h):
        z = self.c2.inverse(h)
        z = self.c1.inverse(z)
        return z


class HashMLP(nn.Module):
    def __init__(self, dim, hidden=HIDDEN):
        super().__init__()
        self.codes = HashCodes()
        self.fc1 = nn.Linear(HB * NH, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, ids):
        return self.fc2(self.act(self.fc1(self.codes(ids))))


# ---------------- 拟合指标 ----------------
def fit_metrics(y, yh):
    m = torch.isfinite(y).all(dim=1) & torch.isfinite(yh).all(dim=1)
    n = int(m.sum())
    out = {"finite_frac": n / y.shape[0] if y.shape[0] else None}
    if n == 0:
        out.update({"cosine": None, "rel_l2": None, "mse": None})
        return out
    y, yh = y[m], yh[m]
    out["cosine"] = F.cosine_similarity(y, yh, dim=1).mean().item()
    out["rel_l2"] = ((yh - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-9)).mean().item()
    out["mse"] = F.mse_loss(yh, y).item()
    return out


def evaluate_fit(mod):
    with torch.no_grad():
        return {"rand_heldout": fit_metrics(E[val_rand], mod(val_rand)),
                "real_tokens": fit_metrics(E[real_ids], mod(real_ids))}


# ---------------- 头级旁路诊断（不经主干、不挂代理输出头） ----------------
def head_bypass(mod, ids, chunk=128):
    """直接用教师 lm_head 矩阵 E^T 比对代理向量与教师向量的 logits/top5。"""
    cos_list, ov_list, ce_list = [], [], []
    with torch.no_grad():
        for s in range(0, len(ids), chunk):
            bi = ids[s:s + chunk]
            et = E[bi]
            ep = mod(bi)
            lt = et @ E.T
            lp = ep @ E.T
            cos_list.append(F.cosine_similarity(lp, lt, dim=1).mean().item())
            top_t = [set(torch.topk(x, 5).indices.tolist()) for x in lt]
            ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
                  for x, t in zip(lp, top_t)]
            ov_list.append(sum(ov) / len(ov))
            ce_list.append(ce(lp, bi).item())
    return {"logits_cosine": float(sum(cos_list) / len(cos_list)),
            "top5_overlap": float(sum(ov_list) / len(ov_list)),
            "ce": float(sum(ce_list) / len(ce_list))}


def train_surrogate(mod):
    opt = torch.optim.AdamW(mod.parameters(), lr=LR, weight_decay=1e-4)
    history = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        ids = torch.randint(0, V, (N_SYN,))
        perm = torch.randperm(N_SYN)
        ep_loss = 0.0
        for b in range(0, N_SYN, BS):
            bi = ids[perm[b:b + BS]]
            opt.zero_grad()
            loss = F.mse_loss(mod(bi), E[bi])
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        met = evaluate_fit(mod)
        history.append({"epoch": ep + 1,
                        "train_mse": ep_loss / max(1, math.ceil(N_SYN / BS)),
                        "val_cos_rand": met["rand_heldout"]["cosine"],
                        "val_cos_real": met["real_tokens"]["cosine"]})
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  epoch {ep+1:02d} train_mse={ep_loss:.4f} "
                  f"cos_rand={met['rand_heldout']['cosine']:.3f} "
                  f"cos_real={met['real_tokens']['cosine']:.3f}")
    wall = time.perf_counter() - t0
    return history, wall


# ---------------- SVD 基线 ----------------
def svd_route(rank):
    U, S, Vh = torch.linalg.svd(E, full_matrices=False)
    A = U[:, :rank] * S[:rank]
    B = Vh[:rank, :]
    retained = float((S[:rank] ** 2).sum() / (S ** 2).sum())

    class SVDEmbed(nn.Module):
        def __init__(self, A, B):
            super().__init__()
            self.A = A
            self.B = B

        def forward(self, ids):
            return self.A[ids] @ self.B

    return SVDEmbed(A, B), {"rank": rank, "retained_energy": retained,
                            "params": A.numel() + B.numel()}


ROUTES = {}

print("\n== SVD r256 基线 ==")
mod, info = svd_route(256)
ROUTES["svd_r256"] = {"kind": "svd_prune", "module": mod, **info,
                      "fit": evaluate_fit(mod), "history": [], "train_wall_s": 0.0}
print(f"  retained={info['retained_energy']:.3f} fit={ROUTES['svd_r256']['fit']}")

print("\n== INN 可逆耦合层 ==")
mod = INNProxyFull(d)
hist, wall = train_surrogate(mod)
# 可逆性数值校验：前向再逆向应还原输入
with torch.no_grad():
    probe = torch.randn(8, d)
    rec = mod.c1.inverse(mod.c2.inverse(mod.c2(mod.c1(probe))))
    inv_err = (rec - probe).norm().item() / probe.norm().item()
ROUTES["inn_coupling"] = {"kind": "inn_coupling", "module": mod,
                           "params": sum(p.numel() for p in mod.parameters()),
                           "fit": evaluate_fit(mod), "history": hist,
                           "train_wall_s": round(wall, 2),
                           "inverse_recon_rel_err": inv_err}
print(f"  inverse recon rel err={inv_err:.2e}")

print("\n== HashMLP（DNN 对照） ==")
mod = HashMLP(d)
hist, wall = train_surrogate(mod)
ROUTES["hash_mlp"] = {"kind": "hash_mlp", "module": mod,
                      "params": sum(p.numel() for p in mod.parameters()),
                      "fit": evaluate_fit(mod), "history": hist,
                      "train_wall_s": round(wall, 2)}

print("\n== INN 未训练随机对照 ==")
mod = INNProxyFull(d)
ROUTES["inn_untrained"] = {"kind": "inn_control", "module": mod,
                           "params": sum(p.numel() for p in mod.parameters()),
                           "fit": evaluate_fit(mod), "history": [],
                           "train_wall_s": 0.0}

# ---------------- 头级旁路 + 端到端评测 ----------------
orig_embed = model.model.embed_tokens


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


print("\n== baseline ==")
baseline = arm_eval()

report = {
    "vocab": V, "hidden": d,
    "embed_params_original": E.numel(),
    "embed_fp32_mb": round(E.numel() * 4 / 1e6, 2),
    "epochs": EPOCHS, "batch_size": BS, "lr": LR,
    "n_syn_per_epoch": N_SYN, "val_random": N_VAL_RAND,
    "real_tokens": len(real_ids), "n_gen": N_GEN, "warmup": WARMUP,
    "hash_buckets": K, "hash_code_dim": HB, "coupling_hidden": HIDDEN,
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                 for t in baseline},
    "routes": {},
}

for name, info in ROUTES.items():
    mod = info.pop("module")
    print(f"== {name} ==")
    # 头级旁路诊断（不经主干）
    bypass_rand = head_bypass(mod, val_rand)
    bypass_real = head_bypass(mod, real_ids)
    # 端到端
    model.model.embed_tokens = mod
    after = arm_eval()
    model.model.embed_tokens = orig_embed

    params = info["params"]
    report["routes"][name] = {
        **{k: v for k, v in info.items() if k != "history"},
        "params": params,
        "size_rel_vs_original": params / E.numel(),
        "fp32_mb": round(params * 4 / 1e6, 2),
        "head_bypass": {"rand_heldout": bypass_rand, "real_tokens": bypass_real},
        "after": pack(baseline, after),
        "history": info.get("history", []),
    }

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
