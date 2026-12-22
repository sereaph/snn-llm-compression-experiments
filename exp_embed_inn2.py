# -*- coding: utf-8 -*-
"""
实验二十二（E22）：纯可逆线性双向层代理嵌入（去掉哈希桶与投影）。

按 E21 复盘结论：哈希桶码与 128→1024 投影是不可逆瓶颈，信息进可逆段前已丢失。
本项去掉这两个入口保留，整个代理只保留一个正交可逆线性层 W（SO(d) 由反对称
矩阵 A 矩阵指数生成，Wᵀ=W⁻¹），输入侧 e'=W·c，输出侧用 Wᵀ 双向共享。

入口两种对照：
  inn_latent —— 可学习码表 C（V×d），e'=W·C[i]；不压维度，作为可逆重构上界；
  inn_seed   —— 固定随机种子基准向量（不可学、不留码表），仅 W 可学；
  inn_seed_untrained —— 固定种子 + 未训练 W 随机对照；
  SVD r256   —— 低秩裁剪基线（不重训，对照 E19/E20/E21）。

口径与限制：
- 合成目标取自教师表随机词元；真实 token 仅抽查；
- 输出侧 lm_head 全程教师表；头级旁路不经主干；
- 单次测量、CPU；未整网重训/QAT；未见 token 泛化未验。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_embed_inn2.json"

torch.set_num_threads(8)
torch.manual_seed(0)

EPOCHS = 20
BS = 512
LR = 1e-3
N_SYN = 8192
N_VAL_RAND = 4096
N_GEN = 24
WARMUP = 1
LATENT_H = 128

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
print(f"realtokens={len(real_ids)}, held-out random={len(val_rand)}")


# ---------------- 正交可逆线性层 ----------------
class OrthLinear(nn.Module):
    """反对称 A → W=expm(A) 正交；forward x@W.T，inverse y@W（W⁻¹=Wᵀ）。"""

    def __init__(self, dim):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(dim, dim))

    def _W(self):
        # Cayley 变换：反对称 A -> 正交 W=(I+A)⁻¹(I−A)，W⁻¹=Wᵀ，免矩阵指数。
        skew = self.A - self.A.T
        I = torch.eye(self.A.shape[0], device=skew.device, dtype=skew.dtype)
        return torch.linalg.solve(I + skew, I - skew)

    def forward(self, x):
        return x @ self._W().T

    def inverse(self, y):
        return y @ self._W()


class InnLatent(nn.Module):
    """可学习低维码表 C(V×h) + 线性桥接到 d（桥接为残留非可逆入口，单列标注）。"""

    def __init__(self, dim, h=LATENT_H):
        super().__init__()
        self.codes = nn.Embedding(V, h)
        self.bridge = nn.Linear(h, dim)

    def forward(self, ids):
        return self.bridge(self.codes(ids))


class InnSeed(nn.Module):
    """固定种子基准向量（不可学）+ 正交可逆层。"""

    def __init__(self, dim):
        super().__init__()
        g = torch.Generator().manual_seed(20261125)
        seed = torch.randn(V, dim, generator=g)
        self.register_buffer("seed", seed)
        self.orth = OrthLinear(dim)

    def forward(self, ids):
        return self.orth(self.seed[ids])


# ---------------- 拟合指标 ----------------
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


def evaluate_fit(mod):
    with torch.no_grad():
        return {"rand_heldout": fit_metrics(E[val_rand], mod(val_rand)),
                "real_tokens": fit_metrics(E[real_ids], mod(real_ids))}


def head_bypass(mod, ids, chunk=128):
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

print("\n== 可学习低维码表 + 线性桥接 ==")
mod = InnLatent(d)
hist, wall = train_surrogate(mod)
inv_err = None
if hasattr(mod, "orth"):
    with torch.no_grad():
        probe = torch.randn(8, d)
        rec = mod.orth.inverse(mod.orth(probe))
        inv_err = (rec - probe).norm().item() / probe.norm().item()
ROUTES["inn_latent"] = {"kind": "inn_latent", "module": mod,
                        "params": sum(p.numel() for p in mod.parameters()),
                        "fit": evaluate_fit(mod), "history": hist,
                        "train_wall_s": round(wall, 2),
                        "inverse_recon_rel_err": inv_err}
if inv_err is not None:
    print(f"  inverse recon rel err={inv_err:.2e}")

print("\n== 固定种子 + 正交可逆层 ==")
mod = InnSeed(d)
hist, wall = train_surrogate(mod)
ROUTES["inn_seed"] = {"kind": "inn_seed", "module": mod,
                      "params": sum(p.numel() for p in mod.parameters()),
                      "fit": evaluate_fit(mod), "history": hist,
                      "train_wall_s": round(wall, 2)}

print("\n== 固定种子未训练随机对照 ==")
mod = InnSeed(d)
ROUTES["inn_seed_untrained"] = {"kind": "inn_seed_control", "module": mod,
                                 "params": sum(p.numel() for p in mod.parameters()),
                                 "fit": evaluate_fit(mod), "history": [],
                                 "train_wall_s": 0.0}

# ---------------- 端到端评测 ----------------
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
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                 for t in baseline},
    "routes": {},
}

for name, info in ROUTES.items():
    mod = info.pop("module")
    print(f"== {name} ==")
    bypass_rand = head_bypass(mod, val_rand)
    bypass_real = head_bypass(mod, real_ids)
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
