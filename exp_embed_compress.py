# -*- coding: utf-8 -*-
"""
实验十九（E19）：共享词嵌入的行为模仿式压缩。

背景：Qwen3-0.6B 的输入嵌入与 lm_head 共享同一张表（151,936 × 1024，
约 155.6M 参数，占全模型 26%）。与 FFN 替换思路一致：不动原理上的查表
对应关系，而是建一个小瓶颈模块，在行为上模仿教师嵌入向量。

两条路线（对照 E11 低秩裁剪 / E12 小层拟合）：
  SVD 裁剪：对原表做 SVD 截断秩 r，E ≈ A[V,r]·B[r,d]，不重训；
  新鲜小层：code 表 V×h + 投影 h→d，随机初始化，用真实 token 的教师
            向量做 MSE 蒸馏（行为模仿）；另留一份未训练随机小层作对照。

口径与限制：
- 仅用两条短提示词抓到的真实 token（训练/验证切分），未见 token 不参与
  训练；新鲜小层在未见行上为随机向量，跨文本/跨领域泛化未验。
- 输出侧 lm_head 仍用教师原表，本项只压缩输入嵌入这一侧；共享表两端同时
  压缩、整网重训/QAT 列入未验证。
- 单次测量；未做二值/三值打包；嵌入表占体积但查表不耗 GEMM 算力。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_embed_compress.json"

torch.set_num_threads(8)
torch.manual_seed(0)

EPOCHS = 30
BS = 256
LR = 1e-3
N_GEN = 24
WARMUP = 1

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

# ---------------- 1. 真实 token 与教师向量 ----------------
id_seqs = {t: tok(text, return_tensors="pt").input_ids[0] for t, text in PROMPTS.items()}
uniq = torch.unique(torch.cat(list(id_seqs.values())))
perm = torch.randperm(len(uniq))
n_tr = int(0.8 * len(uniq))
tr_ids = uniq[perm[:n_tr]]
va_ids = uniq[perm[n_tr:]]
print(f"unique real tokens={len(uniq)} (train {len(tr_ids)}, val {len(va_ids)})")

E_tr, E_va = E[tr_ids], E[va_ids]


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


# ---------------- 2. 路线定义 ----------------
class SVDEmbed(nn.Module):
    def __init__(self, A, B):
        super().__init__()
        self.A = nn.Parameter(A, requires_grad=False)
        self.B = nn.Parameter(B, requires_grad=False)

    def forward(self, ids):
        return self.A[ids] @ self.B


class BottleneckEmbed(nn.Module):
    def __init__(self, V, d, h):
        super().__init__()
        self.code = nn.Embedding(V, h)
        self.proj = nn.Linear(h, d, bias=False)

    def forward(self, ids):
        return self.proj(self.code(ids))


def svd_route(r):
    U, S, Vh = torch.linalg.svd(E, full_matrices=False)
    B = (S[:r].unsqueeze(1) * Vh[:r, :])          # [r, d]
    A = U[:, :r]                                   # [V, r]
    retained = float((S[:r] ** 2).sum() / (S ** 2).sum())
    mod = SVDEmbed(A, B)
    with torch.no_grad():
        met = fit_metrics(E_va, mod(va_ids))
    params = A.numel() + B.numel()
    return mod, {"rank": r, "retained_energy": retained, "val": met,
                 "params": params}


def fresh_route(h, train=True):
    mod = BottleneckEmbed(V, d, h)
    params = sum(p.numel() for p in mod.parameters())
    history = []
    wall = 0.0
    if train:
        opt = torch.optim.AdamW(mod.parameters(), lr=LR, weight_decay=1e-4)
        t0 = time.perf_counter()
        for ep in range(EPOCHS):
            order = torch.randperm(len(tr_ids))
            ep_loss = 0.0
            for b in range(0, len(tr_ids), BS):
                bi = order[b:b + BS]
                ids = tr_ids[bi]
                opt.zero_grad()
                loss = F.mse_loss(mod(ids), E[ids])
                loss.backward()
                opt.step()
                ep_loss += loss.item()
            with torch.no_grad():
                met = fit_metrics(E_va, mod(va_ids))
            history.append({"epoch": ep + 1, "train_mse": ep_loss / max(1, math.ceil(len(tr_ids) / BS)),
                            "val_cos": met["cosine"]})
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"  h={h} epoch {ep+1:02d} train_mse={ep_loss:.4f} val_cos={met['cosine']}")
        wall = time.perf_counter() - t0
    with torch.no_grad():
        met = fit_metrics(E_va, mod(va_ids))
    return mod, {"h": h, "trained": train, "val": met, "params": params,
                 "history": history, "train_wall_s": round(wall, 2)}


ROUTES = {}

print("\n== SVD 裁剪路线 ==")
for r in [64, 128, 256]:
    mod, info = svd_route(r)
    ROUTES[f"svd_r{r}"] = {"kind": "svd_prune", "module": mod, **info}
    print(f"  svd r={r}: retained={info['retained_energy']:.3f} val_cos={info['val']['cosine']}")

print("\n== 新鲜小层路线（蒸馏） ==")
for h in [128, 256]:
    mod, info = fresh_route(h, train=True)
    ROUTES[f"fresh_h{h}"] = {"kind": "fresh_bottleneck", "module": mod, **info}

print("\n== 未训练随机小层对照 ==")
mod, info = fresh_route(128, train=False)
ROUTES["fresh_h128_untrained"] = {"kind": "fresh_bottleneck_control", "module": mod, **info}

# ---------------- 3. 端到端评测 ----------------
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


print("\n== baseline ==")
baseline = arm_eval()

report = {
    "vocab": V, "hidden": d,
    "embed_params_original": E.numel(),
    "embed_fp32_mb": round(E.numel() * 4 / 1e6, 2),
    "embed_bf16_mb": round(E.numel() * 2 / 1e6, 2),
    "epochs": EPOCHS, "batch_size": BS, "lr": LR,
    "n_gen": N_GEN, "warmup": WARMUP,
    "train_tokens": len(tr_ids), "val_tokens": len(va_ids),
    "baseline": {t: {k: v for k, v in baseline[t].items() if k != "logits"}
                 for t in baseline},
    "routes": {},
}

for name, info in ROUTES.items():
    mod = info.pop("module")
    model.model.embed_tokens = mod
    print(f"== {name} ==")
    after = arm_eval()
    model.model.embed_tokens = orig_embed

    fp32_mb = info["params"] * 4 / 1e6
    bf16_mb = info["params"] * 2 / 1e6
    report["routes"][name] = {
        **{k: v for k, v in info.items() if k != "history"},
        "params": info["params"],
        "size_rel_vs_original": info["params"] / E.numel(),
        "fp32_mb": round(fp32_mb, 2),
        "bf16_mb": round(bf16_mb, 2),
        "after": pack(baseline, after),
        "history": info.get("history", []),
    }

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
