# -*- coding: utf-8 -*-
"""
实验二十（E20）：小网络代理蒸馏共享嵌入。

实验十九的新鲜路线仍是 nn.Embedding(V,h) 加投影，结构上还是逐 token 查表；
54 个训练行只能记忆，未见行落到随机向量。本项换真正的共享编码小网络：
token 经双哈希桶取码，再由小网络映射到教师嵌入向量，在全词表合成目标上
蒸馏（教师表所有行都可作目标，不只 68 个真实 token）。

路线：
  SVD r256 —— 低秩裁剪基线（不重训，对照 E19）；
  HashMLP  —— 哈希桶码 + 两层 MLP/DNN，MSE 蒸馏；
  HashSNN  —— 哈希桶码 + IF 神经元率编码小网络，MSE 蒸馏；
  HashMLP 随机 —— 未训练对照，区分蒸馏收益与结构本身。

口径与限制：
- 合成目标来自教师原表随机词元；真实 68 token 仅作分布内抽查，未见文本泛化未验。
- 输出侧 lm_head 仍用教师表，本项只压缩输入嵌入一侧；两端同压、整网重训/QAT 未验。
- 单次测量；未做二值/三值打包；CPU 线程抖动未做重复统计。
"""
import json, math, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from spikingjelly.activation_based import neuron

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
OUT = BASE / "exp_embed_surrogate.json"

torch.set_num_threads(8)
torch.manual_seed(0)

EPOCHS = 30
BS = 512
LR = 1e-3
N_SYN = 8192          # 每轮合成词元数
N_VAL_RAND = 4096     # 留出随机词元
N_GEN = 24
WARMUP = 1
K = 2048              # 每哈希桶数
HB = 64               # 桶码维
NH = 2                # 哈希个数
T_SNN = 8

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

# ---------------- 真实 token 与留出随机词元 ----------------
id_seqs = {t: tok(text, return_tensors="pt").input_ids[0] for t, text in PROMPTS.items()}
real_ids = torch.unique(torch.cat(list(id_seqs.values())))
val_rand = torch.randperm(V)[:N_VAL_RAND]
print(f"real tokens={len(real_ids)}, held-out random={len(val_rand)}")


def buckets(ids):
    b0 = (ids.to(torch.long) * 1103515245 + 12345) % K
    b1 = (ids.to(torch.long) * 2654435761 + 67890) % K
    return b0, b1


class HashMLP(nn.Module):
    def __init__(self, d, h=256):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(K, HB) for _ in range(NH)])
        self.fc1 = nn.Linear(HB * NH, h)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(h, d)

    def forward(self, ids):
        b0, b1 = buckets(ids)
        x = torch.cat([self.emb[0](b0), self.emb[1](b1)], dim=-1)
        return self.fc2(self.act(self.fc1(x)))


class HashSNN(nn.Module):
    def __init__(self, d, h=256, T=T_SNN):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(K, HB) for _ in range(NH)])
        self.fc1 = nn.Linear(HB * NH, h)
        self.ifn = neuron.IFNode(v_threshold=1.0, v_reset=0.0)
        self.fc2 = nn.Linear(h, d)
        self.T = T

    def forward(self, ids):
        b0, b1 = buckets(ids)
        x = torch.cat([self.emb[0](b0), self.emb[1](b1)], dim=-1)
        cur = self.fc1(x)
        self.ifn.reset()
        spikes = []
        for _ in range(self.T):
            spikes.append(self.ifn(cur))
        out = self.fc2(torch.stack(spikes, dim=0).mean(dim=0))
        return out


def svd_route(r):
    U, S, Vh = torch.linalg.svd(E, full_matrices=False)
    B = S[:r].unsqueeze(1) * Vh[:r, :]
    A = U[:, :r]
    retained = float((S[:r] ** 2).sum() / (S ** 2).sum())

    class SVDEmbed(nn.Module):
        def __init__(self, A, B):
            super().__init__()
            self.A = nn.Parameter(A, requires_grad=False)
            self.B = nn.Parameter(B, requires_grad=False)

        def forward(self, ids):
            return self.A[ids] @ self.B

    mod = SVDEmbed(A, B)
    return mod, {"rank": r, "retained_energy": retained,
                 "params": A.numel() + B.numel()}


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
        met_rand = fit_metrics(E[val_rand], mod(val_rand))
        met_real = fit_metrics(E[real_ids], mod(real_ids))
    return {"rand_heldout": met_rand, "real_tokens": met_real}


def train_surrogate(mod):
    opt = torch.optim.AdamW(mod.parameters(), lr=LR, weight_decay=1e-4)
    history = []
    t0 = time.perf_counter()
    for ep in range(EPOCHS):
        ids = torch.randint(0, V, (N_SYN,))
        perm = torch.randperm(N_SYN)
        ep_loss = 0.0
        for b in range(0, N_SYN, BS):
            bi = perm[b:b + BS]
            bid = ids[bi]
            opt.zero_grad()
            loss = F.mse_loss(mod(bid), E[bid])
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        met = evaluate_fit(mod)
        history.append({"epoch": ep + 1, "train_mse": ep_loss / max(1, math.ceil(N_SYN / BS)),
                        "val_cos_rand": met["rand_heldout"]["cosine"],
                        "val_cos_real": met["real_tokens"]["cosine"]})
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  epoch {ep+1:02d} train_mse={ep_loss:.4f} "
                  f"cos_rand={met['rand_heldout']['cosine']} cos_real={met['real_tokens']['cosine']}")
    wall = time.perf_counter() - t0
    return history, wall


ROUTES = {}

print("\n== SVD 裁剪基线 ==")
mod, info = svd_route(256)
ROUTES["svd_r256"] = {"kind": "svd_prune", "module": mod, **info,
                      "fit": evaluate_fit(mod), "history": [], "train_wall_s": 0.0}
print(f"  retained={info['retained_energy']:.3f} fit={ROUTES['svd_r256']['fit']}")

print("\n== HashMLP（DNN 蒸馏） ==")
mod = HashMLP(d)
hist, wall = train_surrogate(mod)
ROUTES["hash_mlp"] = {"kind": "hash_mlp", "module": mod,
                       "params": sum(p.numel() for p in mod.parameters()),
                       "fit": evaluate_fit(mod), "history": hist, "train_wall_s": round(wall, 2)}

print("\n== HashSNN（IF 率编码蒸馏） ==")
mod = HashSNN(d)
hist, wall = train_surrogate(mod)
ROUTES["hash_snn"] = {"kind": "hash_snn", "module": mod,
                      "params": sum(p.numel() for p in mod.parameters()),
                      "fit": evaluate_fit(mod), "history": hist, "train_wall_s": round(wall, 2)}

print("\n== HashMLP 未训练随机对照 ==")
mod = HashMLP(d)
ROUTES["hash_mlp_untrained"] = {"kind": "hash_mlp_control", "module": mod,
                                "params": sum(p.numel() for p in mod.parameters()),
                                "fit": evaluate_fit(mod), "history": [], "train_wall_s": 0.0}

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
    "n_syn_per_epoch": N_SYN, "val_random": N_VAL_RAND,
    "real_tokens": len(real_ids), "n_gen": N_GEN, "warmup": WARMUP,
    "hash_buckets": K, "hash_code_dim": HB, "snn_steps": T_SNN,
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

    params = info["params"]
    report["routes"][name] = {
        **{k: v for k, v in info.items() if k != "history"},
        "params": params,
        "size_rel_vs_original": params / E.numel(),
        "fp32_mb": round(params * 4 / 1e6, 2),
        "bf16_mb": round(params * 2 / 1e6, 2),
        "after": pack(baseline, after),
        "history": info.get("history", []),
    }

json.dump(report, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nsaved", OUT)
