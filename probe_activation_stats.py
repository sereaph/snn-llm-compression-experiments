"""E1 激活统计探针：在 0.6B 上逐层 hook SiLU/down_proj/o_proj 输出，统计负值占比、
分位数与动态范围，结果落 activation_stats.json，供 make_figures.py 画 fig1。"""
import time, json, torch, numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
torch.set_num_threads(8)

tok = AutoTokenizer.from_pretrained(MP)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.float32)
model.eval()
print(f"[load] {time.time()-t0:.1f}s  params={sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)

TEXT = ("The purpose of this document is to explore whether a pretrained transformer "
        "language model can be converted into a spiking neural network by mapping "
        "fixed activations onto spike rates. Spiking neurons communicate with binary "
        "events, so information must be encoded in the timing or the density of spikes.")
ids = tok(TEXT, return_tensors="pt").input_ids
print("[seq_len]", ids.shape, flush=True)

stats = {}

def hook(name):
    def fn(mod, inp, out):
        x = inp[0].detach().float()
        a = x.abs()
        rms = x.pow(2).mean().sqrt().item()
        s = dict(mean=x.mean().item(), std=x.std().item(), absmax=a.max().item(),
                 rms=rms, absmax_over_rms=(a.max().item() / max(rms, 1e-9)),
                 frac_neg=(x < 0).float().mean().item(),
                 p999=a.flatten().kthvalue(max(1, int(0.999 * a.numel())))[0].item(),
                 p999_over_rms=(a.flatten().kthvalue(max(1, int(0.999 * a.numel())))[0].item() / max(rms, 1e-9)),
                 numel=x.numel())
        stats[name] = s
    return fn

hs = []
for i, L in enumerate(model.model.layers):
    hs.append(L.mlp.down_proj.register_forward_hook(hook(f"L{i:02d}.down_proj_in")))
    hs.append(L.mlp.up_proj.register_forward_hook(hook(f"L{i:02d}.up_proj_in")))
    hs.append(L.self_attn.o_proj.register_forward_hook(hook(f"L{i:02d}.o_proj_in")))
    hs.append(L.mlp.act_fn.register_forward_hook(hook(f"L{i:02d}.silu_out")))

with torch.no_grad():
    t1 = time.time(); model(ids); prefill = time.time() - t1
print(f"[prefill] {ids.shape[1]} tokens on CPU: {prefill:.2f}s -> {ids.shape[1]/prefill:.1f} tok/s", flush=True)

# generated-token latency
with torch.no_grad():
    model(ids, use_cache=True)
    nxt = ids[:, -1:]
    t2 = time.time()
    for _ in range(4):
        out = model(nxt, use_cache=True)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        model._past = None
    dec = (time.time() - t2) / 4
print(f"[decode] ~{dec:.2f}s / token (CPU, batch1)", flush=True)

for h in hs: h.remove()

json.dump(stats, open(r"C:\Users\user\Desktop\_snn_stats.json", "w"), indent=1)

def show(key, label):
    print(f"\n=== {label} ===")
    print(f"{'layer':<8}{'rms':>10}{'absmax':>11}{'max/rms':>10}{'p99.9/rms':>11}{'neg%':>8}")
    for i in [0, 1, 5, 13, 20, 27]:
        k = f"L{i:02d}.{key}"
        if k in stats:
            s = stats[k]
            print(f"{i:<8}{s['rms']:>10.3f}{s['absmax']:>11.1f}{s['absmax_over_rms']:>10.1f}"
                  f"{s['p999_over_rms']:>11.1f}{s['frac_neg']*100:>8.1f}")

show("silu_out", "SiLU output (FFN activation, feeds down_proj)")
allv = [stats[f"L{i:02d}.silu_out"]["frac_neg"] for i in range(28)]
print(f"[SiLU neg fraction] mean={np.mean(allv)*100:.1f}%  min={min(allv)*100:.1f}%  max={max(allv)*100:.1f}%")
allr = [stats[f"L{i:02d}.silu_out"]["absmax_over_rms"] for i in range(28)]
print(f"[SiLU outlier factor max/rms] mean={np.mean(allr):.1f} max={max(allr):.1f}")
allr2 = [stats[f"L{i:02d}.down_proj_in"]["absmax_over_rms"] for i in range(28)]
print(f"[down_proj input max/rms] mean={np.mean(allr2):.1f} max={max(allr2):.1f}")
allr3 = [stats[f"L{i:02d}.o_proj_in"]["absmax_over_rms"] for i in range(28)]
print(f"[o_proj input max/rms] mean={np.mean(allr3):.1f} max={max(allr3):.1f}")
allr4 = [stats[f"L{i:02d}.up_proj_in"]["absmax_over_rms"] for i in range(28)]
print(f"[up_proj input max/rms] mean={np.mean(allr4):.1f} max={max(allr4):.1f}")
