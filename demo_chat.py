# -*- coding: utf-8 -*-
"""
可演示 demo：基线模型与各替换臂的切换对照（讲解用）。

注册的臂：
  baseline      原始 fp32 Qwen3-0.6B，不替换
  single_mlp512 实验十三：第 13 层 FFN 换成 MLP-512（真实增广 R 配方）
  single_lr64   实验十三：第 13 层换成低秩 r=64 SVD 小层
  last4/8/14    实验十四：末尾 4/8/14 层连续替换
  first8        实验十四：前 8 层位置对照
  alt8          实验十五：8 层隔层打散
  alt14_even    实验十五：14 层隔层（偶数层 0,2,…,26）
  alt14_odd     实验十五：14 层隔层（奇数层 1,3,…,27）

用法：
  python demo_chat.py                 进入交互模式
  python demo_chat.py list            列出全部臂与说明
  python demo_chat.py demo            用内置英文/中文提示词跑全臂对照表
  python demo_chat.py chat "提示词"    单轮对话（默认臂 baseline）
  python demo_chat.py use <臂> chat "提示词"
  交互命令：list / use <臂> / chat <文本> / compare <文本> / demo / exit

说明：小层权重来自 sub_weights/ 缓存（E13/E14/E15 产物）；缓存缺失时需先
运行对应实验脚本生成，本 demo 不重训。
"""
import json, math, sys, time, pathlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MP = r"C:\Users\user\models\qwen3-0.6b"
BASE = pathlib.Path(r"C:\Users\user\Doubao\chats\2026-11-14\new-chat\snn-feasibility")
WDIR = BASE / "sub_weights"
WDIR.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(8)

N_GEN = 24
WARMUP = 1

# ---------------- 臂定义 ----------------
ARM_LAYERS = {
    "baseline": [],
    "single_mlp512": [13],
    "single_lr64": [13],
    "last4": [24, 25, 26, 27],
    "last8": list(range(20, 28)),
    "last14": list(range(14, 28)),
    "first8": list(range(0, 8)),
    "alt8": [12, 14, 16, 18, 20, 22, 24, 26],
    "alt14_even": list(range(0, 28, 2)),
    "alt14_odd": list(range(1, 28, 2)),
}
ARM_DESC = {
    "baseline": "原始 fp32 模型，不替换任何层（对照基线）",
    "single_mlp512": "E13：第 13 层 FFN → MLP-512，真实增广 R 配方",
    "single_lr64": "E13：第 13 层 → 低秩 r=64 SVD 小层",
    "last4": "E14：末尾 4 层连续替换（24–27）",
    "last8": "E14：末尾 8 层连续替换（20–27）",
    "last14": "E14：末尾 14 层连续替换（14–27）",
    "first8": "E14：前 8 层连续替换（0–7，位置对照）",
    "alt8": "E15：8 层隔层打散（12,14,…,26）",
    "alt14_even": "E15：14 层隔层·偶数（0,2,…,26）",
    "alt14_odd": "E15：14 层隔层·奇数（1,3,…,27）",
}

DEMO_PROMPTS = {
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

layers = model.model.layers
NL = len(layers)
d = model.config.hidden_size
inter = model.config.intermediate_size
ce = nn.CrossEntropyLoss()
orig_fwd = {i: layers[i].mlp.forward for i in range(NL)}
print(f"layers={NL}, hidden={d}, intermediate={inter}")


# ---------------- 小层结构（与 E13/E14/E15 一致） ----------------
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


layer_subs = {}
single_subs = {}


def get_layer_sub(i):
    if i not in layer_subs:
        cache = WDIR / f"layer_{i:02d}_mlp512.pt"
        if not cache.exists():
            raise FileNotFoundError(
                f"缺少缓存 {cache.name}，请先运行 E14/E15 实验脚本生成逐层小层权重")
        sub = SmallFFN(d, 512)
        sub.load_state_dict(torch.load(cache, map_location="cpu"))
        sub.eval()
        layer_subs[i] = sub
    return layer_subs[i]


def get_single_sub(arch):
    if arch not in single_subs:
        if arch == "mlp512":
            cache = WDIR / "mlp512_R.pt"
            if not cache.exists():
                raise FileNotFoundError("缺少 mlp512_R.pt，请先运行 E13 脚本")
            sub = SmallFFN(d, 512)
        else:
            cache = WDIR / "lr64_R.pt"
            if not cache.exists():
                raise FileNotFoundError("缺少 lr64_R.pt，请先运行 E13 脚本")
            sub = LowRankFFN(d, inter, 64)
        sub.load_state_dict(torch.load(cache, map_location="cpu"))
        sub.eval()
        single_subs[arch] = sub
    return single_subs[arch]


def restore_all():
    for i in range(NL):
        layers[i].mlp.forward = orig_fwd[i]


def apply_arm(name):
    restore_all()
    if name == "baseline":
        return
    if name == "single_mlp512":
        layers[13].mlp.forward = get_single_sub("mlp512").forward
    elif name == "single_lr64":
        layers[13].mlp.forward = get_single_sub("lr64").forward
    else:
        for i in ARM_LAYERS[name]:
            layers[i].mlp.forward = get_layer_sub(i).forward


# ---------------- 前向与生成 ----------------
def ppl_prompt(ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    loss = ce(out.logits[:, :-1, :].reshape(-1, model.config.vocab_size),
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


def run_prompt(text, n_gen=N_GEN):
    ids = tok(text, return_tensors="pt").input_ids
    ppl, loss = ppl_prompt(ids)
    for _ in range(WARMUP):
        generate(ids, n_gen=4)
    lats, gens, logits = generate(ids, n_gen)
    return {
        "prompt_tokens": ids.shape[1],
        "ppl": ppl, "ce_loss": loss,
        "decode_ms_median": float(torch.tensor(lats).median() * 1000),
        "decode_ms_mean": float(torch.tensor(lats).mean() * 1000),
        "tok_per_s": float(1.0 / torch.tensor(lats).mean()),
        "generated": gens,
        "logits": logits,
    }


def compare_logits(base, cand):
    cos = F.cosine_similarity(base["logits"], cand["logits"], dim=1).mean().item()
    top5_b = [set(torch.topk(x, 5).indices.tolist()) for x in base["logits"]]
    ov = [len(set(torch.topk(x, 5).indices.tolist()) & t) / 5
          for x, t in zip(cand["logits"], top5_b)]
    return cos, float(sum(ov) / len(ov))


def mac_ratio(name):
    n = len(ARM_LAYERS[name])
    orig_mac = 3 * d * inter
    sub_mac = 3 * d * 512
    total = (NL - n) * orig_mac + n * sub_mac
    return total / (NL * orig_mac)


# ---------------- 展示 ----------------
def print_list():
    print("\n可用臂：")
    for name in ARM_LAYERS:
        n = len(ARM_LAYERS[name])
        print(f"  {name:14s} 替换层数={n:<2d}  FFN MAC 比={mac_ratio(name):.3f}  {ARM_DESC[name]}")


def print_result(arm, tag, r, base=None):
    print(f"\n[{arm} / {tag}]  prompt {r['prompt_tokens']} token | "
          f"ppl={r['ppl']:.2f} | 解码中位 {r['decode_ms_median']:.1f} ms | "
          f"{r['tok_per_s']:.2f} tok/s")
    if base is not None:
        cos, ov = compare_logits(base, r)
        sp = base["decode_ms_median"] / r["decode_ms_median"]
        print(f"  相对基线：加速 {sp:.3f}× | logits 余弦 {cos:.3f} | top5 重叠 {ov:.3f}")
    print(f"  续写：{r['generated']}")


def run_demo():
    print("\n== 全臂对照（内置提示词，单次测量） ==")
    base_res = {}
    for tag, text in DEMO_PROMPTS.items():
        apply_arm("baseline")
        base_res[tag] = run_prompt(text)

    rows = []
    for name in ARM_LAYERS:
        apply_arm(name)
        row = {"arm": name, "desc": ARM_DESC[name], "mac_ratio": mac_ratio(name), "tags": {}}
        for tag, text in DEMO_PROMPTS.items():
            if name == "baseline":
                r = base_res[tag]
                cos, ov = 1.0, 1.0
                sp = 1.0
            else:
                r = run_prompt(text)
                cos, ov = compare_logits(base_res[tag], r)
                sp = base_res[tag]["decode_ms_median"] / r["decode_ms_median"]
            row["tags"][tag] = {
                "ppl": r["ppl"], "decode_ms_median": r["decode_ms_median"],
                "tok_per_s": r["tok_per_s"], "speedup": sp,
                "cosine": cos, "top5_overlap": ov, "generated": r["generated"],
            }
        rows.append(row)
        e = row["tags"]["EN"]; z = row["tags"]["ZH"]
        print(f"  {name:14s} EN ppl={e['ppl']:9.2f} 加速={e['speedup']:.3f}× 余弦={e['cosine']:.3f} | "
              f"ZH ppl={z['ppl']:9.2f} 加速={z['speedup']:.3f}× 余弦={z['cosine']:.3f}")

    out = BASE / "demo_chat_results.json"
    json.dump({"arms": ARM_LAYERS, "rows": rows},
              open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n结果已保存：{out}")
    restore_all()
    return rows


# ---------------- 交互 / 命令行入口 ----------------
def main():
    args = sys.argv[1:]
    if args and args[0] == "list":
        print_list(); return
    if args and args[0] == "demo":
        run_demo(); return

    active = "baseline"
    if args and args[0] == "use":
        active = args[1]
        args = args[2:]
        if active not in ARM_LAYERS:
            print(f"未知臂：{active}"); print_list(); return

    if args and args[0] == "chat":
        text = " ".join(args[1:])
        apply_arm(active)
        r = run_prompt(text)
        print_result(active, "CHAT", r)
        restore_all(); return

    print_list()
    print("\n交互命令：")
    print("  use <臂>            切换当前臂")
    print("  chat <文本>         用当前臂续写")
    print("  compare <文本>      基线与当前臂同台对照")
    print("  demo                全臂对照表")
    print("  list                重新列出全部臂")
    print("  exit                退出")

    while True:
        try:
            line = input(f"\n[{active}]> ").strip()
        except (EOFError, KeyboardInterrupt):
            print(); break
        if not line:
            continue
        parts = line.split(maxsplit=1)
        cmd = parts[0]
        rest = parts[1] if len(parts) > 1 else ""

        if cmd in ("exit", "quit", "q"):
            break
        elif cmd == "list":
            print_list()
        elif cmd == "use":
            if rest not in ARM_LAYERS:
                print(f"未知臂：{rest}"); continue
            active = rest; apply_arm(active)
            print(f"已切换到：{active} — {ARM_DESC[active]}")
        elif cmd == "chat":
            apply_arm(active)
            r = run_prompt(rest)
            print_result(active, "CHAT", r)
            restore_all()
        elif cmd == "compare":
            apply_arm("baseline")
            base = run_prompt(rest)
            apply_arm(active)
            r = run_prompt(rest)
            print_result("baseline", "CHAT", base)
            print_result(active, "CHAT", r, base)
            restore_all()
        elif cmd == "demo":
            run_demo()
        else:
            print("未知命令，可用：use / chat / compare / demo / list / exit")

    restore_all()


if __name__ == "__main__":
    main()
