# -*- coding: utf-8 -*-
"""残废模型（E35 combo）复活训练：完整实现。

本机环境：RTX 4050 Laptop 6 GB，torch 2.14.1+cu130，无 peft/bitsandbytes。
因此 lora 路线用「手工低秩适配器」实现（不依赖 peft），joint 路线训练全部学生 + 相邻 RMSNorm。

安全设计（算力有限，异常急停）：
- 硬上限 --max-steps / --max-minutes / --vram-limit-gb；
- 每步检测 STOP 文件、SIGINT/SIGTERM、非有限 loss、loss 暴涨、梯度爆炸、显存超限；
- 捕获 OutOfMemoryError 后先落盘「最后检查点」再退出；
- 所有日志逐行 flush，外部可 tail 监控；发现异常可 touch STOP 文件立即停车。

用法（在 crippled_model 目录下）：
    # 0) 可选：抓取教师 logits 作为对照（只跑一次，约 1 分钟）
    python scripts/recovery_train.py --capture-teacher

    # 1) 小规模烟测（推荐先跑这个）
    python scripts/recovery_train.py --mode lora --max-steps 20 --data-samples 512

    # 2) joint 路线（更重，需先确认烟测稳定）
    python scripts/recovery_train.py --mode joint --max-steps 50 --data-samples 2048 --lr 5e-5

    # 急停：在包目录创建 STOP_TRAINING 文件即可
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import signal
import sys
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PACKAGE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))

from crippled import load_config, install_crippled, restore_original  # noqa: E402
from crippled.modules import LowRank  # noqa: E402

FIXED_PROMPTS = [
    ("EN", "Transformers process text through stacked self-attention and feed-forward "
           "layers. Converting such a model to spiking neurons requires replacing "
           "continuous activations with binary events while preserving the output"),
    ("ZH", "语言模型由自注意力与前馈网络堆叠而成。把这类模型转换为脉冲神经元，"
           "需要把连续激活替换为二值脉冲事件，同时尽量保持输出分布"),
]

_STOP_REQUESTED = False


def _sig_handler(signum, frame):
    global _STOP_REQUESTED
    _STOP_REQUESTED = True


signal.signal(signal.SIGINT, _sig_handler)
signal.signal(signal.SIGTERM, _sig_handler)


class EmergencyStop(RuntimeError):
    pass


def parse_args():
    p = argparse.ArgumentParser(description="残废模型复活训练（含急停保护）")
    p.add_argument("--package-dir", default=str(PACKAGE))
    p.add_argument("--data-dir", default=str(PACKAGE / "data"))
    p.add_argument("--mode", choices=["lora", "joint"], default="lora")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=20, help="硬上限：优化器步数")
    p.add_argument("--max-minutes", type=float, default=10, help="硬上限：总时长（分钟）")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--data-samples", type=int, default=512, help="从语料里取多少条样本")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--optim", choices=["adamw", "adafactor", "sgd"], default="adamw")
    p.add_argument("--lora-rank", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--vram-limit-gb", type=float, default=5.7, help="显存保留量超限即急停")
    p.add_argument("--grad-norm-stop", type=float, default=50.0)
    p.add_argument("--clip-grad", type=float, default=1.0, help="梯度裁剪阈值")
    p.add_argument("--loss-spike-factor", type=float, default=4.0)
    p.add_argument("--stop-file", default=str(PACKAGE / "STOP_TRAINING"))
    p.add_argument("--capture-teacher", action="store_true", help="只抓取教师提示词 logits 后退出")
    p.add_argument("--eval-only", action="store_true", help="只评测当前装配模型，不训练")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def log(msg: str, f=None) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if f is not None:
        f.write(line + "\n")
        f.flush()


def read_lines(data_dir: pathlib.Path, limit: int, seed: int) -> list[str]:
    files = sorted(p for p in data_dir.iterdir() if p.suffix in (".txt", ".jsonl"))
    if not files:
        raise FileNotFoundError(f"数据集未备：{data_dir} 下没有 .txt/.jsonl")
    lines: list[str] = []
    for path in files:
        with path.open(encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if len(s) >= 24 and not s.startswith("{"):
                    lines.append(s)
                if len(lines) >= limit:
                    break
        if len(lines) >= limit:
            break
    if not lines:
        raise ValueError("语料中没有可用文本行")
    random.Random(seed).shuffle(lines)
    return lines[:limit]


def tokenize(tok, texts: list[str], max_len: int) -> list[list[int]]:
    out = []
    for s in texts:
        ids = tok(s, add_special_tokens=False, truncation=True, max_length=max_len)["input_ids"]
        if len(ids) >= 8:
            out.append(ids)
    return out


def load_model(cfg: dict, device: str):
    dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(cfg["model_path"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"], dtype=dtype, device_map=device,
        attn_implementation="eager", low_cpu_mem_usage=True)
    model.eval()
    return tok, model


@torch.no_grad()
def prompt_logits(model, tok, text: str, device: str, max_len: int = 128):
    ids = tok(text, add_special_tokens=False, truncation=True,
              max_length=max_len, return_tensors="pt").input_ids.to(device)
    out = model(ids, use_cache=False)
    last = out.logits[0, -1, :].float().cpu()
    logits = out.logits[:, :-1, :].float()
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                         ids[:, 1:].reshape(-1)).item()
    return last, ce, ids.shape[1]


def capture_teacher(cfg: dict, args, out_dir: pathlib.Path) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = load_model(cfg, device)
    result = {}
    for lang, text in FIXED_PROMPTS:
        last, ce, ntok = prompt_logits(model, tok, text, device, args.max_len)
        result[lang] = {"last_logits": last, "ce": ce, "tokens": ntok}
        log(f"teacher {lang}: tokens={ntok} ce={ce:.4f} ppl={math.exp(min(ce, 20)):.2f}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({k: v["last_logits"] for k, v in result.items()},
               out_dir / "teacher_prompt_logits.pt")
    meta = {k: {"ce": v["ce"], "tokens": v["tokens"]} for k, v in result.items()}
    (out_dir / "teacher_eval.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"已保存教师 logits → {out_dir / 'teacher_prompt_logits.pt'}")


@torch.no_grad()
def evaluate(model, tok, device: str, max_len: int, teacher: dict | None) -> dict:
    out = {}
    for lang, text in FIXED_PROMPTS:
        last, ce, ntok = prompt_logits(model, tok, text, device, max_len)
        rec = {"ce": round(ce, 4), "ppl": round(math.exp(min(ce, 20)), 2), "tokens": ntok}
        if teacher is not None and lang in teacher:
            t = teacher[lang].float()
            rec["logits_cosine"] = round(F.cosine_similarity(last, t, dim=0).item(), 4)
            k = 5
            top_new = set(torch.topk(last, k).indices.tolist())
            top_ref = set(torch.topk(t, k).indices.tolist())
            rec["top5_overlap"] = len(top_new & top_ref) / k
        out[lang] = rec
    return out


def attach_lora(students: dict, cfg: dict, model, rank: int, alpha: float) -> list[nn.Parameter]:
    """在注意力低秩学生上挂手工 LoRA（peft 未安装时的等价实现）。

    LowRank 学生：y = up(down(x))。加 y += B(A(x)) * alpha/rank，只训练 A/B。
    装配后投影的 forward 已绑定到 sub.forward，因此挂完要重新绑定一次。
    """
    params: list[nn.Parameter] = []
    scale = alpha / max(rank, 1)
    proj_names = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
    for (l, key), sub in students["attn"].items():
        in_f = sub.down.in_features
        out_f = sub.up.out_features
        dev = sub.down.weight.device
        a = nn.Parameter(torch.zeros(in_f, rank, dtype=torch.bfloat16, device=dev))
        b = nn.Parameter(torch.zeros(rank, out_f, dtype=torch.bfloat16, device=dev))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        nn.init.zeros_(b)
        sub.register_parameter("lora_A", a)
        sub.register_parameter("lora_B", b)

        base_forward = sub.forward

        def fwd(x, _base=base_forward, _a=a, _b=b, _s=scale):
            y = _base(x)
            delta = F.linear(F.linear(x.to(_a.dtype), _a.t()), _b.t()).to(y.dtype) * _s
            return y + delta

        sub.forward = fwd
        getattr(model.model.layers[l].self_attn, proj_names[key]).forward = sub.forward
        params += [a, b]
    return params


def build_param_groups(model, students, mode: str, cfg: dict,
                       lora_rank: int, lora_alpha: float):
    """返回 (可训练参数列表, 说明)。"""
    if mode == "lora":
        params = attach_lora(students, cfg, model, lora_rank, lora_alpha)
        return params, f"手工 LoRA r={lora_rank}（{len(params)//2} 个注意力学生投影）"
    params = []
    for sub in students["ffn"].values():
        params += list(sub.parameters())
    for sub in students["attn"].values():
        params += list(sub.parameters())
    for layer in model.model.layers:
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            params += list(norm.parameters())
    return params, "joint：全部 FFN/注意力学生 + 相邻 RMSNorm"


def make_optimizer(name: str, params, lr: float, weight_decay: float):
    trainable = [p for p in params if p.requires_grad]
    if name == "adamw":
        return torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(trainable, lr=lr, momentum=0.0, weight_decay=weight_decay)
    # torch 2.14 的 Adafactor 使用 lr + beta2_decay 新签名（无 relative_step 参数）
    return torch.optim.Adafactor(trainable, lr=lr, weight_decay=weight_decay)


def check_stop(args, t0: float, step: int, f) -> None:
    if _STOP_REQUESTED:
        raise EmergencyStop("收到中断信号")
    if pathlib.Path(args.stop_file).exists():
        raise EmergencyStop(f"急停文件存在：{args.stop_file}")
    elapsed = time.time() - t0
    if elapsed > args.max_minutes * 60:
        raise EmergencyStop(f"超过时长上限 {args.max_minutes} 分钟")
    if step > args.max_steps:
        raise EmergencyStop(f"超过步数上限 {args.max_steps}")
    if torch.cuda.is_available():
        reserved = torch.cuda.memory_reserved(0) / 1024 ** 3
        if reserved > args.vram_limit_gb:
            raise EmergencyStop(f"显存保留量 {reserved:.2f}GB 超过上限 {args.vram_limit_gb}GB")


def save_checkpoint(out_dir: pathlib.Path, model, params, step: int, metrics: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "step": step,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "metrics": metrics,
        "params": {f"p{i}": p.detach().cpu() for i, p in enumerate(params)},
    }
    torch.save(state, out_dir / "last.pt")


def main():
    args = parse_args()
    package = pathlib.Path(args.package_dir)
    cfg = load_config(package)
    out_dir = package / "checkpoints" / time.strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "report.jsonl"

    model = handles = params = teacher = None
    step = 0
    loss_history: list[float] = []
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    with report_path.open("a", encoding="utf-8") as f:
        try:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            log(f"device={device} mode={args.mode} max_steps={args.max_steps} "
                f"max_minutes={args.max_minutes}", f)

            teacher = None
            tl_path = out_dir.parent / "teacher_prompt_logits.pt"
            if tl_path.is_file():
                teacher = torch.load(tl_path, map_location="cpu", weights_only=True)
                log(f"已载入教师 logits：{tl_path}", f)

            if args.capture_teacher:
                capture_teacher(cfg, args, out_dir.parent)
                return

            log("加载教师模型 ...", f)
            tok, model = load_model(cfg, device)
            handles, students = install_crippled(model, cfg, package / "weights")
            log("残废结构已装配", f)

            params, desc = build_param_groups(model, students, args.mode, cfg,
                                              args.lora_rank, args.lora_alpha)
            for p in model.parameters():
                p.requires_grad_(False)
            for p in params:
                p.requires_grad_(True)
            log(f"可训练参数 {sum(p.numel() for p in params):,}（{desc}）", f)

            baseline = evaluate(model, tok, device, args.max_len, teacher)
            log(f"训练前评测：{json.dumps(baseline, ensure_ascii=False)}", f)
            (out_dir / "eval_before.json").write_text(
                json.dumps(baseline, ensure_ascii=False, indent=2), encoding="utf-8")

            if args.eval_only:
                return

            lines = read_lines(pathlib.Path(args.data_dir), args.data_samples, args.seed)
            ids_list = tokenize(tok, lines, args.max_len)
            del lines
            log(f"语料 {len(ids_list)} 条，平均 {sum(map(len, ids_list))/max(len(ids_list),1):.1f} tokens", f)

            opt = make_optimizer(args.optim, params, args.lr, args.weight_decay)
            t0 = time.time()
            idx, step = 0, 0
            loss_history: list[float] = []
            micro_size = max(1, args.batch_size)
            total_micro = args.max_steps * args.grad_accum

            for micro in range(total_micro):
                check_stop(args, t0, step, f)
                if idx >= len(ids_list):
                    idx = 0
                batch = ids_list[idx:idx + micro_size]
                idx += micro_size
                input_ids = torch.tensor(batch, dtype=torch.long, device=device)
                out = model(input_ids, use_cache=False, labels=input_ids)
                loss = out.loss
                lv = loss.item()
                if not math.isfinite(lv):
                    raise EmergencyStop(f"loss 非有限：{lv}")
                if len(loss_history) >= 5 and lv > args.loss_spike_factor * min(loss_history[-5:]):
                    raise EmergencyStop(f"loss 暴涨：{lv:.3f} vs 近期最低 {min(loss_history[-5:]):.3f}")
                (loss / args.grad_accum).backward()
                del out, loss
                loss_history.append(lv)

                if (micro + 1) % args.grad_accum != 0:
                    continue

                grad_norm = torch.nn.utils.clip_grad_norm_(params, args.clip_grad)

                if not torch.isfinite(grad_norm):
                    raise EmergencyStop("梯度非有限")
                if float(grad_norm) > args.grad_norm_stop:
                    raise EmergencyStop(f"梯度爆炸 norm={float(grad_norm):.1f}")

                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                rec = {
                    "step": step,
                    "loss": round(sum(loss_history[-args.grad_accum:]) / args.grad_accum, 4),
                    "grad_norm": round(float(grad_norm), 4),
                    "elapsed_s": round(time.time() - t0, 1),
                    "vram_reserved_gb": round(torch.cuda.memory_reserved(0) / 1024 ** 3, 2)
                    if torch.cuda.is_available() else 0,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if step % 5 == 0 or step == 1:
                    log(f"step {step}/{args.max_steps} loss={rec['loss']:.4f} "
                        f"gnorm={rec['grad_norm']:.3f} vram={rec['vram_reserved_gb']:.2f}GB", f)
                if step % max(1, args.eval_every) == 0:
                    ev = evaluate(model, tok, device, args.max_len, teacher)
                    log(f"step {step} 评测：{json.dumps(ev, ensure_ascii=False)}", f)
                    (out_dir / f"eval_step{step}.json").write_text(
                        json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")

            after = evaluate(model, tok, device, args.max_len, teacher)
            log(f"训练后评测：{json.dumps(after, ensure_ascii=False)}", f)
            (out_dir / "eval_after.json").write_text(
                json.dumps(after, ensure_ascii=False, indent=2), encoding="utf-8")
            save_checkpoint(out_dir, model, params, step,
                            {"before": baseline, "after": after, "last_loss": loss_history[-1]})
            log(f"完成：{step} 步，检查点 {out_dir / 'last.pt'}", f)

        except EmergencyStop as e:
            log(f"急停：{e}", f)
            try:
                if params is not None:
                    save_checkpoint(out_dir, model, params, step,
                                    {"emergency": str(e),
                                     "last_loss": loss_history[-1] if loss_history else None})
                if model is not None:
                    after = evaluate(model, tok, device, args.max_len, teacher)
                    (out_dir / "eval_after.json").write_text(
                        json.dumps(after, ensure_ascii=False, indent=2), encoding="utf-8")
                    log(f"急停后评测：{json.dumps(after, ensure_ascii=False)}", f)
            except Exception as e2:
                log(f"急停保存失败：{e2}", f)
            finally:
                if model is not None and handles is not None:
                    restore_original(model, handles)
            sys.exit(130)

        except torch.cuda.OutOfMemoryError as e:
            log(f"显存溢出：{e}", f)
            try:
                torch.cuda.empty_cache()
                if params is not None:
                    save_checkpoint(out_dir, model, params, step, {"oom": str(e)})
            except Exception as e2:
                log(f"OOM 保存失败：{e2}", f)
            finally:
                if model is not None and handles is not None:
                    restore_original(model, handles)
            sys.exit(137)

        except Exception as e:
            log(f"异常：{type(e).__name__}: {e}", f)
            raise

        else:
            restore_original(model, handles)
            log("已恢复教师原始 forward 引用。", f)


if __name__ == "__main__":
    main()
