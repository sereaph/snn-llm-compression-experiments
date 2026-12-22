# -*- coding: utf-8 -*-
"""
示例：加载教师模型 → 装配残废结构 → 前向一条提示词 → 打印参数/MAC 清单 → 恢复原样。

运行（在 crippled_model 目录下）：
    python examples/example_load.py

前置：已运行 scripts/export_weights.py 生成 weights/ 与 config.json；
教师权重位于 config.json 的 model_path（本机 D:\\models\\Qwen3-1.7B）。
"""
import pathlib
import sys
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PACKAGE = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PACKAGE))

from crippled import load_config, install_crippled, restore_original, summarize  # noqa: E402

PROMPT = ("Transformers process text through stacked self-attention and feed-forward "
          "layers. Converting such a model to spiking neurons requires replacing "
          "continuous activations with binary events while preserving the output")


def main():
    cfg = load_config(PACKAGE)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    print(f"loading teacher from {cfg['model_path']} ...")
    tok = AutoTokenizer.from_pretrained(cfg["model_path"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_path"], dtype=dtype, device_map=device,
        attn_implementation="eager", low_cpu_mem_usage=True)
    model.eval()

    handles, students = install_crippled(model, cfg, PACKAGE / "weights")

    ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        out = model(ids, use_cache=False)
    logits = out.logits[:, :-1, :].float()
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)).item()
    print(f"prompt tokens={ids.shape[1]}  CE={ce:.4f}  ppl={math.exp(ce):.2f}")

    inv = summarize(model, cfg, students)
    print("\n== 残废模型资源清单 ==")
    print(f"教师总参数 {inv['total_params']:,}")
    print(f"可训练学生参数: FFN {inv['trainable_student_params']['ffn']:,}, "
          f"注意力 {inv['trainable_student_params']['attn']:,}")
    for arm, v in inv["arms"].items():
        print(f"  {arm:10s} 保留 {v['retained_params']/1e6:7.1f}M "
              f"({100*v['param_reduction']:.1f}% 缩减)  "
              f"权重 {v['weight_gb_bf16']:.2f} GB  "
              f"MAC/token {v['mac_per_token']/1e6:.1f}M "
              f"({100*v['mac_reduction']:.1f}% 缩减)")

    restore_original(model, handles)
    print("\n已恢复教师原始 forward 引用。")


if __name__ == "__main__":
    main()
