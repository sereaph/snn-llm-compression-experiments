# 残废模型包（E35 combo 静态压缩体）

本包对应复盘实验 **E34 / E35** 的最终静态压缩模型。该模型当前**端到端已崩、不可用**；
打包目的是为下一步“用大规模数据集 + 小算力把残废模型拉回来”的实验提供干净的装配起点、
权重与训练脚手架。本轮**不做复活训练**（数据集待备）。

## 1. 模型是怎么压出来的

基座：Qwen3-1.7B（28 层，hidden 2048，intermediate 6144，16 query 头 / 8 KV 头，
head_dim 128，词表 151936，bf16）。

| 类别 | 层号 | 处理 |
|---|---|---|
| 整层删除（恒等跳过） | L0、L2、L9、L14、L24、L27（6 层） | 注意力 + FFN 一并透传，无补偿参数 |
| FFN 低秩蒸馏 | L3/4/6/7/8/11/12/13/15/16/17/18/19/20/21/22/23/25（18 层） | FFN 换瓶颈 h=461 学生，注意力保留教师 |
| 注意力低秩蒸馏 | 保留的其余 22 层 | Q/K/V/O 四投影换瓶颈 h=256 低秩学生 |
| 保留教师原样 | L1、L5、L10、L26（含在 22 层内，注意力同样被低秩替换） | 未单独再判删留 |

口径沿用 E29/E34 归类，未重设阈值；校准 336 token 通用中英 10 段，30 轮、BS 512、
AdamW 1e-3、R 增广 0.3σ；主干全程冻结，仅训学生小层。

## 2. 资源账（不计精度，理论值）

| 臂 | 保留参数 | 参数缩减 | 权重(bf16) | MAC/token | 算力缩减 |
|---|---|---|---|---|---|
| baseline | 1720.6 M | — | ≈3.44 GB | 1409 M | — |
| e34combo（删 6 + 蒸 FFN 18） | 773.1 M | −55.1% | ≈1.55 GB | 462 M | −67.2% |
| **e35combo（再蒸注意力）** | **577.0 M** | **−66.5%** | **≈1.15 GB** | **266 M** | **−81.1%** |

- 可训练学生参数：FFN 合计 34.0M（18 层 ×1.89M），注意力合计 80.7M（88 个低秩模块），
  共 **114.7M**（约占全模型 6.7%）；其余主干冻结。
- 导出时训练墙钟：FFN 4.37s + 注意力 13.53s，合计 **17.9s**（RTX 4050，小样本单次）。
- 注意力单层重建余弦区间：q 0.879～0.918，k 0.812～0.922，v 0.691～0.820（最弱，L12 0.691），
  o 0.730～0.871。v 投影是注意力侧主要短板。

> 上表 MAC 按线性层权重量估算，不含 softmax / RoPE / KV-cache 开销；KV cache 未压缩。
> 实测解码时延单次抖动大，本包不下提速结论。

## 3. 目录结构

```
crippled_model/
├── README.md                 # 本文件
├── config.json               # 装配清单、模型元数据、重建余弦与训练墙钟（导出脚本生成）
├── weights/
│   ├── ffn_students.pt       # 18 个 FFN 学生 state_dict
│   └── attn_students.pt      # 22 层 × 4 投影低秩学生 state_dict
├── crippled/
│   ├── __init__.py
│   ├── modules.py            # MLPStack / LowRank 定义
│   ├── assemble.py           # 装配 / 恢复接口
│   └── inventory.py          # 参数 / 权重 / MAC 统计
├── examples/
│   └── example_load.py        # 加载 → 装配 → 前向 → 清单 → 恢复
├── scripts/
│   ├── export_weights.py      # 同口径重训学生并落盘、写 config.json（一次性）
│   └── recovery_train.py     # 复活训练脚手架（数据集未备，暂不运行）
└── data/
    └── README.md              # 数据集准备清单（待备）
```

## 4. 快速开始

环境：`D:\conda\envs\SNN\python.exe`（torch 2.14.1+cu130，bf16，CUDA 可用）。

```powershell
# 1) 导出学生权重与 config（约 18s 训练；首次或口径变更后重跑）
& "D:\conda\envs\SNN\python.exe" scripts\export_weights.py

# 2) 示例装配 + 前向 + 打印资源清单
& "D:\conda\envs\SNN\python.exe" examples\example_load.py
```

## 5. 接口

```python
from crippled import load_config, install_crippled, restore_original, summarize

cfg = load_config(package_dir)
handles, students = install_crippled(model, cfg, weights_dir)
# model 已装残废结构；students["ffn"][l] / students["attn"][(l, proj)] 可取小层
inv = summarize(model, cfg, students)   # 参数 / 权重 GB / MAC 清单
restore_original(model, handles)       # 恢复装配前的 forward 引用
```

- `install_crippled`：删除层挂恒等 forward；蒸馏层换 FFN 学生；保留层换注意力低秩学生。
- `restore_original`：还原所有被替换的 forward 引用，不改动教师权重。
- `summarize`：按 baseline / e34combo / e35combo 三臂统计保留参数、权重体积与理论 MAC。

## 6. 复活实验（已跑通，未完全复活）

**目标**：在当前静态压缩体上，用大规模数据集 + 小算力，观察能否把残废模型拉回；
重点看被删层断链与 v 投影短板能否被邻层补偿。

**实现状态**：`scripts/recovery_train.py` 的 `load_dataset()` 与训练循环已补全：
支持 lora（手工低秩适配器，因本机无 peft）与 joint（全部学生 + RMSNorm）两条路线，
含固定提示词评测、每步日志、步数/时长/显存硬上限，以及非有限 loss、loss 暴涨、
梯度爆炸、OOM、STOP 文件与信号的急停。教师对照 logits 保存在 `checkpoints/teacher_prompt_logits.pt`。

**实测（2026-11-26，RTX 4050 6 GB）**：
- 装配后基线两条提示词 ppl 约 158k / 121k，与教师 logits 余弦为负，确认端到端崩坏；
- 平衡中英语料 + joint + Adafactor(lr 5e-6, clip 0.5) 跑 66 步：中文 ppl 121k→48k、英文 158k→100k，
  显存稳定 4.68 GB；随后梯度范数突增至 1800 触发急停并落盘检查点；
- 结论：小算力短训能看到 ppl 下降趋势，但 logits 对齐（余弦/top5）未恢复，模型尚未复活。
  继续训练需先解决梯度尖峰（更稳的优化器/课程学习/教师旁路 KD），不建议直接放宽急停阈值。

候选路线（见 `scripts/recovery_train.py`）：

- **lora**：保留残废结构，在学生小层与可选相邻教师投影上挂 LoRA/QLoRA，主干继续冻结；
  显存占用小，优先在 6 GB 本机验证。
- **joint**：放开 FFN/注意力学生与相邻层 RMSNorm 联合微调，让邻层参与补偿；
  参数量与显存更高，需先验证 6 GB 是否放得下。

待验证项：

- 教师旁路蒸馏（logit KD，温度 T 可调）能否补偿低秩压偏的峰值。
- v 投影短板的专门补偿方式；低秩残差改造（学生 + 教师旁路残差）是否优于纯替换。
- 邻层联合微调 / 整网 QAT 的恢复幅度；LoRA 挂载点与秩扫描。
- 跨文本、多语言、长文本泛化；小样本单次测量需复测稳健性。

数据集准备见 `data/README.md`。本轮不运行训练脚本。

## 7. 口径与局限

- 小样本校准（336 token）、两条提示词单次测量；极端 ppl 不稳定，趋势以余弦 / top5 为准。
- 主干冻结，仅训学生；注意力学生与 FFN 学生未联合训练；未做整网重训 / QAT。
- bf16；KV cache 未压缩；未测长文本、多语言、代码。
- 教师主干不随包复制，仍从 `config.json` 的 `model_path` 原始权重加载；本包只含学生小层
  与装配清单。报告指标以 `exp_e34_delete_distill_combo.json`、
  `exp_e35_attn_lowrank_combo.json` 为准。
