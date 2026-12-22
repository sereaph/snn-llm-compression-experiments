# SNN 可行性复盘：预训练 LLM 转脉冲神经网络的压缩与蒸馏实验

本仓库是“把预训练大语言模型（Qwen3-0.6B / 1.7B）改造成可部署的脉冲/稀疏结构”这一课题的
完整实验代码与结果索引。所有结论均为**小样本校准、有限提示词单次测量**下的实测，口径与局限
写在各脚本头部注释和 `SNN可行性复盘_事实与实验记录.md` 中，不构成通用结论。

- 报告正文：`SNN可行性复盘报告.docx`（由 `build_report_docx.py` 确定性生成）
- 事实与实验底稿：`SNN可行性复盘_事实与实验记录.md`（P1–P38 事实表 + 未验证清单 + 脚本清单）

## 一句话结论

| 方向 | 结果 |
|---|---|
| 稠密 vs 脉冲稀疏算力 | 单 token GEMM 下，脉冲实现要 T=8 时打赢稠密 fp32，需稀疏度 > 87.5%，实际发放率远达不到 |
| 单层/多层 FFN 蒸馏替换 | 小层能拟合到余弦 0.7 量级，但端到端 ppl 随替换层数放大退化；隔层优于连续 |
| 层深度/偏移层/收缩比 | 加深小层与偏移层无明确收益；拟合在 10%–17% 收缩比后饱和，更宽不转化为泛化 |
| 嵌入压缩（E19–E22） | 低秩/SVD 相对最优但代价高；哈希 MLP、IF-SNN、可逆 iNN、正交线性层全部拟合不动 |
| 1.7B 删层 + 蒸馏 + 注意力低秩（E34/E35） | 参数 −66.5%、MAC −81.1%，但端到端崩：余弦 −0.61/−0.78，top5 近 0 |
| 0 训练随机对照（E36） | 除教师外 top5 全 0；残废臂 ppl 比同结构随机学生低 2–3 个数量级（留了薄信号），但远不足找回教师 |
| 嵌入表离线画像（E37） | 嵌入占全模型 18.1%、低秩冗余有限（r256 仅 28% 能量），词表近重复仅约 1.5% |
| 残废模型复活训练（2026-11-26） | joint + Adafactor 跑 66 步：ZH ppl 121k→48k、EN 158k→100k，但余弦/top5 未恢复，梯度尖峰触发急停，**未复活** |

## 目录

```
.
├── SNN可行性复盘报告.docx          # 归档报告（脚本生成，勿手改）
├── SNN可行性复盘_事实与实验记录.md   # 事实表 / 未验证清单 / 脚本清单
├── build_report_docx.py            # 报告确定性生成脚本（改内容改这里再重跑）
├── exp_*.py / *.json               # 各实验脚本与结果（见下表）
├── make_fig*.py                    # 配图生成，输出 figs_report/
├── figs/ figs_report/              # 手绘原图与报告配图
└── crippled_model/                 # E35 残废模型独立包（装配接口 / 示例 / 训练脚手架）
```

`crippled_model/` 只含代码、配置与文档，**权重、检查点与训练语料不入库**（见 `.gitignore`）。

## 复活训练（crippled_model）

`crippled_model/scripts/recovery_train.py` 已实现完整训练循环，两条路线均为手工实现（本机无 peft）：

- `lora`：在学生小层与相邻教师投影挂低秩适配器，主干冻结；
- `joint`：放开全部学生 + RMSNorm，让邻层参与补偿。

带固定提示词评测、逐步日志、步数/时长/显存硬上限，以及非有限 loss、loss 暴涨、梯度爆炸、OOM、
`STOP` 文件与信号的急停；教师对照 logits 存 `checkpoints/teacher_prompt_logits.pt`。

2026-11-26 实测（RTX 4050 6 GB）：平衡中英语料 + joint + Adafactor(lr 5e-6, clip 0.5) 跑 66 步，
中文 ppl 121k→48k、英文 158k→100k，显存稳定 4.68 GB；随后梯度范数突增到 1800 触发急停。
**结论：ppl 有下降趋势，但 logits 对齐未恢复，模型尚未复活。** 日志见 `crippled_model/logs_recovery_*.txt`。

## 实验索引

| 脚本 | 说明 | 结果 |
|---|---|---|
| `probe_activation_stats.py` | 逐层 hook 统计负值占比与动态范围（E1 前置） | `activation_stats.json` |
| `make_figures.py` | fig1–fig5：激活、量化分辨率、稀疏收益、T×r 成本、实现对比 | `figs_report/` |
| `bench_cpu_sparse.py` | 单 token GEMM：稠密 numpy/torch vs 脉冲稀疏累加 + T 步判据 | 打印 |
| `bench_int8_vs_popcount.py` | 稠密 fp32 vs int8 量化 vs 位打包 popcount | 打印 |
| `exp_diagonal.py` | 矩阵对角置零消融 | 打印 |
| `exp_xband.py` / `exp_xband_sweep.py` | X 型带状剪枝与移除比例扫描（找崩塌台阶） | `exp_xband_sweep.json` |
| `exp_layer_fit.py` | 单层小层拟合大层 FFN（瓶颈中间维压缩） | `exp_layer_fit.json` |
| `exp_layer_prune.py` | 激进低秩删参 + 跟随拟合 | `exp_layer_prune.json` |
| `exp_layer_calib.py` | 按真实层输入分布校准的训练集重跑 | `exp_layer_calib.json` |
| `demo_speed_compare.py` | 真实场景下基线 vs 改后模型的时延对比 | `demo_speed_results.json` |
| `exp_multilayer_fit.py` | 多层替换的端到端收益 | 打印 |
| `exp_interleave_fit.py` | 隔层替换 vs 连续替换 | 打印 |
| `exp_retrain.py` / `exp_retrain_interleave.py` | 低成本局部重训（不完全解冻 / 隔层臂） | `exp_retrain*.json` |
| `exp_embed_compress.py` | 共享嵌入压缩：SVD 秩裁剪 vs 新鲜瓶颈小层 | `exp_embed_compress.json` |
| `exp_embed_surrogate.py` | 哈希桶 MLP/DNN 与 IF-SNN 代理嵌入 | `exp_embed_surrogate.json` |
| `exp_embed_inn.py` | 同维可逆耦合层代理 + 头级旁路诊断 | `exp_embed_inn.json` |
| `exp_embed_inn2.py` | 纯正交可逆线性层代理（去哈希与投影） | `exp_embed_inn2.json` |
| `exp_layer_depth.py` | 同参数量下 1/2/3 层小层对照 | `exp_layer_depth.json` |
| `exp_offset_layer.py` | OffsetLayer 作为 FFN 替换小层 | `exp_offset_layer.json` |
| `exp_contraction.py` / `exp_contraction2.py` | 收缩比扫描与拐点加密 | `exp_contraction*.json` |
| `exp_interleave_contraction.py` | 隔层蒸馏的收缩比扫描 | `exp_interleave_contraction.json` |
| `eval_baseline_gpu.py` | 1.7B GPU 基线复测（后续对照基准） | `baseline_qwen17b_gpu.json` |
| `exp_e29_sequential.py` | 1.7B 逐层 FFN 顺序蒸馏（学生栈逐层前传） | `exp_e29_sequential.json` |
| `analyze_e29.py` | E29 结果按层打印汇总（只读 JSON） | 打印 |
| `exp_e30_capacity_couple.py` | 问题层扩容扩样 + 局部耦合重训 | `exp_e30_capacity_couple.json` |
| `exp_e31_param_sweep.py` | 欠拟合层极小参数预算扫描 | `exp_e31_param_sweep.json` |
| `exp_e32_healthy_aggressive.py` | 健康层激进比值蒸馏（反向验证） | `exp_e32_healthy_aggressive.json` |
| `exp_e33_freeline_prune.py` | 自由斜率两直线裁剪 + 裁后蒸馏试点 | `exp_e33_freeline_prune.json` |
| `exp_e34_delete_distill_combo.py` | 删 6 层 + 18 层 FFN 蒸馏组合臂 | `exp_e34_delete_distill_combo.json` |
| `exp_e35_attn_lowrank_combo.py` | 在 E34 上再叠加注意力 Q/K/V/O 低秩蒸馏 | `exp_e35_attn_lowrank_combo.json` |
| `exp_e36_random_control.py` | 0 训练随机对照：teacher / crippled / 随机学生 / 随机整网 | `exp_e36_random_control.json` |
| `exp_e37_embed_profile.py` | 嵌入表离线画像：SVD 秩扫描 + 词表近邻分布（免语料） | `exp_e37_embed_profile.json` |
| `exp_e37_embed_train.py` | 嵌入侧 CPU 训练脚手架（语料门控，未接语料即退出） | — |
| `make_fig7.py` … `make_fig23.py` | 各实验对应配图，输出 `figs_report/` | — |
| `download_qwen17b.py` / `download_ms_qwen17b.py` | 1.7B 权重下载（hf-mirror / ModelScope） | 日志 |
| `probe_sources.py` / `probe_ms_range.py` | 下载源吞吐与 Range 支持探测 | 打印 |

## 复现

1. 环境：Python 3.12，`pip install -r requirements.txt`；1.7B 实验需 CUDA（本机 RTX 4050 6GB，
   bf16 + eager 注意力）。
2. **路径需要改**：脚本内的模型路径按本机固定写死（`D:\models\Qwen3-1.7B`、
   `C:\Users\user\models\qwen3-0.6b`）与项目根 `BASE`，迁移到其他机器时逐个替换即可。
3. 单条外部命令运行即可，脚本自带打印与落盘 JSON；`build_report_docx.py` 生成报告，
   目录域需用 Word 侧脚本刷新。

主要超参（各脚本头部一致）：校准语料 336 token 通用中英 10 段，EPOCHS=30、BS=512、
AdamW lr=1e-3、weight_decay=1e-4、R 增广 0.3σ；评测固定两条 held-out 提示词（中英各一），
指标为 ppl、logits 余弦、top5 重叠。

## 未入库的大文件

为控制仓库体积，以下内容被 `.gitignore` 排除，需按脚本重新生成或自行下载：

- `crippled_model/weights/`（FFN 学生 132MB + 注意力学生 315MB，由 `scripts/export_weights.py` 重训导出）
- `crippled_model/checkpoints/`（复活训练检查点，单份约 438MB，共约 1.3GB）
- `crippled_model/data/balanced|prose/`（训练语料，约 60MB / 59MB）
- `sub_weights/`（历史小层权重快照，约 417MB）
- `baseline_qwen17b_gpu_logits.pt`（基线 logits，约 28MB，由 `eval_baseline_gpu.py` 生成）

## 口径提醒

所有数字均为小样本、单次测量；极端 ppl 不稳定，趋势以余弦与 top5 为准；bf16 与 fp32、
0.6B 与 1.7B 之间不可直接比较；未做整网重训 / QAT。详见底稿“未验证事项”18 条。