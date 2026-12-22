# 复活训练语料

语料已从本机文本语料链接目录整理完成，`scripts/recovery_train.py` 已补全并实际运行。

- `train.jsonl` / `train_lines.txt`：从 `pc_corpus/corpus.jsonl` 导出的全量分块样本（168,907 条）。
- `prose/train_prose.txt`：纯叙事/文档类子集（30,000 条）。
- `balanced/train_balanced.txt`：中英交替平衡子集（29,286 条，效果最好）。

## 支持格式

- `.txt` / `.jsonl`：每行一条自然语言样本；脚本内 tokenize 并按 `max_len` 切块。
- `.pt`：已分词的 `LongTensor`（input_ids），按窗口切分。

## 规模与覆盖（建议）

- 量级：先做中小规模验证（数万至数十万条），小算力下优先看趋势，不追求一次性整网收敛。
- 语言：中文 + 英文双覆盖，避免只在单语言上补偿。
- 领域：通用叙事、科普、日常对话为主；可混入少量代码/技术文本，但需单独标注。
- 长度：覆盖短句到中长段；评测固定两条提示词（中英各一），不混入训练集。

## 预留评测集

`recovery_train.py` 内 `FIXED_PROMPTS` 为两条 held-out 提示词：

- EN：Transformers / self-attention / feed-forward / spiking neurons 主题句。
- ZH：自注意力 / 前馈网络 / 脉冲神经元主题句。

训练语料不得包含这两条原文；每个 epoch 在其上测 ppl、logits 余弦、top5 重叠。

## 待办

- [ ] 收集并清洗语料，去除重复与乱码。
- [ ] 确定 train / held-out 划分，固定随机种子。
- [ ] 接入 `load_dataset()`：文本/分词加载、切块、DataLoader。
- [ ] 记录每条样本长度分布，确认 `max_len` 合理。
- [ ] 跑通 lora 路线小样本前向/反向，再谈规模。

## 注意

- 本机 6 GB 显存：整网全量微调的 Adam 状态放不下；优先 LoRA/QLoRA 或邻层联合微调。
- bf16 下关注激活溢出与损失发散；小学习率起步。
- 跨文本、多语言、长文本泛化在本项目此前均未验证，复活结果需复测稳健性。
