# 真实运行结果（终端记录整理版）

> 数据来自项目使用者在 AutoDL 终端粘贴的实际输出。JSON 摘要由这些输出逐字段整理，并非从 AutoDL 原始文件复制得到。
> 项目完整训练日志、200 道题逐题预测、LoRA `.safetensors`、14 GB FSDP checkpoint **不在本压缩包中**。

## 实验概况

- 模型：Qwen2.5-3B-Instruct
- 方法：GRPO + LoRA（Rank 16、Alpha 32），训练奖励为 Strict（最终以 `#### <number>` 结尾且数值正确得 1 分）
- 环境：单卡 A100 PCIe 40 GB，veRL v0.9.1、FSDP、vLLM
- 训练：100 步；每批 4 道题，每题采样 2 个回答；学习率 `3e-6`；最大输入/输出各 512 tokens
- 训练数据：GSM8K 6,973 训练 / 500 验证 / 1,319 官方测试（测试集未用于训练和调参）
- 在线验证：32 题，每 25 步执行；最终一次在线 ACC `56.25%`，**不与 200 题离线基线直接比较**
- 完成状态：`training/global_step=100`；训练退出码 `0`；最终检查点 `global_step_100` 约 14 GB
- LoRA 适配器：已从实际检查点导出，并在评估时验证 504 个 LoRA 参数名称（**权重文件未随 ZIP 附带**）

## 固定 200 题离线验证成绩

| 阶段 | Strict 正确数 | Strict ACC | Flexible ACC |
| --- | ---: | ---: | ---: |
| 原始 3B | 118 / 200 | 59.0% | 59.0% |
| GRPO-LoRA 100 步 | 126 / 200 | 63.0% | 63.0% |
| 净变化 | +8 题 | **+4.0 个百分点** | **+4.0 个百分点** |

两次评估的 `split=val`、`samples=200`、`max_new_tokens=512`、`do_sample=false`、`seed=42`、`prompt_set_sha256` 全部一致。

`prompt_set_sha256`：`9988705125fc10f55ab690b9ce5a996ee2bd70c42579ca48000404194d5ffa18`

**解释限制：** 这是同一组 200 题验证样本上观察到的提升，不代表 1,319 题官方测试集上的最终表现，也不代表该差异已经完成统计显著性检验。

## 文件说明

- `baseline_3b_val200.reported_summary.json`：终端报告的训练前完整评估摘要
- `after_grpo100_val200.reported_summary.json`：终端报告的训练后完整评估摘要
- `training_run.reported.json`：100 步训练配置、退出状态、检查点大小
- `comparison.csv`：可用 Excel / Pandas 打开的成绩对照
- `terminal_output_excerpts.txt`：实际终端日志摘录（非完整日志）
- `evidence/`：用户提供的运行截图，可用于 README 展示

## 补充真正的 AutoDL 原始结果

如果 AutoDL 实例仍在，用项目内 `scripts/collect_autodl_results.sh` 将 **实际** JSONL、summary、训练日志和 LoRA Adapter 复制到本项目 `results/autodl_actual/`；不会复制 14 GB FSDP checkpoint，也不会删除已有文件。

之后可以用 `src/compare_evals.py` 对两份逐题结果进行错误样本统计。当前 ZIP 无逐题 JSONL，因此不能据汇总数计算哪些题错转对、哪些题对转错。
