# GRPO-LoRA 数学推理强化学习

基于 veRL 和 Qwen2.5-3B-Instruct 的 GSM8K 数学推理强化学习项目，使用 GRPO + LoRA 在单张 NVIDIA A100 40GB 上完成训练，并对比微调前后的答案准确率。

## 核心功能

- GRPO 分组采样与 LoRA 参数高效微调，支持单卡 FSDP 和 vLLM rollout。
- GSM8K 固定数据划分、V3 few-shot 提示词与数值答案奖励。
- Strict / Flexible 双指标评估，统一基座模型与 LoRA 模型的推理入口。
- FSDP 检查点导出为 PEFT Adapter，支持逐题误差分析。

## 实验结果

| 指标 | 基座模型 | GRPO + LoRA（100 步） |
| --- | ---: | ---: |
| Strict ACC | 59.0% | **63.0%** |
| Flexible ACC | 59.0% | **63.0%** |
| 正确题数 | 118 / 200 | 126 / 200 |

Strict ACC 提升 **4.0 个百分点**。两次评估采用相同的 200 道验证题、提示词、512-token 最大生成长度与贪心解码；官方测试集不参与该对比。

| 实验参数 | 配置 |
| --- | --- |
| 模型 | Qwen2.5-3B-Instruct |
| 框架 | veRL 0.9.1 / PyTorch / FSDP / vLLM / PEFT |
| GPU | A100 PCIe 40GB × 1 |
| LoRA | Rank 16 / Alpha 32 |
| 训练 | 100 步 / Batch 4 / Group 2 / LR 3e-6 |
| 数据划分 | 6,973 训练 / 500 验证 / 1,319 测试 |

[实验数据](results/comparison.csv) · [训练配置](results/training_run.reported.json) · [训练曲线与终端截图](results/evidence/grpo_training_100step_final.png)

## 快速开始

在 Linux / CUDA 环境下运行。环境搭建、数据预处理、训练、LoRA 导出与评估见 [运行指南](docs/usage.md)。

```bash
export DATA_ROOT=/root/autodl-tmp/verl-a100
source configs/grpo_100step.env
bash scripts/train_3b_grpo_lora.sh --profile full --check
bash scripts/start_3b_grpo_lora.sh --profile full
```

## 项目结构

```text
configs/   100 步实验配置
src/       数据预处理、奖励函数、模型评估与结果对比
scripts/   环境搭建、训练、监控与 LoRA 导出
tests/     回归测试与单元测试
results/   实验配置、评估数据与训练记录
docs/      运行指南
```

## 相关项目

[veRL](https://github.com/volcengine/verl) · [Qwen2.5](https://github.com/QwenLM/Qwen2.5) · [GSM8K](https://github.com/openai/grade-school-math)
