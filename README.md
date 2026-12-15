# Qwen2.5-3B 数学推理强化学习（GRPO + LoRA）

基于 **veRL**，使用 **GRPO + LoRA** 对 Qwen2.5-3B-Instruct 进行 GSM8K 数学推理强化学习微调，在单张 NVIDIA A100 40GB 上完成 100 步训练，并对比训练前后的答案准确率。

## 实验结果

| 指标 | 原始模型 | GRPO + LoRA（100 步） |
| --- | ---: | ---: |
| GSM8K Strict ACC | 59.0% | **63.0%** |
| 正确题数 | 118 / 200 | **126 / 200** |
| Flexible ACC | 59.0% | **63.0%** |

**Strict ACC 提升 4.0 个百分点。** 对比使用相同的 200 道验证题、V3 提示词、512-token 最大生成长度和贪心解码。以上为**验证集结果**，尚未在 GSM8K 官方独立测试集上评估。

## 实验配置

| 项目 | 配置 |
| --- | --- |
| 基座模型 | Qwen2.5-3B-Instruct |
| 训练框架 | veRL v0.9.1、PyTorch、FSDP、vLLM、PEFT |
| GPU | NVIDIA A100 PCIe 40GB × 1 |
| 算法 | GRPO + LoRA（Rank 16 / Alpha 32） |
| 奖励函数 | Strict：最终以 `#### 数字` 结尾且答案正确得 1 分 |
| 训练参数 | 100 步；Batch 4；每题生成 2 个回答；学习率 `3e-6` |
| 最大长度 | Prompt 512 tokens；Response 512 tokens |
| 数据划分 | 训练 6,973 / 验证 500 / 官方测试 1,319 |

训练过程中修复了单卡 FSDP `NO_SHARD` 的权重同步兼容问题（`layered_summon=False`）。最终训练退出码为 `0`，成功导出并加载 LoRA Adapter。

## 项目结构

```text
src/       数据预处理、Strict 奖励、模型评估与结果对比
scripts/   GRPO-LoRA 训练、监控、LoRA 导出脚本
results/   实验结果汇总、对比表和运行截图
tests/     单元测试
```

## 运行方式

需要预先准备 **veRL v0.9.1 环境、Qwen2.5-3B-Instruct 权重和 V3 GSM8K Parquet 数据**。示例路径适用于本项目的 AutoDL 环境。

```bash
BASE=/root/autodl-tmp/verl-a100
cd "$BASE/verl_a100_rl_v2"

export MODEL_PATH="$BASE/models/Qwen2.5-3B-Instruct"
export DATA_DIR="$BASE/data_v3_strict"
export REWARD_MODE=strict
export RUN_NAME=grpo3b_lora_full_strict_100step_reproduce
export TOTAL_STEPS=100 TRAIN_BATCH_SIZE=4 MINI_BATCH_SIZE=4 GRPO_N=2
export LORA_RANK=16 LORA_ALPHA=32 ACTOR_LR=3e-6
export PROMPT_LENGTH=512 RESPONSE_LENGTH=512
export SAVE_FREQ=25 TEST_FREQ=25 VAL_SAMPLES=32

bash scripts/train_3b_grpo_lora.sh --profile full --check
bash scripts/start_3b_grpo_lora.sh --profile full
```

查看训练指标及退出状态：

```bash
python3 scripts/progress.py "$BASE/logs/$RUN_NAME.log" --last 8
cat "$BASE/logs/$RUN_NAME.exit_code"
```

从第 100 步检查点导出 LoRA 并复测：

```bash
"$BASE/verl/.venv/bin/python" scripts/export_grpo3b_lora.py \
  --checkpoint "$BASE/runs/$RUN_NAME/checkpoints/global_step_100/actor" \
  --base-model "$MODEL_PATH" \
  --output "$BASE/adapters/$RUN_NAME"

"$BASE/verl/.venv/bin/python" src/evaluate_3b_lora.py \
  --model "$MODEL_PATH" --adapter "$BASE/adapters/$RUN_NAME" \
  --prepared-dir "$DATA_DIR" --split val --samples 200 \
  --max-new-tokens 512 \
  --output "$BASE/logs/${RUN_NAME}_val200.jsonl"
```

## 实验记录

- [训练前后评估摘要](results/README.md) · [结果对比 CSV](results/comparison.csv)
- [100 步训练完成截图](results/evidence/grpo_training_100step_final.png)
- [采集 AutoDL 原始日志与适配器](scripts/collect_autodl_results.sh)

> 仓库压缩包包含源码及根据实际终端输出整理的结果，不包含第三方 veRL 环境、3B 模型权重、真实 LoRA 权重、完整原始日志或 14GB FSDP 检查点。
