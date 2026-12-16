# 运行指南

## 1. 环境与数据

使用 Linux、CUDA、单张 A100 40GB 和 veRL v0.9.1。在指定路径准备 veRL v0.9.1 源码（包含 `uv.lock`），安装与 GPU 驱动匹配的环境，并安装 `screen`（后台训练使用）。以下命令在 GRPO 仓库根目录运行。

```bash
export DATA_ROOT=/root/autodl-tmp/verl-a100
export VERL_REPO="$DATA_ROOT/verl"
export MODEL_PATH="$DATA_ROOT/models/Qwen2.5-3B-Instruct"
export DATA_DIR="$DATA_ROOT/data_v3_strict"

bash scripts/setup_env.sh --install
PY="$VERL_REPO/.venv/bin/python"
"$DATA_ROOT/uv-bootstrap/bin/uv" pip install --python "$PY" modelscope pandas pyarrow
"$PY" src/download_model.py --model Qwen2.5-3B-Instruct --dest "$DATA_ROOT/models"
```

下载 GSM8K 官方 main 数据集的 `train.jsonl` 和 `test.jsonl`，置于 `$DATA_ROOT/gsm8k`，然后构建 Parquet：

```bash
"$PY" src/prepare_gsm8k_strict_v3.py \
  --source "$DATA_ROOT/gsm8k" --output "$DATA_DIR" --seed 42 --val-size 500
```

复用历史划分时，增加 `--reuse-manifest /path/to/split_manifest.json`。数据输出目录应使用新路径，避免覆盖历史数据。与历史结果比较前，核对评估摘要中的 `prompt_set_sha256` 是否一致。

## 2. 训练

```bash
source configs/grpo_100step.env
bash scripts/train_3b_grpo_lora.sh --profile full --dry-run
bash scripts/train_3b_grpo_lora.sh --profile full --check
bash scripts/start_3b_grpo_lora.sh --profile full
```

前台运行可直接使用 `bash scripts/train_3b_grpo_lora.sh --profile full`。小规模检查可在新 shell 中使用 `--profile smoke`，默认 2 步且不保存检查点。保存检查点时预留至少 22 GiB 数据盘空间；训练前确保 GPU 可用显存充足。

Strict 奖励要求答案以 `#### 数值` 结尾且正确；Flexible 奖励另外接受明确的最终答案表达。100 步配置采用 Strict 奖励。单卡 FSDP 使用 `layered_summon=False`。

```bash
python3 scripts/progress.py "$DATA_ROOT/logs/$RUN_NAME.log" --follow
cat "$DATA_ROOT/logs/$RUN_NAME.exit_code"
```

## 3. LoRA 导出与评估

仅对可信的本地训练检查点执行导出。

```bash
"$PY" scripts/export_grpo3b_lora.py \
  --checkpoint "$DATA_ROOT/runs/$RUN_NAME/checkpoints/global_step_100/actor" \
  --base-model "$MODEL_PATH" --output "$DATA_ROOT/adapters/$RUN_NAME"

"$PY" src/evaluate.py --model "$MODEL_PATH" --prepared-dir "$DATA_DIR" \
  --split val --samples 200 --max-new-tokens 512 \
  --output "$DATA_ROOT/logs/${RUN_NAME}_baseline.jsonl"

"$PY" src/evaluate.py --model "$MODEL_PATH" --adapter "$DATA_ROOT/adapters/$RUN_NAME" \
  --prepared-dir "$DATA_DIR" --split val --samples 200 --max-new-tokens 512 \
  --output "$DATA_ROOT/logs/${RUN_NAME}_trained.jsonl"

python3 src/compare_evals.py "$DATA_ROOT/logs/${RUN_NAME}_baseline.jsonl" \
  "$DATA_ROOT/logs/${RUN_NAME}_trained.jsonl" --metric strict_correct
```

评估输出包含逐题 JSONL 与 summary JSON。最终独立测试使用 `--split test --allow-test --samples 0`，不用于调参。`scripts/audit_saved_answers.py` 可离线重新计算答案准确率。

## 4. 开发测试

```bash
python -m pip install -r requirements-dev.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover -s tests -v
```
