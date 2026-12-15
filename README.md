> **3B GRPO-LoRA 已完成的实验与准确率结果：** 请先阅读 [README_PROJECT_RESULTS.md](README_PROJECT_RESULTS.md) 和 [results/README.md](results/README.md)。

# veRL A100 单卡 PPO + GRPO 可复现实验（v2 修复整合版）

**适配环境**：AutoDL NVIDIA A100 PCIe 40GB、单卡、Ray 可用 CPU 约 10 个、内存限制 72GiB、Python 3.12、官方 **veRL v0.9.1**。本项目是运行脚本、数据/评分/评估/诊断代码，**不包含** 第三方 veRL 源码、已经安装的 Python 虚拟环境、GSM8K 原始数据、Qwen 权重或之前的训练检查点，需重用现有服务器对应目录。

按教材第 234–239 页保留 **GSM8K → Parquet → 规则奖励 → PPO 独立 Critic/GRPO 组相对优势 → TensorBoard、检查点和验证**。与教材的 8 GPU、Qwen2.5-3B 配置不同，此项目必须按单张 A100 调小批次和 Ray Worker 数。**没有在本地容器连接你的 A100 完整执行 v2 的训练**；我们知道 v1 的 PPO 已经在你的机器上跑完两次真实更新并生成 12GiB 的 step2 Actor/Critic 检查点，但最后遇到 DataLoader 子进程被杀；v2 的新奖励与 GRPO 仍需在真实 GPU 上验证。不要把本地静态测试当作训练实测。

## 目录

```
verl_a100_rl_v2/
├── README.md
├── configs/profiles.env
├── src/
│   ├── prepare_gsm8k.py    # 固定 train/val 分割，构建 train/val/test Parquet
│   ├── rewards.py          # 最终答案灵活评分（保留严格口径以对照）
│   ├── evaluate.py         # 从训练用 Parquet 读取相同 prompt 的基线/微调评测
│   ├── compare_evals.py    # 配对准确率差异、McNemar exact test
│   └── download_model.py   # ModelScope 下载 Qwen2.5 0.5B / 1.5B
├── scripts/
│   ├── setup_env.sh        # 需要重装时 uv sync 跳过无效 flash-attn wheel
│   ├── patch_critic_sdpa.py# 只在 veRL v0.9.1 Critic 的两个硬编码点切换 SDPA
│   ├── prepare.sh          # 重用旧 train/val 样本分割，但生成新提示词 data_v2
│   ├── train.sh            # 官方 PPO/GRPO 配置 (smoke/full/resume/dry-run)
│   ├── start.sh            # screen 后台启动并写完整日志和退出状态
│   ├── progress.py         # 只显示 loss/reward/step/错误，不刷满屏配置
│   ├── status.sh           # 查看 screen、磁盘、显存、训练摘要
│   ├── audit_saved_answers.py # 零 GPU 复核用户之前 8 题的答案
│   ├── merge_actor.sh      # FSDP Actor 检查点转 HuggingFace 模型
│   └── preflight.sh       # A100、路径、数据版本、磁盘空间检查
└── tests/
    ├── test_project.py
    └── test_reward_v2.py
```

## 0. 对已有服务器的无破坏升级（建议按顺序执行）

已有文件：

- veRL 源码 `/root/autodl-tmp/verl-a100/verl/`，v0.9.1
- 已安装环境 `/root/autodl-tmp/verl-a100/verl/.venv/`，PyTorch 2.11+cu130 / vLLM 0.24 / Ray 2.55
- 原始 GSM8K `/root/autodl-tmp/grpo-qwen3-8b/data/{train,test}.jsonl`
- 原数据 `/root/autodl-tmp/verl-a100/data/` 和模型 `.../models/Qwen2.5-0.5B-Instruct/`
- **必须保留**以前的 PPO 检查点 `runs/ppo_smoke_Qwen2.5-0.5B-Instruct/checkpoints/global_step_2`

把本包 `verl_a100_rl_v2.zip` 上传到 `/root/autodl-tmp/`，然后：

```bash
cd /root/autodl-tmp/verl-a100
unzip -o /root/autodl-tmp/verl_a100_rl_v2.zip
cd verl_a100_rl_v2

# 1. 运行无需 GPU 的测试
python3 -m unittest discover -s tests -v
python3 tests/test_reward_v2.py

# 2. 不重装已安装的依赖，仅检查
bash scripts/setup_env.sh --check

# 3. Critic ValueHead 修复（之前已打补丁的机器会报告 already uses SDPA）
python3 scripts/patch_critic_sdpa.py --apply
python3 scripts/patch_critic_sdpa.py --check

# 4. 复用旧验证分割，重新写入短提示词到全新 data_v2（不覆盖 data/）
bash scripts/prepare.sh

# 5. 离线复核之前的八道题；期待灵活6/8，严格0/8
python3 scripts/audit_saved_answers.py /root/autodl-tmp/verl-a100/logs/base_val8_prompt_v2.jsonl
```

**重新构建 data_v2 非常重要**：光改 `INSTRUCTION` 不会修改已生成的 Parquet。`prepare.sh` 会重用旧数据目录里的 `split_manifest.json`，确保训练 6973、验证 500、官方 test 1319 题以及原验证样本 ID 不变。如果输入原始文件发生变化，脚本会尝试验证输入 SHA256；以后保存新清单供复现。

## 1. 先运行无检查点的 PPO 两步冒烟测试

此前每个 PPO 检查点约 **12 GiB**，你当前磁盘 50 GiB 总容量、可用约 18 GiB。因此新项目 **smoke 默认 `SAVE_FREQ=-1` 不保存检查点**，专注检验新奖励能否非零，以及是否能正常结束。已经有 v1 的 `global_step_2` 可作为历史检查点，完全不需要再次制造 12 GiB 的测试产物。

```bash
cd /root/autodl-tmp/verl-a100/verl_a100_rl_v2
export MODEL_PATH=/root/autodl-tmp/verl-a100/models/Qwen2.5-0.5B-Instruct
bash scripts/train.sh --algo ppo --profile smoke --dry-run | head -40

# 确认没有其他 PPO/GRPO 或共用 Ray 训练任务：
screen -ls
nvidia-smi
bash scripts/start.sh --algo ppo --profile smoke
```

**只看简短训练指标，不再输出大段 Python 字典**：

```bash
python3 scripts/progress.py /root/autodl-tmp/verl-a100/logs/verl_ppo_smoke_v2.log --follow
```

`Ctrl+C` 只退出这个日志查看器，不会停止 `screen` 中的训练。完成后：

```bash
bash scripts/status.sh
cat /root/autodl-tmp/verl-a100/logs/verl_ppo_smoke_v2.exit_code
```

退出码 `0` + `training/global_step` 达到 2 + Actor/Critic 的 loss 指标表示完整的训练 smoke 成功。若验证奖励偶尔为 0，不能仅凭 16 个验证样本断言奖励逻辑失败；先查看离线 8 题审计及更多验证样本。

如果想再单独验证 checkpoint 保存（默认不开）：在确认至少有约 17 GiB 空余后，使用**新的** `RUN_NAME`，设置 `SAVE_FREQ=2`，单次写入可能约 12 GiB，磁盘压力很大，不推荐现在这样做。

## 2. GRPO 两步冒烟测试

**确认 PPO screen 已结束，且没有其他 Ray 工作任务占资源**，执行：

```bash
cd /root/autodl-tmp/verl-a100/verl_a100_rl_v2
bash scripts/train.sh --algo grpo --profile smoke --dry-run | head -40
bash scripts/start.sh --algo grpo --profile smoke
python3 scripts/progress.py /root/autodl-tmp/verl-a100/logs/verl_grpo_smoke_v2.log --follow
```

PPO：`algorithm.adv_estimator=gae`，Actor + Reference + **独立 Critic**，使用 KL reward，单题一个 completion。

GRPO：`algorithm.adv_estimator=grpo`，`critic.enable=False`，每题 4 个 completions，Actor KL loss 开启、reward 内 KL 关闭，避免双重 KL 惩罚。单 GPU，micro-batch 1，vLLM eager，`num_workers=1`，TransferQueue SimpleStorage=1。

## 3. 评估原模型（同一份 Parquet）

这是 PPO 前的固定基线，不会生成大型检查点。使用 **0.5B 原模型**：

```bash
BASE=/root/autodl-tmp/verl-a100
cd "$BASE/verl_a100_rl_v2"
"$BASE/verl/.venv/bin/python" src/evaluate.py \
 --model "$BASE/models/Qwen2.5-0.5B-Instruct" \
 --prepared-dir "$BASE/data_v2" \
 --split val --samples 32 --max-new-tokens 384 --quiet \
 --output "$BASE/logs/base_v2_val32.jsonl"

python3 scripts/audit_saved_answers.py "$BASE/logs/base_v2_val32.jsonl"
```

`accuracy`：宽松但保守的最终答案准确率，`strict_accuracy`：教材 `#### 数字` 格式准确率。**不可把这两种口径混为一谈，更不能把 v1 的 0% 严格评分和 v2 的宽松评分解释成训练提升。**

最好在使用验证集完成奖励和提示词调试后，固定 `--samples 200` 或全 500 题测基础模型、PPO、GRPO。它们须采用**相同的 Parquet/384 tokens/贪心解码/奖励函数**。

## 4. 正式训练前：必须扩大磁盘或释放空间

当前数据盘剩余 ~18 GiB，不能直接启动正式 PPO：保存一次 0.5B 的 PPO Actor + Critic + optimizer 就约 12 GiB；保存新检查点的过程中，旧检查点尚未清理，可能短暂需要更大空间。v2 的 `preflight.sh` 默认要求 full 0.5B 至少 26 GiB 空闲，1.5B 至少 40 GiB（只是安全阈值，不是硬件硬性要求）。**最稳妥是扩充 AutoDL 数据盘至至少 100 GiB 或将备份 checkpoint 移到独立空间。不要直接删除 v1 唯一的 step2。**

待磁盘满足后，建议先用 `TOTAL_STEPS=30` 对比基线，再扩大到 200/870 步：

```bash
cd /root/autodl-tmp/verl-a100/verl_a100_rl_v2
export TOTAL_STEPS=30
export RUN_NAME=ppo_30steps_v2
bash scripts/start.sh --algo ppo --profile full
python3 scripts/progress.py /root/autodl-tmp/verl-a100/logs/verl_ppo_full_v2.log --follow
```

**注意**：默认 full 每 100 步保存；若 `TOTAL_STEPS=30` 且未指定 `SAVE_FREQ`，脚本会在第 30 步保存一次检查点。完整训练时最多保留一份新 checkpoint、每 20 步验证 128 题。不要因为旧 checkpoint 名相同而隐式覆盖：`RUN_NAME` 必须体现模型和超参版本。

GRPO 正式训练：`export RUN_NAME=grpo_30steps_v2; TOTAL_STEPS=30 SAVE_FREQ=30 bash scripts/start.sh --algo grpo --profile full`（同样先检查磁盘）。

**训练快照恢复**：只在同一数据、奖励版本、算法、模型与所有训练超参完全相同的条件下，再运行 `bash scripts/start.sh --algo ppo --profile full --resume` 并使用相同 `RUN_NAME`。**不要用 v1 的 checkpoint 继续 v2 训练**，因为提示词/奖励函数已变化。

## 5. 导出训练后模型并进行基线对照

veRL FSDP `global_step_N/actor` **不能直接给 Transformers 加载**。先合并：

```bash
BASE=/root/autodl-tmp/verl-a100
cd "$BASE/verl_a100_rl_v2"
bash scripts/merge_actor.sh \
  "$BASE/runs/ppo_30steps_v2/checkpoints/global_step_30/actor" \
  "$BASE/runs/ppo_30steps_v2/hf_actor_step30"
```

然后调用与基线完全相同的 `src/evaluate.py`，但 `--model` 指向 `hf_actor_step30`，保存 `ppo_v2_val32.jsonl`：

```bash
python3 src/compare_evals.py "$BASE/logs/base_v2_val32.jsonl" "$BASE/logs/ppo_v2_val32.jsonl"
python3 src/compare_evals.py "$BASE/logs/base_v2_val32.jsonl" "$BASE/logs/ppo_v2_val32.jsonl" --metric strict_correct
```

脚本会拒绝**不同题目 ID、不同 prompt、不同 token 限制或不同评分版本**的比较；输出配对准确率差异及 McNemar 精确检验。GRPO 模型导出后重复同样对照。1319 道官方 test 只在模型与超参最终选好之后通过 `--split test --allow-test` 使用一次，避免泄漏。

## 6. 安装异常、源码补丁及其他已有故障

| 之前的真实问题 | v2 措施 |
|---|---|
| veRL 锁定的 FlashAttention wheel 404 | `setup_env.sh --install` 使用 `uv sync --frozen --all-packages --extra vllm --extra fsdp --no-install-package flash-attn`；训练只调用已安装的 `.venv/bin/python`，不再通过 `uv run` 同步 |
| Critic 强制 `flash_attention_2` | `patch_critic_sdpa.py --apply` 仅替换 `load_valuehead_model()` 两个硬编码位置，备份原文件；`--check` 验证；`--restore` 恢复 |
| Actor 没有 FlashAttention | 关闭 `use_remove_padding`，同时使用 PyTorch `sdpa`；Critic 同理 |
| Ray 10 CPU / 8 存储 Worker 占满 CPU | `transfer_queue.backend.SimpleStorage.num_data_storage_units=1`，Reward 和 Agent Worker=1 |
| `OMP_NUM_THREADS` 无效 | 训练入口固定 `OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4` |
| DataLoader worker 被 signal Killed | `data.dataloader_num_workers=0`；当时 cgroup `oom_kill=0`，不能认定由 OOM 导致 |
| 一个 PPO checkpoint 12 GiB、磁盘只有 50 GiB | smoke 默认 `save_freq=-1`，full 默认一个历史检查点 + 预检查；不删除原有文件 |
| 0.5B 有正确最终数字却无 `####`，严格奖励 0/8 | 新评分器优先严格、保守识别最终 `\\boxed`、加粗最终数或明确结论句；另外报告 strict 与 flexible 两套指标 |
| `tail|grep` 仍打印几千字段 | `scripts/progress.py` 提取关键字段显示，完整日志保留在文件 |
| ZIP 解压丢失 `train.sh` 可执行权限 | `start.sh` 明确用 `bash scripts/train.sh` 启动，不需要执行位 |

**首次重装依赖（当前你不需要执行）**：

```bash
bash scripts/setup_env.sh --install
```

需先准备 `/root/autodl-tmp/verl-a100/verl/` 官方 v0.9.1 含 `uv.lock`。项目不再把在线安装作为默认操作，不会重装你已经正常运行的 torch/vLLM。

源码补丁恢复：

```bash
python3 scripts/patch_critic_sdpa.py --restore
```

**v2 验收标准**：基础 Parquet train/val/test=6973/500/1319、源数据切分不变；13 个奖励回归用例通过；PPO smoke 日志有真实的 Actor/Critic 更新及非 NaN 的奖励/损失；GRPO smoke 真实运行，GRPO 不要求 Critic；两个 smoke 退出码为 0；更长的 PPO/GRPO 在**同一评估口径**下与原模型有可信的配对差异，具体是否提高必须以数据为准，不提前保证提升。

## 参考来源

- 教材照片第 234–239 页：基于 VeRL 的 GSM8K PPO/GRPO 流程、strict/flexible 奖励、TensorBoard 图。
- 官方 veRL **v0.9.1**：https://github.com/verl-project/verl/tree/v0.9.1
- veRL Attention Override：https://verl.readthedocs.io/en/latest/advance/attention_implementation.html
- veRL FSDP Checkpoint Merger：https://verl.readthedocs.io/en/latest/advance/checkpoint.html

