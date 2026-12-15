#!/usr/bin/env bash
# Standalone veRL v0.9.1 / one A100 40G / Qwen2.5-3B-Instruct / GRPO+LoRA.
# Place in EXISTING verl_a100_rl_v2/scripts/, do not replace PPO scripts.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
VERL_REPO="${VERL_REPO:-$BASE/verl}"
PY="$VERL_REPO/.venv/bin/python"
MODEL_PATH="${MODEL_PATH:-$BASE/models/Qwen2.5-3B-Instruct}"
DATA_DIR="${DATA_DIR:-$BASE/data_v3_strict}"
PROFILE=smoke DRY=0 CHECK=0 RESUME=disable
while (($#)); do
  case "$1" in
    --profile) [[ $# -ge 2 ]] || exit 2; PROFILE="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    --check) CHECK=1; shift;;
    --resume) RESUME=auto; shift;;
    *) echo "Unknown argument: $1" >&2; exit 2;;
  esac
done
[[ "$PROFILE" == smoke || "$PROFILE" == full ]] || { echo 'profile must be smoke|full' >&2;exit 2; }
REWARD_MODE="${REWARD_MODE:-flexible}"
[[ "$REWARD_MODE" == flexible || "$REWARD_MODE" == strict ]] || { echo 'REWARD_MODE must be flexible|strict' >&2;exit 2; }
RUN_NAME="${RUN_NAME:-grpo3b_lora_${PROFILE}_${REWARD_MODE}_trial1}"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo 'RUN_NAME must be simple alphanumeric/underscore/dot/hyphen' >&2;exit 2; }
if [[ "$PROFILE" == smoke ]]; then
  STEPS="${TOTAL_STEPS:-2}"; BATCH="${TRAIN_BATCH_SIZE:-4}"; N="${GRPO_N:-2}";
  MINI="${MINI_BATCH_SIZE:-4}"; VAL="${VAL_SAMPLES:-16}"
  SAVE="${SAVE_FREQ:--1}"; TEST="${TEST_FREQ:-2}"; EPOCHS="${TOTAL_EPOCHS:-1}"
else
  STEPS="${TOTAL_STEPS:-30}"; BATCH="${TRAIN_BATCH_SIZE:-4}"; N="${GRPO_N:-4}";
  MINI="${MINI_BATCH_SIZE:-4}"; VAL="${VAL_SAMPLES:-32}"
  SAVE="${SAVE_FREQ:-$STEPS}"; TEST="${TEST_FREQ:-5}"; EPOCHS="${TOTAL_EPOCHS:-1}"
fi
RANK="${LORA_RANK:-16}"; ALPHA="${LORA_ALPHA:-32}"
RESPONSE_LENGTH="${RESPONSE_LENGTH:-512}"; PROMPT_LENGTH="${PROMPT_LENGTH:-512}"
VLLM_MEM="${VLLM_MEM_FRACTION:-0.25}"
for x in "$STEPS" "$BATCH" "$MINI" "$VAL" "$TEST" "$EPOCHS" "$N" "$RANK" "$ALPHA" "$RESPONSE_LENGTH" "$PROMPT_LENGTH"; do
  [[ "$x" =~ ^[1-9][0-9]*$ ]] || { echo "Expected positive integer: $x" >&2;exit 2; }
done
[[ "$SAVE" == -1 || "$SAVE" =~ ^[1-9][0-9]*$ ]] || { echo 'SAVE_FREQ must be -1 or positive' >&2; exit 2; }
(( N >= 2 )) || { echo 'GRPO_N must be >=2' >&2; exit 2; }
(( BATCH % MINI == 0 )) || { echo 'TRAIN_BATCH_SIZE must be divisible by MINI_BATCH_SIZE' >&2;exit 2; }
# Each prompt produces N rollouts, so allow mini-batches aligned to N.
(( MINI % N == 0 )) || { echo 'MINI_BATCH_SIZE must be divisible by GRPO_N' >&2;exit 2; }
[[ "$VLLM_MEM" =~ ^0\.[0-9]+$ ]] || { echo 'VLLM_MEM_FRACTION should be 0.x' >&2;exit 2; }
# Environment variables must be defined before starting Ray workers.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HOME="$BASE/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TMPDIR="$BASE/tmp" RAY_TMPDIR="$BASE/tmp/ray" XDG_CACHE_HOME="$BASE/cache/xdg" UV_CACHE_DIR="$BASE/cache/uv"
export PYTHONUNBUFFERED=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
REWARD_FILE="$ROOT/src/rewards.py"
[[ "$REWARD_MODE" == strict ]] && REWARD_FILE="$ROOT/src/rewards_strict_v3.py"
OUT="$BASE/runs/$RUN_NAME"
args=(
  "data.train_files=$DATA_DIR/train.parquet"
  "data.val_files=$DATA_DIR/val.parquet"
  "data.train_batch_size=$BATCH"
  "data.val_max_samples=$VAL"
  "data.max_prompt_length=$PROMPT_LENGTH"
  "data.max_response_length=$RESPONSE_LENGTH"
  'data.filter_overlong_prompts=True'
  'data.truncation=error'
  'data.seed=42'
  'data.shuffle=True'
  'data.dataloader_num_workers=0'
  "actor_rollout_ref.model.path=$MODEL_PATH"
  "actor_rollout_ref.model.lora_rank=$RANK"
  "actor_rollout_ref.model.lora_alpha=$ALPHA"
  'actor_rollout_ref.model.target_modules=all-linear'
  'actor_rollout_ref.model.enable_gradient_checkpointing=True'
  'actor_rollout_ref.model.use_remove_padding=False'
  '+actor_rollout_ref.model.override_config.attn_implementation=sdpa'
  "actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-3e-6}"
  "actor_rollout_ref.actor.ppo_mini_batch_size=$MINI"
  'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1'
  'actor_rollout_ref.actor.use_dynamic_bsz=False'
  'actor_rollout_ref.actor.fsdp_config.param_offload=True'
  'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True'
  'actor_rollout_ref.actor.fsdp_config.use_torch_compile=False'
  'actor_rollout_ref.actor.use_torch_compile=False'
  'actor_rollout_ref.actor.use_kl_loss=True'
  'actor_rollout_ref.actor.kl_loss_coef=0.001'
  'actor_rollout_ref.actor.kl_loss_type=low_var_kl'
  'actor_rollout_ref.rollout.name=vllm'
  'actor_rollout_ref.rollout.mode=async'
  'actor_rollout_ref.rollout.load_format=safetensors'
  'actor_rollout_ref.rollout.layered_summon=False'
  'actor_rollout_ref.rollout.tensor_model_parallel_size=1'
  "actor_rollout_ref.rollout.gpu_memory_utilization=$VLLM_MEM"
  'actor_rollout_ref.rollout.enforce_eager=True'
  "actor_rollout_ref.rollout.max_model_len=${MAX_MODEL_LEN:-1536}"
  "actor_rollout_ref.rollout.max_num_batched_tokens=${MAX_BATCHED_TOKENS:-1536}"
  "actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS:-4}"
  'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1'
  "actor_rollout_ref.rollout.agent.num_workers=${AGENT_WORKERS:-1}"
  "actor_rollout_ref.rollout.n=$N"
  'actor_rollout_ref.rollout.temperature=1.0'
  'actor_rollout_ref.rollout.top_p=0.95'
  'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1'
  'actor_rollout_ref.ref.fsdp_config.param_offload=True'
  'actor_rollout_ref.ref.fsdp_config.use_torch_compile=False'
  "reward.custom_reward_function.path=$REWARD_FILE"
  'reward.custom_reward_function.name=compute_score'
  'reward.reward_model.enable=False'
  "reward.num_workers=${REWARD_WORKERS:-1}"
  'transfer_queue.backend.SimpleStorage.num_data_storage_units=1'
  'algorithm.adv_estimator=grpo'
  'algorithm.use_kl_in_reward=False'
  'critic.enable=False'
  'trainer.n_gpus_per_node=1'
  'trainer.nnodes=1'
  "trainer.total_training_steps=$STEPS"
  "trainer.total_epochs=$EPOCHS"
  "trainer.save_freq=$SAVE"
  "trainer.test_freq=$TEST"
  'trainer.val_before_train=False'
  "trainer.resume_mode=$RESUME"
  "trainer.default_local_dir=$OUT/checkpoints"
  'trainer.max_actor_ckpt_to_keep=1'
  'trainer.max_critic_ckpt_to_keep=1'
  'trainer.logger=["console","tensorboard"]'
  'trainer.project_name=a100_verl_grpo3b_lora'
  "trainer.experiment_name=$RUN_NAME"
  "ray_kwargs.ray_init.runtime_env.py_executable=$PY"
)
printf 'Mode: GRPO+LoRA | %s | model=%s | data=%s | reward=%s\n' "$PROFILE" "$MODEL_PATH" "$DATA_DIR" "$REWARD_MODE"
printf 'Run=%s steps=%s batch=%s group_n=%s mini=%s lora=%s/%s prompt=%s response=%s save=%s\n' \
  "$RUN_NAME" "$STEPS" "$BATCH" "$N" "$MINI" "$RANK" "$ALPHA" "$PROMPT_LENGTH" "$RESPONSE_LENGTH" "$SAVE"
if (( DRY )); then
  printf '%s\n' "----- Hydra overrides (dry-run; no GPU or filesystem change) -----"
  printf '%s\n' "${args[@]}"
  exit 0
fi
[[ -x "$PY" ]] || { echo "Missing veRL Python: $PY" >&2;exit 1; }
[[ -f "$VERL_REPO/verl/trainer/main_ppo.py" && -f "$VERL_REPO/uv.lock" ]] || { echo 'Official veRL repo not found' >&2; exit 1; }
[[ -s "$MODEL_PATH/config.json" ]] || { echo "Model config missing: $MODEL_PATH" >&2;exit 1; }
find "$MODEL_PATH" -maxdepth 1 -name '*.safetensors' -type f | grep -q . || { echo 'Model .safetensors missing; finish ModelScope download first' >&2;exit 1; }
[[ -f "$REWARD_FILE" ]] || { echo "Reward implementation missing: $REWARD_FILE" >&2;exit 1; }
for f in train.parquet val.parquet test.parquet split_manifest.json; do
  [[ -s "$DATA_DIR/$f" ]] || { echo "Missing data: $DATA_DIR/$f" >&2; exit 1; }
done
"$PY" - "$DATA_DIR" "$BASE" "$MODEL_PATH" "$SAVE" "$PROFILE" <<'PY'
import json, os, shutil, sys
from pathlib import Path
data,base,model,save,profile = sys.argv[1:]
m=json.load(open(Path(data)/'split_manifest.json',encoding='utf-8'))
assert (m.get('training_size'),m.get('validation_size'),m.get('test_size'))==(6973,500,1319), 'GSM8K split mismatch'
assert m.get('prompt_version')=='gsm8k_a100_v3_fewshot_strict', f'V3 prompt expected, got {m.get("prompt_version")!r}'
cfg=json.load(open(Path(model)/'config.json',encoding='utf-8'))
assert cfg.get('model_type')=='qwen2', 'Expected Qwen2.5 family; inspect config.json'
assert '3B' in Path(model).name, 'Expected a dedicated Qwen2.5-3B-Instruct model directory'
idx=Path(model)/'model.safetensors.index.json'
if idx.exists():
    weights=json.loads(idx.read_text(encoding='utf-8'))['weight_map']
    for filename in set(weights.values()):
        assert (Path(model)/filename).stat().st_size>1000, f'Missing or empty weight shard: {filename}'
# Storage headroom is a safety policy, not a GPU requirement.
min_free=float(os.getenv('MIN_FREE_GIB', '22' if save!='-1' else '5'))
free=shutil.disk_usage(base).free/2**30
print(f'Preflight: V3 6973/500/1319; free disk={free:.1f}GiB (minimum={min_free:g}GiB)')
if free<min_free: raise SystemExit('Insufficient data-disk space; do not delete V1 checkpoints. Expand disk if saving.')
PY
"$PY" - <<'PY'
import importlib.util
for pkg in ('peft','vllm','ray','torch','transformers'):
    if importlib.util.find_spec(pkg) is None:
        raise SystemExit('Missing package in installed veRL venv: '+pkg)
import torch
assert torch.cuda.is_available(), 'CUDA GPU not available'
free,total=torch.cuda.mem_get_info()
print(f'veRL LoRA dependencies present; GPU free={free/2**30:.1f}GiB / {total/2**30:.1f}GiB')
if free<29*(1024**3): raise SystemExit('GPU appears busy: need >=29GiB free; stop existing evaluation/training first')
PY
if (( CHECK )); then echo 'Configuration preflight OK (does not prove A100 runtime fit)'; exit 0; fi
if [[ "$RESUME" == disable && -d "$OUT/checkpoints" ]] && compgen -G "$OUT/checkpoints/global_step_*" >/dev/null; then
  echo "Existing checkpoints: $OUT. Choose NEW RUN_NAME or use --resume with exactly same config." >&2;exit 1
fi
mkdir -p "$OUT" "$BASE/logs" "$RAY_TMPDIR" "$XDG_CACHE_HOME" "$UV_CACHE_DIR"
cd "$VERL_REPO"
exec "$PY" -m verl.trainer.main_ppo "${args[@]}"
