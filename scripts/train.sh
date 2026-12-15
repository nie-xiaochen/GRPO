#!/usr/bin/env bash
# veRL v0.9.1 official PPO (GAE + independent Critic) / GRPO (no Critic).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
VERL_REPO="${VERL_REPO:-${DATA_ROOT}/verl}"
MODEL_PATH="${MODEL_PATH:-${DATA_ROOT}/models/Qwen2.5-0.5B-Instruct}"
DATA_DIR="${DATA_DIR:-${DATA_ROOT}/data_v2}"
PYTHON_BIN="$VERL_REPO/.venv/bin/python"
ALG=ppo PROFILE=smoke RESUME=disable DRY=0
while (($#)); do
  case "$1" in
    --algo) [[ $# -ge 2 ]] || exit 2; ALG="$2"; shift 2;;
    --profile) [[ $# -ge 2 ]] || exit 2; PROFILE="$2"; shift 2;;
    --resume) RESUME=auto; shift;;
    --dry-run) DRY=1; shift;;
    *) echo "Unknown option: $1" >&2; exit 2;;
  esac
done
[[ "$ALG" == ppo || "$ALG" == grpo ]] || { echo 'algo must be ppo or grpo' >&2;exit 2; }
[[ "$PROFILE" == smoke || "$PROFILE" == full ]] || { echo 'profile must be smoke or full' >&2;exit 2; }
if [[ "$PROFILE" == smoke ]]; then
  STEPS="${TOTAL_STEPS:-2}"
  BATCH="${TRAIN_BATCH_SIZE:-8}"
  MINI="${MINI_BATCH_SIZE:-8}"
  VAL_MAX="${VAL_SAMPLES:-16}"
  SAVE="${SAVE_FREQ:--1}"  # smoke defaults to NO 12-GiB checkpoint; user already has v1 step 2
  TEST="${TEST_FREQ:-1}"
  EPOCHS="${TOTAL_EPOCHS:-1}"
else
  STEPS="${TOTAL_STEPS:-870}"
  BATCH="${TRAIN_BATCH_SIZE:-16}"
  MINI="${MINI_BATCH_SIZE:-16}"
  VAL_MAX="${VAL_SAMPLES:-128}"
  SAVE="${SAVE_FREQ:-100}" # expect ~12GiB each 0.5B PPO checkpoint; need storage headroom
  TEST="${TEST_FREQ:-20}"
  EPOCHS="${TOTAL_EPOCHS:-3}"
  # For an intentionally short full run (e.g. TOTAL_STEPS=30), still save at end.
  if [[ -z "${SAVE_FREQ+x}" ]] && (( SAVE > STEPS )); then SAVE="$STEPS"; fi
fi
for n in "$STEPS" "$BATCH" "$MINI" "$VAL_MAX" "$TEST" "$EPOCHS"; do
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid positive integer: $n" >&2; exit 2; }
done
[[ "$SAVE" =~ ^-?[0-9]+$ ]] || { echo "Invalid SAVE_FREQ: $SAVE" >&2;exit 2; }
(( SAVE == -1 || SAVE >= 1 )) || { echo 'SAVE_FREQ must be -1 or positive' >&2;exit 2; }
(( BATCH % MINI == 0 )) || { echo 'TRAIN_BATCH_SIZE must be divisible by MINI_BATCH_SIZE' >&2;exit 2; }
if [[ "$ALG" == grpo ]]; then
  N="${GRPO_N:-4}" ADV=grpo
  [[ "$N" =~ ^[2-9][0-9]*$ ]] || { echo 'GRPO_N must be >=2' >&2;exit 2; }
  (( BATCH % N == 0 && MINI % N == 0 )) || { echo 'GRPO BATCH and MINI must be divisible by GRPO_N' >&2; exit 2; }
else
  N=1 ADV=gae
fi
RUN_NAME="${RUN_NAME:-${ALG}_${PROFILE}_$(basename "$MODEL_PATH")_v2}"
[[ "$RUN_NAME" =~ ^[a-zA-Z0-9_.-]+$ ]] || { echo 'RUN_NAME contains unsupported characters' >&2;exit 2; }
OUT="$DATA_ROOT/runs/$RUN_NAME"

# Explicit integers avoid "libgomp: Invalid OMP_NUM_THREADS" in Ray children.
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HOME="$DATA_ROOT/cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TMPDIR="$DATA_ROOT/tmp" RAY_TMPDIR="$DATA_ROOT/tmp/ray" XDG_CACHE_HOME="$DATA_ROOT/cache/xdg"
export UV_CACHE_DIR="$DATA_ROOT/cache/uv" TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn

args=(
  "data.train_files=$DATA_DIR/train.parquet"
  "data.val_files=$DATA_DIR/val.parquet"
  "data.train_batch_size=$BATCH"
  "data.val_max_samples=$VAL_MAX"
  'data.max_prompt_length=512'
  "data.max_response_length=${RESPONSE_LENGTH:-384}"
  'data.seed=42'
  'data.shuffle=True'
  'data.dataloader_num_workers=0'
  "actor_rollout_ref.model.path=$MODEL_PATH"
  'actor_rollout_ref.model.enable_gradient_checkpointing=True'
  'actor_rollout_ref.model.use_remove_padding=False'
  '+actor_rollout_ref.model.override_config.attn_implementation=sdpa'
  "actor_rollout_ref.actor.optim.lr=${ACTOR_LR:-1e-6}"
  "actor_rollout_ref.actor.ppo_mini_batch_size=$MINI"
  'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1'
  'actor_rollout_ref.actor.fsdp_config.param_offload=True'
  'actor_rollout_ref.actor.fsdp_config.optimizer_offload=True'
  'actor_rollout_ref.actor.fsdp_config.use_torch_compile=False'
  'actor_rollout_ref.actor.use_torch_compile=False'
  'actor_rollout_ref.rollout.name=vllm'
  'actor_rollout_ref.rollout.mode=async'
  "actor_rollout_ref.rollout.agent.num_workers=${AGENT_WORKERS:-1}"
  "reward.num_workers=${REWARD_WORKERS:-1}"
  "transfer_queue.backend.SimpleStorage.num_data_storage_units=${TQ_UNITS:-1}"
  'actor_rollout_ref.rollout.tensor_model_parallel_size=1'
  "actor_rollout_ref.rollout.gpu_memory_utilization=${VLLM_MEM_FRACTION:-0.25}"
  'actor_rollout_ref.rollout.enforce_eager=True'
  'actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1'
  "actor_rollout_ref.rollout.n=$N"
  'actor_rollout_ref.rollout.temperature=1.0'
  'actor_rollout_ref.rollout.top_p=0.95'
  'actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1'
  'actor_rollout_ref.ref.fsdp_config.param_offload=True'
  'actor_rollout_ref.ref.fsdp_config.use_torch_compile=False'
  "reward.custom_reward_function.path=$ROOT/src/rewards.py"
  'reward.custom_reward_function.name=compute_score'
  'reward.reward_model.enable=False'
  "algorithm.adv_estimator=$ADV"
  "algorithm.use_kl_in_reward=$([[ "$ALG" == ppo ]] && echo True || echo False)"
  'algorithm.kl_ctrl.kl_coef=0.001'
  'trainer.n_gpus_per_node=1'
  'trainer.nnodes=1'
  "trainer.total_training_steps=$STEPS"
  "trainer.total_epochs=$EPOCHS"
  "trainer.save_freq=$SAVE"
  "trainer.test_freq=$TEST"
  'trainer.val_before_train=True'
  "trainer.resume_mode=$RESUME"
  "trainer.default_local_dir=$OUT/checkpoints"
  'trainer.max_actor_ckpt_to_keep=1'
  'trainer.max_critic_ckpt_to_keep=1'
  'trainer.logger=["console","tensorboard"]'
  'trainer.project_name=a100_verl_rl_v2'
  "trainer.experiment_name=$RUN_NAME"
  "ray_kwargs.ray_init.runtime_env.py_executable=$PYTHON_BIN"
)
if [[ "$ALG" == ppo ]]; then
  args+=(
    "critic.model.path=$MODEL_PATH"
    '+critic.model.override_config.attn_implementation=sdpa'
    'critic.model.use_remove_padding=False'
    "critic.optim.lr=${CRITIC_LR:-1e-5}"
    "critic.ppo_mini_batch_size=$MINI"
    'critic.ppo_micro_batch_size_per_gpu=1'
    'critic.fsdp.param_offload=True'
    'critic.fsdp.optimizer_offload=True'
    'critic.fsdp.use_torch_compile=False'
    'actor_rollout_ref.actor.use_kl_loss=False'
  )
else
  args+=(
    'critic.enable=False'
    'actor_rollout_ref.actor.use_kl_loss=True'
    'actor_rollout_ref.actor.kl_loss_coef=0.001'
    'actor_rollout_ref.actor.kl_loss_type=low_var_kl'
  )
fi

if (( DRY )); then
  printf 'algorithm=%s profile=%s run=%s steps=%s save_freq=%s n=%s\n' "$ALG" "$PROFILE" "$RUN_NAME" "$STEPS" "$SAVE" "$N"
  printf 'python=%s\n' "$PYTHON_BIN"
  printf '%s\n' "${args[@]}"
  exit 0
fi

[[ -x "$PYTHON_BIN" ]] || { echo "Missing installed veRL Python: $PYTHON_BIN" >&2; exit 1; }
[[ -f "$DATA_DIR/split_manifest.json" ]] || { echo "Missing new dataset under $DATA_DIR; run scripts/prepare.sh" >&2;exit 1; }
python3 "$ROOT/scripts/patch_critic_sdpa.py" --check --repo "$VERL_REPO" || {
  echo 'Apply scripts/patch_critic_sdpa.py --apply before PPO; this is required without flash-attn.' >&2
  exit 1
}
# Guard against accidental overwrite after reward/prompt changes.
if [[ "$RESUME" == disable && -d "$OUT/checkpoints" ]] && compgen -G "$OUT/checkpoints/global_step_*" > /dev/null; then
  echo "Existing checkpoint under $OUT. Set a new RUN_NAME, or use --resume only for same exact config." >&2
  exit 1
fi
mkdir -p "$OUT" "$DATA_ROOT/logs" "$RAY_TMPDIR" "$XDG_CACHE_HOME" "$UV_CACHE_DIR"
export VERL_PROFILE="$PROFILE" VERL_SAVE_FREQ="$SAVE" VERL_ALGO="$ALG"
bash "$ROOT/scripts/preflight.sh"
cd "$VERL_REPO"
exec "$PYTHON_BIN" -m verl.trainer.main_ppo "${args[@]}"
