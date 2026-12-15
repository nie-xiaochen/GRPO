#!/usr/bin/env bash
# Detached screen runner, separate from V2 PPO/GRPO jobs and logs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
PROFILE=smoke
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  if [[ "${args[$i]}" == --profile ]]; then
    [[ $((i+1)) -lt ${#args[@]} ]] || exit 2
    PROFILE="${args[$((i+1))]}"
  fi
done
[[ "$PROFILE" == smoke || "$PROFILE" == full ]] || exit 2
MODE="${REWARD_MODE:-flexible}"
[[ "$MODE" == flexible || "$MODE" == strict ]] || exit 2
RUN_NAME="${RUN_NAME:-grpo3b_lora_${PROFILE}_${MODE}_trial1}"
[[ "$RUN_NAME" =~ ^[A-Za-z0-9_.-]+$ ]] || exit 2
command -v screen >/dev/null || { echo 'screen not installed' >&2;exit 1; }
if screen -ls 2>/dev/null | grep -Fq ".${RUN_NAME} "; then
  echo "Screen session already exists: $RUN_NAME" >&2; exit 1
fi
mkdir -p "$BASE/logs"
LOG="$BASE/logs/${RUN_NAME}.log"
STATUS="$BASE/logs/${RUN_NAME}.exit_code"
if [[ -e "$LOG" || -e "$STATUS" ]]; then
  echo "Existing log/status: $LOG; choose a different RUN_NAME to preserve old results" >&2;exit 1
fi
printf -v CMD '%q ' bash "$ROOT/scripts/train_3b_grpo_lora.sh" "${args[@]}"
printf -v QLOG '%q' "$LOG"
printf -v QSTATUS '%q' "$STATUS"
SCRIPT="${CMD} > ${QLOG} 2>&1; code=\$?; printf '%s\\n' \"\$code\" > ${QSTATUS}; exit \"\$code\""
screen -dmS "$RUN_NAME" bash -lc "$SCRIPT"
sleep 1
if [[ -f "$STATUS" ]]; then
  echo "Exited immediately with status $(cat "$STATUS"); log:" >&2
  tail -n 10 "$LOG" | cut -c1-210 >&2
  exit 1
fi
printf 'Started screen=%s\nLog=%s\nExit code=%s\nCompact progress: python3 %s/scripts/progress.py %s --last 8\n' \
  "$RUN_NAME" "$LOG" "$STATUS" "$ROOT" "$LOG"
