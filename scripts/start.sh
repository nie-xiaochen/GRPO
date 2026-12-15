#!/usr/bin/env bash
# Detached run; stdout goes to a complete debug log, concise metrics via progress.py.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
alg=ppo profile=smoke
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
  case "${args[$i]}" in
    --algo) [[ $((i+1)) -lt ${#args[@]} ]] || exit 2; alg="${args[$((i+1))]}";;
    --profile) [[ $((i+1)) -lt ${#args[@]} ]] || exit 2; profile="${args[$((i+1))]}";;
  esac
done
[[ "$alg" == ppo || "$alg" == grpo ]] || exit 2
[[ "$profile" == smoke || "$profile" == full ]] || exit 2
command -v screen >/dev/null || { echo 'screen command is required' >&2;exit 1; }
name="verl_${alg}_${profile}_v2"
if screen -ls | grep -Eq "[0-9]+\.${name}[[:space:]]"; then
  echo "Session $name is already running; refusing duplicate" >&2; exit 1
fi
mkdir -p "$BASE/logs"
log="$BASE/logs/${name}.log"
status="$BASE/logs/${name}.exit_code"
rm -f "$status"
# Run via bash explicitly so ZIP extraction never causes Permission denied.
printf -v cmd '%q ' bash "$ROOT/scripts/train.sh" "$@"
printf -v quoted_log '%q' "$log"
printf -v quoted_status '%q' "$status"
script="${cmd} > ${quoted_log} 2>&1; code=\$?; printf '%s\\n' \"\$code\" > ${quoted_status}; exit \"\$code\""
screen -dmS "$name" bash -lc "$script"
sleep 1
if [[ -f "$status" ]]; then
  echo "Run exited immediately (exit code $(cat "$status")). View: $log" >&2
  tail -n 15 "$log" >&2 || true
  exit 1
fi
printf 'Started screen=%s\nFull log: %s\nCompact progress: python3 %s/scripts/progress.py %s --follow\n' "$name" "$log" "$ROOT" "$log"
