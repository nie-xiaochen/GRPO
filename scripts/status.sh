#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
echo '===== veRL v2 Screen ====='
screen -ls 2>/dev/null || true
echo '===== Disk ====='
df -h "$BASE"
echo '===== A100 ====='
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader || true
for file in "$BASE"/logs/verl_*_v2.log; do
  [[ -f "$file" ]] || continue
  echo "===== $file ====="
  if [[ -f "${file%.log}.exit_code" ]]; then
    echo "exit code: $(cat "${file%.log}.exit_code")"
  else
    echo 'exit code not written (still running or externally terminated)'
  fi
  python3 "$ROOT/scripts/progress.py" "$file" --last 5
done
