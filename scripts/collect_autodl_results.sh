#!/usr/bin/env bash
# Copy REAL outputs from the same AutoDL machine into this portable project.
# Non-destructive: never delete training artifacts or copy the 14GB FSDP checkpoint.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
DEST="${1:-$ROOT/results/autodl_actual}"
if [[ -e "$DEST" ]]; then
  echo "Destination already exists, refusing to overwrite: $DEST" >&2
  exit 1
fi
mkdir -p "$DEST/logs" "$DEST/adapters" "$DEST/data"
copy_required() {
  local from="$1" to="$2"
  if [[ ! -f "$from" ]]; then
    echo "Missing required file: $from" >&2
    exit 1
  fi
  cp -p -- "$from" "$to"
}
copy_required "$BASE/logs/base_3b_v3_val200_512.jsonl" "$DEST/logs/"
copy_required "$BASE/logs/grpo3b_strict_100step_val200_512.jsonl" "$DEST/logs/"
copy_required "$BASE/logs/grpo3b_lora_full_strict_100step_v1.log" "$DEST/logs/"
copy_required "$BASE/logs/grpo3b_lora_full_strict_100step_v1.exit_code" "$DEST/logs/"
copy_required "$BASE/data_v3_strict/split_manifest.json" "$DEST/data/"
for f in "$BASE/logs/base_3b_v3_val200_512.summary.json" \
         "$BASE/logs/grpo3b_strict_100step_val200_512.summary.json"; do
  [[ ! -f "$f" ]] || cp -p -- "$f" "$DEST/logs/"
done
ADAPTER="$BASE/adapters/grpo3b_lora_strict_100step"
for f in adapter_config.json adapter_model.safetensors; do
  copy_required "$ADAPTER/$f" "$DEST/adapters/"
done
[[ ! -f "$ADAPTER/export_info.json" ]] || cp -p -- "$ADAPTER/export_info.json" "$DEST/adapters/"
(
 cd "$DEST"
 find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
)
echo "Collected REAL AutoDL results at: $DEST"
du -sh "$DEST"
