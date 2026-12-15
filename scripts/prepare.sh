#!/usr/bin/env bash
# Rebuild prompts and old split indexes to data_v2 WITHOUT touching data/ or model checkpoints.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
SOURCE="${GSM8K_SOURCE:-/root/autodl-tmp/grpo-qwen3-8b/data}"
NEW_DATA="${DATA_DIR:-$BASE/data_v2}"
OLD_MANIFEST="$BASE/data/split_manifest.json"
if [[ -f "$OLD_MANIFEST" ]]; then
  python3 "$ROOT/src/prepare_gsm8k.py" --source "$SOURCE" --output "$NEW_DATA" --reuse-manifest "$OLD_MANIFEST"
else
  python3 "$ROOT/src/prepare_gsm8k.py" --source "$SOURCE" --output "$NEW_DATA" --seed 42 --val-size 500
fi
