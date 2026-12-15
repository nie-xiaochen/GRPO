#!/usr/bin/env bash
# Usage: bash scripts/merge_actor.sh /abs/path/global_step_X/actor /abs/path/output_hf
set -euo pipefail
[[ $# == 2 ]] || { echo 'usage: bash scripts/merge_actor.sh /path/global_step_N/actor /path/export_hf' >&2; exit 2; }
CHECKPOINT="$1"; TARGET="$2"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
REPO="${VERL_REPO:-$BASE/verl}"
[[ -s "$CHECKPOINT/model_world_size_1_rank_0.pt" ]] || { echo 'Expected single-rank actor FSDP checkpoint' >&2; exit 1; }
if [[ -e "$TARGET" ]]; then
  echo "Destination already exists: $TARGET; choose a new directory" >&2;exit 1
fi
# A merged 0.5B model occupies ~1GiB; avoid running out of disk on 50GB volume.
python3 - "$TARGET" <<'PY'
import shutil, sys
from pathlib import Path
p=Path(sys.argv[1]).parent
p.mkdir(parents=True,exist_ok=True)
free=shutil.disk_usage(p).free/2**30
print(f'Available merge disk space: {free:.1f}GiB')
assert free>=3, 'Not enough space to merge without risking the volume'
PY
cd "$REPO"
"$REPO/.venv/bin/python" -m verl.model_merger merge --backend fsdp --local_dir "$CHECKPOINT" --target_dir "$TARGET"
[[ -s "$TARGET/config.json" ]] || { echo 'Merge did not create a valid config.json' >&2;exit 1; }
echo "HF actor exported: $TARGET"
