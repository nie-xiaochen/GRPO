#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
VERL_REPO="${VERL_REPO:-${BASE}/verl}"
MODEL_PATH="${MODEL_PATH:-${BASE}/models/Qwen2.5-0.5B-Instruct}"
DATA_DIR="${DATA_DIR:-${BASE}/data_v2}"
command -v nvidia-smi >/dev/null || { echo 'nvidia-smi not found' >&2; exit 1; }
[[ -f "$VERL_REPO/uv.lock" && -f "$VERL_REPO/verl/trainer/main_ppo.py" ]] || { echo 'Missing official veRL v0.9.1 repository' >&2; exit 1; }
[[ -x "$VERL_REPO/.venv/bin/python" ]] || { echo 'Missing veRL .venv; run setup_env.sh --install or reuse the installed env' >&2; exit 1; }
[[ -s "$MODEL_PATH/config.json" ]] || { echo "Model missing: $MODEL_PATH" >&2; exit 1; }
find "$MODEL_PATH" -maxdepth 1 -type f -name '*.safetensors' | grep -q . || { echo 'Model weights (*.safetensors) missing' >&2; exit 1; }
for x in train.parquet val.parquet test.parquet split_manifest.json; do
  [[ -s "$DATA_DIR/$x" ]] || { echo "Missing $DATA_DIR/$x" >&2; exit 1; }
done
python3 - "$BASE" "$MODEL_PATH" "$DATA_DIR" <<'PY'
import json, os, shutil, sys
base, model, data = sys.argv[1:]
manifest=json.load(open(os.path.join(data,'split_manifest.json'),encoding='utf8'))
assert manifest['training_size'] == 6973 and manifest['validation_size']==500 and manifest['test_size']==1319, 'Bad partition sizes'
assert manifest.get('prompt_version')=='gsm8k_a100_v2_short_final', 'Old dataset prompt detected: rebuild data_v2'
free=shutil.disk_usage(base).free/1024**3
profile=os.getenv('VERL_PROFILE','smoke')
saving=int(os.getenv('VERL_SAVE_FREQ','-1'))>0
model_size=os.path.basename(model)
# Checkpoints are very large (observed 0.5B PPO > 12 GiB each); require spare disk.
recommended = (17 if saving else 6) if profile=='smoke' else (40 if '1.5B' in model_size else 26)
required=float(os.getenv('MIN_FREE_GIB', recommended))
print(f'Prepared data OK: train=6973 val=500 test=1319, prompt={manifest["prompt_version"]}')
print(f'Disk free={free:.1f}GiB; required={required:g}GiB; save={saving} (profile={profile})')
if free < required:
    raise SystemExit('Insufficient data-disk space. Preserve old checkpoints; free space or expand disk first.')
mem_max='/sys/fs/cgroup/memory.max'
if os.path.isfile(mem_max):
    value=open(mem_max).read().strip()
    print('Container memory limit:',value)
PY
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
