#!/usr/bin/env bash
# veRL 0.9.1 installs without unavailable flash-attn wheel; do not run uv run later.
set -euo pipefail
BASE="${DATA_ROOT:-/root/autodl-tmp/verl-a100}"
REPO="${VERL_REPO:-$BASE/verl}"
MODE="${1:---check}"
[[ "$MODE" == --check || "$MODE" == --install ]] || { echo 'usage: bash scripts/setup_env.sh [--check|--install]' >&2;exit 2; }
[[ -f "$REPO/uv.lock" ]] || { echo "Missing veRL source: $REPO/uv.lock" >&2;exit 1; }
if [[ "$MODE" == --install ]]; then
  python3 -m venv "$BASE/uv-bootstrap"
  "$BASE/uv-bootstrap/bin/python" -m pip install uv -i https://mirrors.aliyun.com/pypi/simple
  export PATH="$BASE/uv-bootstrap/bin:$PATH"
  export UV_CACHE_DIR="$BASE/cache/uv" HF_HOME="$BASE/cache/huggingface" TMPDIR="$BASE/tmp"
  export UV_PYTHON_DOWNLOADS=never UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
  mkdir -p "$UV_CACHE_DIR" "$HF_HOME" "$TMPDIR"
  (cd "$REPO" && uv sync --frozen --all-packages --extra vllm --extra fsdp --no-install-package flash-attn)
fi
"$REPO/.venv/bin/python" - <<'PY'
import importlib.metadata as md
import torch, ray, vllm, verl
print('veRL',md.version('verl'),'torch',torch.__version__,'vLLM',vllm.__version__,'Ray',ray.__version__)
print('CUDA',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
assert md.version('verl') == '0.9.1', 'Requires veRL 0.9.1; review version changes'
assert torch.cuda.is_available(), 'CUDA unavailable'
PY
