#!/usr/bin/env bash
# Install heavy/source dependencies that are not resolved from PyPI by uv sync.

set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv is required. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 127
fi

echo "==> Installing SAM2 from facebookresearch/sam2"
uv pip install 'git+https://github.com/facebookresearch/sam2.git'

echo
uv run python - <<'PY'
from sam2.build_sam import build_sam2_video_predictor
print('SAM2 import OK:', build_sam2_video_predictor)
PY

echo "Done."
