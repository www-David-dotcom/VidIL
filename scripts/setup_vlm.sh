#!/usr/bin/env bash
# Set up an ISOLATED venv for the open-VQA realness gate (src/illusion/vqa_realness.py).
#
# The VLM (Qwen2.5-VL) needs transformers>=4.49, which conflicts with the generator's
# pinned transformers==4.46.3 (diffusers 0.30.3 API). So it lives in its own venv and is
# invoked as a subprocess that writes a JSON; it never co-imports with the generator.
#
#   bash scripts/setup_vlm.sh         # create .venv-vlm + install + download weights
set -euo pipefail
cd "$(dirname "$0")/.."

VLM_VENV="${VLM_VENV:-.venv-vlm}"
VLM_MODEL="${VLM_MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}"

export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"  # faster single-connection download
export TOKENIZERS_PARALLELISM=false

echo "==> creating $VLM_VENV (python 3.11)"
uv venv "$VLM_VENV" --python 3.11

echo "==> installing torch (cu121, matches driver 535.x) into $VLM_VENV"
# cu121 build: node driver is 535.x; default PyPI torch ships CUDA 13 wheels that fail here.
uv pip install --python "$VLM_VENV/bin/python" \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1 torchvision==0.20.1

echo "==> installing transformers>=4.49 + qwen-vl-utils + hf_transfer into $VLM_VENV"
uv pip install --python "$VLM_VENV/bin/python" \
    "transformers>=4.49,<5" accelerate safetensors hf_transfer \
    "qwen-vl-utils[decord]" pillow numpy

echo "==> downloading VLM weights: $VLM_MODEL"
"$VLM_VENV/bin/python" - "$VLM_MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
mid = sys.argv[1]
p = snapshot_download(mid)
print("VLM weights at:", p)
PY

echo "==> verifying import"
"$VLM_VENV/bin/python" -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__)"
echo "Done. VLM venv ready at $VLM_VENV"
