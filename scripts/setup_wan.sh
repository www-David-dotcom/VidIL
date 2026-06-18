#!/usr/bin/env bash
# Set up an ISOLATED venv for the Wan2.1-VACE video generator.
#
# Wan-VACE needs diffusers>=0.33 (WanVACEPipeline) + transformers>=4.49, which conflict
# with the AnimateDiff illusion venv pinned to diffusers 0.30.3 / transformers 4.46.3.
# So Wan lives in its own venv (.venv-wan). The illusion control signal (silhouette.py
# render_control, mid-gray luminance field) is model-agnostic and is fed to VACE as the
# grayscale control video.
#
#   bash scripts/setup_wan.sh        # create .venv-wan + install + download Wan-VACE-1.3B
set -euo pipefail
cd "$(dirname "$0")/.."

WAN_VENV="${WAN_VENV:-.venv-wan}"
WAN_MODEL="${WAN_MODEL:-Wan-AI/Wan2.1-VACE-1.3B-diffusers}"
WAN_DIR="${WAN_DIR:-weights/wan-vace-1.3b}"

export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER=0
export TOKENIZERS_PARALLELISM=false

echo "==> creating $WAN_VENV (python 3.11)"
uv venv "$WAN_VENV" --python 3.11

echo "==> installing torch (cu121, matches driver 535.x) into $WAN_VENV"
# Pin a CUDA 12.1 build: the node driver is 535.x (CUDA 12.2 max). The default PyPI torch
# now ships CUDA 13 wheels, which fail at runtime ("driver too old") on this node.
uv pip install --python "$WAN_VENV/bin/python" \
    --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.5.1 torchvision==0.20.1

echo "==> installing diffusers>=0.33 + transformers>=4.49 into $WAN_VENV"
uv pip install --python "$WAN_VENV/bin/python" \
    "diffusers>=0.33" "transformers>=4.49,<5" accelerate safetensors \
    ftfy imageio "imageio-ffmpeg" pillow numpy opencv-python-headless

echo "==> downloading Wan-VACE weights: $WAN_MODEL -> $WAN_DIR"
"$WAN_VENV/bin/python" - "$WAN_MODEL" "$WAN_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
mid, out = sys.argv[1], sys.argv[2]
p = snapshot_download(mid, local_dir=out)
print("Wan-VACE weights at:", p)
PY

echo "==> verifying WanVACEPipeline import"
"$WAN_VENV/bin/python" -c "
import diffusers, transformers, torch
from diffusers import WanVACEPipeline, AutoencoderKLWan
print('diffusers', diffusers.__version__, 'transformers', transformers.__version__, 'torch', torch.__version__)
print('WanVACEPipeline OK')
"
echo "Done. Wan venv ready at $WAN_VENV"
