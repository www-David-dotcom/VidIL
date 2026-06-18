#!/usr/bin/env bash
# Check the four weight folders the training-free pipeline needs.
set -euo pipefail
cd "$(dirname "$0")/.."

# Required for the AnimateDiff illusion baseline + every-frame eval (main .venv).
need=(
  "weights/sd15/model_index.json"
  "weights/animatediff-v3"
  "weights/controlnet-qrm-sd15/config.json"
  "weights/sam2/sam2_hiera_base_plus.pt"
  "weights/dinov2-base"
  "weights/clip-vit-l"
)

ok=1
for p in "${need[@]}"; do
  if [ -e "$p" ]; then
    echo "  ok    $p"
  else
    echo "  MISS  $p"
    ok=0
  fi
done

# Iteration-4 video/VLM stack (isolated venvs; informational, not fatal).
echo "--- iteration-4 (Wan-VACE video model + Qwen2.5-VL, separate venvs) ---"
for p in "weights/wan-vace-1.3b" ".venv-wan/bin/python" ".venv-vlm/bin/python"; do
  if [ -e "$p" ]; then echo "  ok    $p"; else echo "  todo  $p  (scripts/setup_wan.sh / setup_vlm.sh)"; fi
done

if [ "$ok" -eq 1 ]; then
  echo "All required weights present."
else
  echo "Missing weights — see scripts/download_weights.sh" >&2
  exit 1
fi
