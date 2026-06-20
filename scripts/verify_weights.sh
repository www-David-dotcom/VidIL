#!/usr/bin/env bash
# Check the four weight folders the training-free pipeline needs.
set -euo pipefail
cd "$(dirname "$0")/.."

# Required for the AnimateDiff illusion demo + every-frame eval (main .venv).
need=(
  "weights/sd15/model_index.json"
  "weights/animatediff-v3"
  "weights/controlnet-qrm-sd15/config.json"
  "weights/sam2/sam2_hiera_base_plus.pt"
  "weights/ip-adapter/models/ip-adapter_sd15.safetensors"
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

# Optional: open-VQA realness gate (Qwen2.5-VL in an isolated venv; informational, not fatal).
echo "--- optional: open-VQA realness gate (Qwen2.5-VL, separate venv) ---"
for p in ".venv-vlm/bin/python"; do
  if [ -e "$p" ]; then echo "  ok    $p"; else echo "  todo  $p  (scripts/setup_vlm.sh)"; fi
done

# Optional: 2nd depth ControlNet (off by default; only if generate.use_depth=true).
for p in "weights/controlnet-depth-sd15/config.json" "weights/dpt-midas"; do
  if [ -e "$p" ]; then echo "  ok    $p (optional, depth control)"; fi
done

if [ "$ok" -eq 1 ]; then
  echo "All required weights present."
else
  echo "Missing weights — see scripts/download_weights.sh" >&2
  exit 1
fi
