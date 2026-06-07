#!/usr/bin/env bash
# Download all pretrained weights listed in WORKLOAD.md §2 (Pretrained weights).
#
# Total disk: ~25 GB. All weights live under $WEIGHTS_DIR (default ./weights/)
# and are symlinked or referenced by absolute path in configs/*.yaml.
#
# Requires: `hf` CLI  (installed via `uv add huggingface_hub[cli]`).

set -euo pipefail

WEIGHTS_DIR="${WEIGHTS_DIR:-./weights}"
mkdir -p "$WEIGHTS_DIR"

echo "==> [1/8] SD 1.5 base"
hf download stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --local-dir "$WEIGHTS_DIR/sd15"

echo "==> [2/8] AnimateDiff motion adapter v3"
hf download guoyww/animatediff-motion-adapter-v1-5-3 \
    --local-dir "$WEIGHTS_DIR/animatediff-v3"

echo "==> [3/8] QR-Code-Monster ControlNet"
hf download monster-labs/control_v1p_sd15_qrcode_monster \
    --local-dir "$WEIGHTS_DIR/controlnet-qrm-sd15"

echo "==> [4/8] SoftEdge + Depth ControlNets"
hf download lllyasviel/control_v11p_sd15_softedge \
    --local-dir "$WEIGHTS_DIR/controlnet-softedge-sd15"
hf download lllyasviel/control_v11f1p_sd15_depth \
    --local-dir "$WEIGHTS_DIR/controlnet-depth-sd15"

echo "==> [5/8] IP-Adapter (h94)"
hf download h94/IP-Adapter --local-dir "$WEIGHTS_DIR/ip-adapter"
hf download h94/IP-Adapter-FaceID --local-dir "$WEIGHTS_DIR/ip-adapter-faceid"

echo "==> [6/9] SAM 2 (segmentation, video-aware)"
hf download facebook/sam2-hiera-base-plus \
    --local-dir "$WEIGHTS_DIR/sam2"

echo "==> [7/9] Grounding DINO"
hf download IDEA-Research/grounding-dino-base \
    --local-dir "$WEIGHTS_DIR/grounding-dino-base"

echo "==> [8/9] DPT depth"
hf download intel/dpt-hybrid-midas \
    --local-dir "$WEIGHTS_DIR/dpt-midas"

echo "==> [9/9] Eval encoders (CLIP-L + DINOv2-base)"
hf download openai/clip-vit-large-patch14 \
    --local-dir "$WEIGHTS_DIR/clip-vit-l"
hf download facebook/dinov2-base \
    --local-dir "$WEIGHTS_DIR/dinov2-base"

# MediaPipe Face Landmarker (not on HF; pulled from Google CDN)
echo "==> MediaPipe Face Landmarker"
curl -L -o "$WEIGHTS_DIR/face_landmarker_v2_with_blendshapes.task" \
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker_v2_with_blendshapes/float16/1/face_landmarker_v2_with_blendshapes.task"

# RAFT (loaded automatically by torchvision; no manual download needed)

echo
echo "Done. Total: $(du -sh "$WEIGHTS_DIR" | cut -f1)"
