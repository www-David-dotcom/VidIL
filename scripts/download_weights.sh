#!/usr/bin/env bash
# Download all pretrained weights listed in WORKLOAD.md §2 (Pretrained weights).
#
# Total disk: ~25 GB. All weights live under $WEIGHTS_DIR (default ./weights/)
# and are symlinked or referenced by absolute path in configs/*.yaml.
#
# Requires: `hf` CLI  (installed by the project `huggingface_hub` dependency).

set -euo pipefail

WEIGHTS_DIR="${WEIGHTS_DIR:-./weights}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-1}"
HF_NICE="${HF_NICE:-10}"

if command -v hf >/dev/null 2>&1; then
    HF_CMD=(hf)
elif command -v uv >/dev/null 2>&1; then
    HF_CMD=(uv run hf)
else
    echo "ERROR: neither 'hf' nor 'uv' is available on PATH." >&2
    echo "Install uv and run 'uv sync', or install huggingface_hub with the CLI extra." >&2
    exit 127
fi

# Cluster-safe Hugging Face defaults. Large snapshot downloads can otherwise
# spawn many Python workers and stress shared filesystems hard enough to trigger
# kernel soft-lockup watchdog messages on some clusters.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-0}"
export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"
if [[ -n "${SLURM_TMPDIR:-}" ]]; then
    export TMPDIR="${TMPDIR:-$SLURM_TMPDIR}"
    export HF_HOME="${HF_HOME:-$SLURM_TMPDIR/hf-home}"
    export HF_HUB_CACHE="${HF_HUB_CACHE:-$SLURM_TMPDIR/hf-cache}"
fi
mkdir -p "$WEIGHTS_DIR" "${HF_HOME:-$WEIGHTS_DIR/.hf-home}" "${HF_HUB_CACHE:-$WEIGHTS_DIR/.hf-cache}"

hf_download() {
    nice -n "$HF_NICE" "${HF_CMD[@]}" download "$@" --max-workers "$HF_MAX_WORKERS"
}

echo "==> Hugging Face download settings: HF_MAX_WORKERS=$HF_MAX_WORKERS, HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET"
echo "==> Cache: HF_HOME=${HF_HOME:-$WEIGHTS_DIR/.hf-home}, HF_HUB_CACHE=${HF_HUB_CACHE:-$WEIGHTS_DIR/.hf-cache}"

echo "==> [1/9] SD 1.5 base"
hf_download stable-diffusion-v1-5/stable-diffusion-v1-5 \
    --local-dir "$WEIGHTS_DIR/sd15"

echo "==> [2/9] AnimateDiff motion adapter v3"
hf_download guoyww/animatediff-motion-adapter-v1-5-3 \
    --local-dir "$WEIGHTS_DIR/animatediff-v3"

echo "==> [3/9] QR-Code-Monster ControlNet"
hf_download monster-labs/control_v1p_sd15_qrcode_monster \
    --local-dir "$WEIGHTS_DIR/controlnet-qrm-sd15"

echo "==> [4/9] SoftEdge + Depth ControlNets"
hf_download lllyasviel/control_v11p_sd15_softedge \
    --local-dir "$WEIGHTS_DIR/controlnet-softedge-sd15"
hf_download lllyasviel/control_v11f1p_sd15_depth \
    --local-dir "$WEIGHTS_DIR/controlnet-depth-sd15"

echo "==> [5/9] IP-Adapter (h94)"
hf_download h94/IP-Adapter --local-dir "$WEIGHTS_DIR/ip-adapter"
hf_download h94/IP-Adapter-FaceID --local-dir "$WEIGHTS_DIR/ip-adapter-faceid"

echo "==> [6/9] SAM 2 (segmentation, video-aware)"
hf_download facebook/sam2-hiera-base-plus \
    --local-dir "$WEIGHTS_DIR/sam2"

echo "==> [7/9] Grounding DINO"
hf_download IDEA-Research/grounding-dino-base \
    --local-dir "$WEIGHTS_DIR/grounding-dino-base"

echo "==> [8/9] DPT depth"
hf_download intel/dpt-hybrid-midas \
    --local-dir "$WEIGHTS_DIR/dpt-midas"

echo "==> [9/9] Eval encoders (CLIP-L + DINOv2-base)"
hf_download openai/clip-vit-large-patch14 \
    --local-dir "$WEIGHTS_DIR/clip-vit-l"
hf_download facebook/dinov2-base \
    --local-dir "$WEIGHTS_DIR/dinov2-base"

# MediaPipe Face Landmarker (not on HF; pulled from Google CDN)
echo "==> MediaPipe Face Landmarker"
# The MediaPipe task bundle includes face landmarks and blendshape prediction.
# Keep the historical local filename because src/structure/landmarks.py expects it.
curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 \
    -o "$WEIGHTS_DIR/face_landmarker_v2_with_blendshapes.task" \
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
if [[ ! -s "$WEIGHTS_DIR/face_landmarker_v2_with_blendshapes.task" ]] || \
   grep -q "<Error>" "$WEIGHTS_DIR/face_landmarker_v2_with_blendshapes.task"; then
    echo "ERROR: MediaPipe Face Landmarker download produced an invalid task file." >&2
    exit 1
fi

# RAFT (loaded automatically by torchvision; no manual download needed)

echo
echo "Done. Total: $(du -sh "$WEIGHTS_DIR" | cut -f1)"
