#!/usr/bin/env bash
# Download the pretrained weights the VidIl demo + evaluation need.
#
# Total disk: ~15 GB. All weights live under $WEIGHTS_DIR (default ./weights/)
# and are referenced by path from src/illusion/*.py.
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

echo "==> [4/7] IP-Adapter (h94) — identity/scene anchor for the holistic_ip demo"
hf_download h94/IP-Adapter --local-dir "$WEIGHTS_DIR/ip-adapter"

echo "==> [5/7] SAM 2 (segmentation, video-aware)"
hf_download facebook/sam2-hiera-base-plus \
    --local-dir "$WEIGHTS_DIR/sam2"

echo "==> [6/7] Eval encoders (CLIP-L + DINOv2-base)"
hf_download openai/clip-vit-large-patch14 \
    --local-dir "$WEIGHTS_DIR/clip-vit-l"
hf_download facebook/dinov2-base \
    --local-dir "$WEIGHTS_DIR/dinov2-base"

echo "==> [7/7] OPTIONAL: depth ControlNet + DPT (only if generate.use_depth=true; off by default)"
hf_download lllyasviel/control_v11f1p_sd15_depth \
    --local-dir "$WEIGHTS_DIR/controlnet-depth-sd15"
hf_download intel/dpt-hybrid-midas \
    --local-dir "$WEIGHTS_DIR/dpt-midas"

# RAFT (loaded automatically by torchvision; no manual download needed).
# X-CLIP + VideoMAE eval gates auto-download from the HF hub on first use.

echo
echo "Done. Total: $(du -sh "$WEIGHTS_DIR" | cut -f1)"
