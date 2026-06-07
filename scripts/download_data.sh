#!/usr/bin/env bash
# Download datasets listed in WORKLOAD.md §2 (Dataset).
#
# All datasets are ungated. Total disk: ~50 GB (mostly CelebV-HQ).

set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
HF_MAX_WORKERS="${HF_MAX_WORKERS:-1}"
HF_NICE="${HF_NICE:-10}"

# Cluster-safe Hugging Face defaults. Serial downloads avoid CPU/file-system
# storms from large snapshot downloads and reduce soft-lockup watchdog noise.
export HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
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
mkdir -p "$DATA_DIR/raw" "${HF_HOME:-$DATA_DIR/.hf-home}" "${HF_HUB_CACHE:-$DATA_DIR/.hf-cache}"

hf_download() {
    nice -n "$HF_NICE" hf download "$@" --max-workers "$HF_MAX_WORKERS"
}

echo "==> Hugging Face download settings: HF_MAX_WORKERS=$HF_MAX_WORKERS, HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET"
echo "==> Cache: HF_HOME=${HF_HOME:-$DATA_DIR/.hf-home}, HF_HUB_CACHE=${HF_HUB_CACHE:-$DATA_DIR/.hf-cache}"

echo "==> [1/4] CelebV-HQ (face videos, training pool)"
hf_download SwayStar123/CelebV-HQ --repo-type dataset \
    --local-dir "$DATA_DIR/raw/celebv-hq" \
    --include "0000[0-9]*.tar"    # first 10 shards = ~3.5K clips

echo "==> [2/4] HDTF (talking-head, eval pool)"
hf_download vinthony/HDTF --repo-type dataset \
    --local-dir "$DATA_DIR/raw/hdtf"

echo "==> [3/4] Places365-256 (scene references)"
hf_download ljnlonoljpiljm/places365-256px --repo-type dataset \
    --local-dir "$DATA_DIR/raw/places365-256"

echo "==> [4/4] LAION Aesthetics v2 (high-aesthetic refs)"
hf_download laion/aesthetics_v2_4.75 --repo-type dataset \
    --local-dir "$DATA_DIR/raw/laion-aes-475"

echo
echo "Done. Total: $(du -sh "$DATA_DIR/raw" | cut -f1)"
echo
echo "Next: run python -m scripts.make_eval_pairs to freeze 30 (video,ref) pairs."
