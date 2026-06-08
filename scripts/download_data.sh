#!/usr/bin/env bash
# Download datasets listed in WORKLOAD.md §2 (Dataset).
#
# All datasets are ungated. Disk use depends on the selected subsets:
# CelebV-HQ videos.tar, HDTF videos.zip, full Places365-256, and LAION metadata.

set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"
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

# Cluster-safe Hugging Face defaults. Serial downloads avoid CPU/file-system
# storms from large snapshot downloads and reduce soft-lockup watchdog noise.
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
mkdir -p "$DATA_DIR/raw" "${HF_HOME:-$DATA_DIR/.hf-home}" "${HF_HUB_CACHE:-$DATA_DIR/.hf-cache}"

hf_download() {
    nice -n "$HF_NICE" "${HF_CMD[@]}" download "$@" --max-workers "$HF_MAX_WORKERS"
}

echo "==> Hugging Face download settings: HF_MAX_WORKERS=$HF_MAX_WORKERS, HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET"
echo "==> Cache: HF_HOME=${HF_HOME:-$DATA_DIR/.hf-home}, HF_HUB_CACHE=${HF_HUB_CACHE:-$DATA_DIR/.hf-cache}"

echo "==> [1/4] CelebV-HQ (face videos, training pool)"
# Current dataset layout has a single root-level videos.tar rather than numbered shards.
hf_download SwayStar123/CelebV-HQ videos.tar --repo-type dataset \
    --local-dir "$DATA_DIR/raw/celebv-hq"

echo "==> [2/4] HDTF (talking-head, eval pool)"
# vinthony/HDTF currently contains only repository metadata. This mirror exposes
# the original HDTF videos as videos.zip without pulling the larger tensor dumps.
hf_download global-optima-research/HDTF videos.zip metadata.csv --repo-type dataset \
    --local-dir "$DATA_DIR/raw/hdtf"

echo "==> [3/4] Places365-256 (scene references)"
hf_download ljnlonoljpiljm/places365-256px --repo-type dataset \
    --local-dir "$DATA_DIR/raw/places365-256"

echo "==> [4/4] LAION Aesthetics v2 (high-aesthetic refs)"
hf_download laion/aesthetics_v2_4.75 --repo-type dataset \
    --local-dir "$DATA_DIR/raw/laion-aes-475"

echo
for required in \
    "$DATA_DIR/raw/celebv-hq/videos.tar" \
    "$DATA_DIR/raw/hdtf/videos.zip" \
    "$DATA_DIR/raw/hdtf/metadata.csv"; do
    if [[ ! -s "$required" ]]; then
        echo "ERROR: expected downloaded file is missing or empty: $required" >&2
        exit 1
    fi
done

echo "Done. Total: $(du -sh "$DATA_DIR/raw" | cut -f1)"
echo
echo "Next: normalize/extract videos into data/source_videos/{train,eval,demo}/ and curate references into data/references/."
echo "Then run python -m scripts.make_eval_pairs to freeze 30 (video,ref) pairs."
