#!/usr/bin/env bash
# Download datasets listed in WORKLOAD.md §2 (Dataset).
#
# Source videos: UCF101 (human action) + DAVIS (animal/object/scene) are fetched
# here; AIST++ (dance) prints a manual instruction (bespoke downloader). Plus
# reference images (Places365-256, LAION aesthetics). General sources are
# best-effort and tolerant of failure; references are required. Opt out of the
# general video sources with WITH_GENERAL_SOURCES=0.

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
mkdir -p "$DATA_DIR/raw" "${HF_HOME:-$DATA_DIR/.hf-home}" "${HF_HUB_CACHE:-$DATA_DIR/.hf-cache}"

hf_download() {
    nice -n "$HF_NICE" "${HF_CMD[@]}" download "$@" --max-workers "$HF_MAX_WORKERS"
}

echo "==> Hugging Face download settings: HF_MAX_WORKERS=$HF_MAX_WORKERS, HF_HUB_DISABLE_XET=$HF_HUB_DISABLE_XET"
echo "==> Cache: HF_HOME=${HF_HOME:-$DATA_DIR/.hf-home}, HF_HUB_CACHE=${HF_HUB_CACHE:-$DATA_DIR/.hf-cache}"

# ---------------------------------------------------------------------------
# General source families (WORKLOAD.md §2) — the hidden-subject pivot.
# Best-effort and tolerant: each block warns instead of aborting, and sources
# needing registration/API keys create the target dir + print instructions.
# normalize_data ingests data/raw/<source>/ (video trees) plus frame-folder
# datasets (DAVIS). Opt out with WITH_GENERAL_SOURCES=0.
# ---------------------------------------------------------------------------
WITH_GENERAL_SOURCES="${WITH_GENERAL_SOURCES:-1}"
warn() { echo "WARN: $*" >&2; }

if [[ "$WITH_GENERAL_SOURCES" == "1" ]]; then
    echo "==> [general] DAVIS 2017 (animal/object/scene; frame folders) -> data/raw/davis"
    DAVIS_URL="https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip"
    if [[ -d "$DATA_DIR/raw/davis/JPEGImages" ]]; then
        echo "    DAVIS already present, skipping."
    else
        mkdir -p "$DATA_DIR/raw/davis"
        if curl -fsSL "$DAVIS_URL" -o "$DATA_DIR/raw/davis/davis.zip"; then
            ( cd "$DATA_DIR/raw/davis" && unzip -q -o davis.zip && rm -f davis.zip ) \
                || warn "DAVIS unzip failed; extract manually into $DATA_DIR/raw/davis/"
        else
            warn "DAVIS download failed ($DAVIS_URL); fetch manually into $DATA_DIR/raw/davis/"
        fi
    fi

    echo "==> [general] UCF101 subset (human action; videos) -> data/raw/ucf101"
    hf_download sayakpaul/ucf101-subset --repo-type dataset \
        --local-dir "$DATA_DIR/raw/ucf101" \
        || warn "UCF101 subset HF download failed; place .avi/.mp4 under $DATA_DIR/raw/ucf101/"

    # Sources needing registration / API keys / large bespoke downloaders:
    # create the target dir and print instructions rather than guessing a URL.
    while IFS='|' read -r name msg; do
        [[ -z "$name" ]] && continue
        mkdir -p "$DATA_DIR/raw/$name"
        echo "    NOTE: $msg $DATA_DIR/raw/$name/"
    done <<'EOF'
aist|AIST++ dance (human action). Fetch from google.github.io/aistplusplus_dataset; place .mp4 clips under
EOF
fi

# ---------------------------------------------------------------------------
# Reference images (required — every output needs a reference domain).
# ---------------------------------------------------------------------------
echo "==> [refs] Places365-256 (scene references)"
hf_download ljnlonoljpiljm/places365-256px --repo-type dataset \
    --local-dir "$DATA_DIR/raw/places365-256"

echo "==> [refs] LAION Aesthetics v2 (high-aesthetic refs)"
hf_download laion/aesthetics_v2_4.75 --repo-type dataset \
    --local-dir "$DATA_DIR/raw/laion-aes-475"

echo
echo "Done. Total: $(du -sh "$DATA_DIR/raw" | cut -f1)"
echo
echo "Next: uv run python -m scripts.normalize_data --data-root \"$DATA_DIR\""
echo "Then: uv run python -m scripts.make_eval_pairs --freeze   # general v2 eval set"
