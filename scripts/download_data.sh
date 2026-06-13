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
    if [[ -d "$DATA_DIR/raw/davis/DAVIS" ]]; then
        echo "    DAVIS already present at $DATA_DIR/raw/davis/DAVIS, skipping download."
    else
        mkdir -p "$DATA_DIR/raw/davis"
        echo "    Downloading DAVIS archive with curl progress..."
        if curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 \
            --progress-bar \
            "$DAVIS_URL" \
            -o "$DATA_DIR/raw/davis/davis.zip"; then
            echo
            echo "    Downloaded: $(du -h "$DATA_DIR/raw/davis/davis.zip" | cut -f1)"
            echo "    Extracting DAVIS archive..."
            ( cd "$DATA_DIR/raw/davis" && unzip -o davis.zip && rm -f davis.zip ) \
                || warn "DAVIS unzip failed; extract manually into $DATA_DIR/raw/davis/"
            echo "    DAVIS ready: $(du -sh "$DATA_DIR/raw/davis" | cut -f1)"
        else
            warn "DAVIS download failed ($DAVIS_URL); fetch manually into $DATA_DIR/raw/davis/"
        fi
    fi

    echo "==> [general] UCF101 subset (human action; videos) -> data/raw/ucf101"
    if find "$DATA_DIR/raw/ucf101/UCF101_subset" -type f \( -name '*.avi' -o -name '*.mp4' \) -print -quit 2>/dev/null | grep -q .; then
        echo "    UCF101 subset archive already extracted, skipping."
    else
        hf_download sayakpaul/ucf101-subset --repo-type dataset \
            --local-dir "$DATA_DIR/raw/ucf101" \
            || warn "UCF101 subset HF download failed; place .avi/.mp4 under $DATA_DIR/raw/ucf101/"
        if [[ -s "$DATA_DIR/raw/ucf101/UCF101_subset.tar.gz" ]]; then
            echo "    Extracting UCF101_subset.tar.gz..."
            # The upstream file is named .tar.gz but is a plain tar archive.
            tar -xf "$DATA_DIR/raw/ucf101/UCF101_subset.tar.gz" -C "$DATA_DIR/raw/ucf101" \
                || warn "UCF101 subset extraction failed; extract $DATA_DIR/raw/ucf101/UCF101_subset.tar.gz manually"
        fi
        echo "    UCF101 videos found: $(find "$DATA_DIR/raw/ucf101" -type f \( -name '*.avi' -o -name '*.mp4' \) | wc -l)"
    fi

    echo "==> [general] AIST++ dance (human action; videos) -> data/raw/aist"
    if find "$DATA_DIR/raw/aist" -type f -name '*.mp4' -print -quit 2>/dev/null | grep -q .; then
        echo "    AIST++ videos already present, skipping."
    else
        mkdir -p "$DATA_DIR/raw/aist"
        AIST_QUALITY="${AIST_QUALITY:-2M}"
        AIST_MAX_VIDEOS="${AIST_MAX_VIDEOS:-200}"
        AIST_TERMS_URL="https://aistdancedb.ongaaccel.jp/terms_of_use/"
        AIST_URL_LIST="$DATA_DIR/raw/aist/refined_${AIST_QUALITY}_all_video_url.csv"
        AIST_LIST_URL="https://aistdancedb.ongaaccel.jp/data/video_refined/${AIST_QUALITY}/refined_${AIST_QUALITY}_all_video_url.csv"
        echo "    AIST++ videos are distributed by the AIST Dance Video Database. Terms: $AIST_TERMS_URL"
        echo "    Downloading URL list: $AIST_LIST_URL"
        if curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 \
            --progress-bar \
            "$AIST_LIST_URL" \
            -o "$AIST_URL_LIST"; then
            total_urls=$(grep -c '^https://' "$AIST_URL_LIST" || true)
            if [[ "$AIST_MAX_VIDEOS" == "0" || "$AIST_MAX_VIDEOS" == "all" ]]; then
                selected_urls="$total_urls"
            else
                selected_urls="$AIST_MAX_VIDEOS"
            fi
            echo
            echo "    Downloading ${selected_urls}/${total_urls} AIST++ ${AIST_QUALITY} videos..."
            count=0
            while IFS= read -r url; do
                [[ -z "$url" ]] && continue
                [[ "$url" != https://* ]] && continue
                if [[ "$AIST_MAX_VIDEOS" != "0" && "$AIST_MAX_VIDEOS" != "all" && "$count" -ge "$AIST_MAX_VIDEOS" ]]; then
                    break
                fi
                filename="${url##*/}"
                out="$DATA_DIR/raw/aist/$filename"
                count=$((count + 1))
                if [[ -s "$out" ]]; then
                    printf '    [%d/%s] %s already present\n' "$count" "$selected_urls" "$filename"
                    continue
                fi
                printf '    [%d/%s] %s\n' "$count" "$selected_urls" "$filename"
                curl -fL --retry 5 --retry-delay 5 --connect-timeout 30 \
                    --progress-bar \
                    "$url" \
                    -o "$out" \
                    || { rm -f "$out"; warn "AIST++ video download failed: $url"; }
            done < "$AIST_URL_LIST"
            echo "    AIST++ videos found: $(find "$DATA_DIR/raw/aist" -type f -name '*.mp4' | wc -l)"
        else
            warn "AIST++ URL list download failed; fetch videos manually into $DATA_DIR/raw/aist/"
        fi
    fi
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
