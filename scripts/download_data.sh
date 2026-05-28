#!/usr/bin/env bash
# Download datasets listed in WORKLOAD.md §2 (Dataset).
#
# All datasets are ungated. Total disk: ~50 GB (mostly CelebV-HQ).

set -euo pipefail

DATA_DIR="${DATA_DIR:-./data}"

echo "==> [1/4] CelebV-HQ (face videos, training pool)"
hf download SwayStar123/CelebV-HQ --repo-type dataset \
    --local-dir "$DATA_DIR/raw/celebv-hq" \
    --include "0000[0-9]*.tar"    # first 10 shards = ~3.5K clips

echo "==> [2/4] HDTF (talking-head, eval pool)"
hf download vinthony/HDTF --repo-type dataset \
    --local-dir "$DATA_DIR/raw/hdtf"

echo "==> [3/4] Places365-256 (scene references)"
hf download ljnlonoljpiljm/places365-256px --repo-type dataset \
    --local-dir "$DATA_DIR/raw/places365-256"

echo "==> [4/4] LAION Aesthetics v2 (high-aesthetic refs)"
hf download laion/aesthetics_v2_4.75 --repo-type dataset \
    --local-dir "$DATA_DIR/raw/laion-aes-475"

echo
echo "Done. Total: $(du -sh "$DATA_DIR/raw" | cut -f1)"
echo
echo "Next: run python -m scripts.make_eval_pairs to freeze 30 (video,ref) pairs."
