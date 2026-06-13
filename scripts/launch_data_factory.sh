#!/usr/bin/env bash
# Data factory — see WORKLOAD.md §3.1 step 6.
#
# No SLURM. Run a single shard directly (set SHARD_INDEX / TOTAL_SHARDS), or
# launch many shards in parallel via your cluster's job submitter — one job per
# SHARD_INDEX. Example for one shard:
#     SHARD_INDEX=0 TOTAL_SHARDS=48 bash scripts/launch_data_factory.sh

set -euo pipefail

SHARD_INDEX="${SHARD_INDEX:-0}"
TOTAL_SHARDS="${TOTAL_SHARDS:-48}"
OUTPUT_DIR="${OUTPUT_DIR:-data/training_triplets}"
CONFIG="${CONFIG:-configs/teacher.yaml}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

uv run python -m src.teacher.data_factory \
    --shard-index "$SHARD_INDEX" \
    --total-shards "$TOTAL_SHARDS" \
    --output-dir "$OUTPUT_DIR" \
    --config "$CONFIG"
