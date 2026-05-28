#!/usr/bin/env bash
# Distributed data factory — see WORKLOAD.md §3.1 step 6.
#
# Run on the cluster as:
#     sbatch scripts/launch_data_factory.sh
#
# This produces ~60K training triplets across 48 GPUs in ~24 h wall time.

#SBATCH --job-name=data_factory
#SBATCH --array=0-47
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=logs/data_factory_%A_%a.log
#SBATCH --error=logs/data_factory_%A_%a.err

set -euo pipefail
mkdir -p logs

# Activate the uv-managed environment
source .venv/bin/activate

# Each array task gets a shard slice of the Cartesian product.
uv run python -m src.teacher.data_factory \
    --shard-index $SLURM_ARRAY_TASK_ID \
    --total-shards 48 \
    --output-dir data/training_triplets \
    --config configs/teacher.yaml
