#!/usr/bin/env bash
# Student training — see WORKLOAD.md §3.2 step 3.
#
# 8 GPUs per training run. Submit up to 5 in parallel for hyperparam search:
#     for cfg in configs/student_*.yaml; do
#         sbatch scripts/launch_student_train.sh "$cfg"
#     done

#SBATCH --job-name=student_train
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=48:00:00
#SBATCH --output=logs/student_train_%j.log
#SBATCH --error=logs/student_train_%j.err

set -euo pipefail
mkdir -p logs

source .venv/bin/activate

CONFIG="${1:-configs/student.yaml}"

uv run accelerate launch \
    --num_processes 8 \
    --multi_gpu \
    --mixed_precision bf16 \
    -m src.student.train \
    --config "$CONFIG"
