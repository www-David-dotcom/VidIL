#!/usr/bin/env bash
# Student training — see WORKLOAD.md §3.2 step 3.
#
# No SLURM. Run inside an N-GPU allocation (set NUM_GPUS). For hyperparameter
# search, launch this several times with different configs via your cluster's
# job submitter. Example:
#     NUM_GPUS=8 CONFIG=configs/student.yaml bash scripts/launch_student_train.sh

set -euo pipefail

NUM_GPUS="${NUM_GPUS:-8}"
CONFIG="${CONFIG:-${1:-configs/student.yaml}}"

uv run accelerate launch \
    --num_processes "$NUM_GPUS" \
    --multi_gpu \
    --mixed_precision bf16 \
    -m src.student.train \
    --config "$CONFIG"
