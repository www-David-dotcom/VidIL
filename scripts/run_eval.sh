#!/usr/bin/env bash
# Generate all FIVE evaluation results for a VidIL output, exactly like outputs/eval/demo/:
#   1-4. montage.mp4, metrics.png, per_frame.csv, summary.json   (src.illusion.evaluate, .venv)
#   5.   vqa.json                                                 (src.illusion.vqa_realness, .venv-vlm)
#
# The two tools live in separate venvs (the open-VQA model needs transformers>=4.49, which conflicts
# with the generator/eval stack), so this wraps both into one command.
#
# Usage: bash scripts/run_eval.sh [GENERATED] [SOURCE] [SUBJECT] [OUT_DIR] [GPU]
#   bash scripts/run_eval.sh                                   # eval the demo -> outputs/eval/demo
#   bash scripts/run_eval.sh outputs/my.mp4 demo/cxk_basketball.mp4 "a dog" outputs/eval/my 6
set -euo pipefail
cd "$(dirname "$0")/.."

GENERATED="${1:-outputs/cxk_dog_holistic_ip_18s.mp4}"
SOURCE="${2:-demo/cxk_basketball.mp4}"
SUBJECT="${3:-a dog}"
OUT_DIR="${4:-outputs/eval/demo}"
GPU="${5:-}"
GPU_ARG=()
[ -n "$GPU" ] && GPU_ARG=(--gpu "$GPU")

echo "== GPU check (gpustat) =="
gpustat || nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv

mkdir -p "$OUT_DIR"

echo "== [1/2] every-frame metrics -> montage.mp4, metrics.png, per_frame.csv, summary.json =="
.venv/bin/python -m src.illusion.evaluate \
  --generated "$GENERATED" \
  --source    "$SOURCE" \
  --subject   "$SUBJECT" \
  --out-dir   "$OUT_DIR" \
  "${GPU_ARG[@]}"

echo "== [2/2] open-VQA itemness (.venv-vlm) -> vqa.json =="
.venv-vlm/bin/python -m src.illusion.vqa_realness \
  --video    "$GENERATED" \
  --subject  "$SUBJECT" \
  --n-frames 16 \
  --out      "$OUT_DIR/vqa.json" \
  "${GPU_ARG[@]}"

echo
echo "Done. Five results in $OUT_DIR/:"
ls -1 "$OUT_DIR"/montage.mp4 "$OUT_DIR"/metrics.png "$OUT_DIR"/per_frame.csv \
      "$OUT_DIR"/summary.json "$OUT_DIR"/vqa.json
