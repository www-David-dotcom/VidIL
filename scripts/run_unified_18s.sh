#!/usr/bin/env bash
# Full unified 18s pipeline (the recipe from WORKLOG entry 7, scaled with high chunk overlap
# for cross-chunk background coherence). gpustat-gate before running.
#
#   bash scripts/run_unified_18s.sh <GPU> <OVERLAP>
set -euo pipefail
cd "$(dirname "$0")/.."
GPU="${1:-1}"; OVERLAP="${2:-40}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PROMPT="a black and white border collie dog running and playing on a grassy field, blue sky, photorealistic, detailed fur, sharp focus"
QRM="outputs/cxk_dog_final_tau0.6.mp4"   # the strong QR-Monster illusion
WAN=".venv-wan/bin/python"; PY=".venv/bin/python"

echo "== [1/5] V2V-clean the full QR-Monster illusion =="
$PY - <<PY
import imageio.v2 as imageio, os, cv2, numpy as np
from src.illusion.video_io import read_source
clip=read_source("$QRM", working_fps=12.0, working_long_side=512)
os.makedirs("outputs/control/qrm_color_full", exist_ok=True)
for i,f in enumerate(clip.frames): cv2.imwrite(f"outputs/control/qrm_color_full/ctrl_{i:05d}.png", cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
print("wrote", len(clip.frames), "color frames")
PY
$WAN src/illusion/generate_wan_v2v.py --frames-dir outputs/control/qrm_color_full \
  --out outputs/_clean_full.mp4 --prompt "$PROMPT" --strength 0.25 --steps 30 --chunk 81 --fps 12 --gpu "$GPU"

echo "== [2/5] SAM dog-mask -> dog-aligned grayscale control =="
$PY - <<PY
import imageio.v2 as imageio, os, shutil, json, cv2, numpy as np
from src.illusion.video_io import read_source
from src.illusion.silhouette import SilhouetteParams, propagate_masks
clip=read_source("outputs/_clean_full.mp4", working_fps=12.0, working_long_side=512)
masks=propagate_masks(clip.frames, SilhouetteParams(), device="cuda")
out="outputs/control/dog_aligned_full"; os.makedirs(out, exist_ok=True)
for i,f in enumerate(clip.frames):
    g=cv2.cvtColor(f,cv2.COLOR_RGB2GRAY).astype(np.float32)
    a=cv2.GaussianBlur(masks[i].astype(np.float32),(0,0),sigmaX=3,sigmaY=3)
    canvas=128.0*(1-a)+g*a
    cv2.imwrite(os.path.join(out,f"ctrl_{i:05d}.png"), cv2.cvtColor(np.clip(canvas,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR))
# clean reference = a mid clean frame
cv2.imwrite("outputs/control/clean_ref.png", cv2.cvtColor(clip.frames[len(clip.frames)//2],cv2.COLOR_RGB2BGR))
json.dump({"n_frames":len(clip.frames)}, open(os.path.join(out,"meta.json"),"w"))
print("dog-aligned control:", len(clip.frames), "frames")
PY

# Single-chunk generation when the whole clip fits (eliminates cross-chunk drift). The full
# 18s (221 frames @ 512x288) fits one Wan pass on a 40GB A100; round the frame count up to the
# nearest 4k+1 and generate in ONE chunk. (For longer clips this would exceed memory and fall
# back to chunking with overlap.)
N=$(ls outputs/control/dog_aligned_full/ctrl_*.png | wc -l)
CHUNK=$(( ((N + 3) / 4) * 4 + 1 ))
echo "== [3/5] Wan-VACE generate (cond 0.7, single chunk=$CHUNK for N=$N) =="
$WAN src/illusion/generate_wan.py --control-dir outputs/control/dog_aligned_full \
  --ref outputs/control/clean_ref.png --out outputs/_gen_full.mp4 --prompt "$PROMPT" \
  --frames-per-chunk "$CHUNK" --overlap "$OVERLAP" --flow-shift 3.0 --cond-scale 0.7 --steps 40 --fps 12 --gpu "$GPU"

echo "== [4/5] V2V polish =="
$PY - <<PY
import imageio.v2 as imageio, os, cv2, numpy as np
os.makedirs("outputs/control/gen_full_color", exist_ok=True)
fr=[np.asarray(f)[...,:3] for f in imageio.get_reader("outputs/_gen_full.mp4")]
for i,f in enumerate(fr): cv2.imwrite(f"outputs/control/gen_full_color/ctrl_{i:05d}.png", cv2.cvtColor(f,cv2.COLOR_RGB2BGR))
print("extracted", len(fr))
PY
$WAN src/illusion/generate_wan_v2v.py --frames-dir outputs/control/gen_full_color \
  --out outputs/cxk_dog_UNIFIED_18s.mp4 --prompt "$PROMPT" --strength 0.30 --steps 30 --chunk "$CHUNK" --fps 12 --gpu "$GPU"

echo "== [5/5] every-frame eval =="
$PY -m src.illusion.evaluate --generated outputs/cxk_dog_UNIFIED_18s.mp4 --source demo/cxk_basketball.mp4 \
  --subject "a dog" --out-dir outputs/eval/UNIFIED_18s --gpu "$GPU"
echo "DONE"
