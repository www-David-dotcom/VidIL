# Cluster Workflow — Hidden-Motion Video Illusions

How to run the training-free pipeline on the shared A100 node. There is **no
training** and **no SLURM**: everything is a single interactive run of one CLI.

---

## 0. The golden rule — `gpustat` before every GPU run

The node is shared. **Always** check free memory/utilization first and only launch
if a GPU has enough headroom (the pipeline needs ~15 GB at 512 px):

```bash
gpustat            # or: nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
```

`scripts/run_demo.sh` runs `gpustat` for you. The CLI's auto-picker
(`_pick_free_gpu`) selects the GPU with the most free memory (≥12 GB) and pins it
via `CUDA_VISIBLE_DEVICES`; pass `--gpu N` to override. Never grab a GPU another
job is already filling.

---

## 1. One-time environment

```bash
# uv-managed venv (already provisioned on the cluster as .venv/)
uv sync
# SAM 2 is installed from source (not on PyPI):
uv pip install "git+https://github.com/facebookresearch/sam2.git"
```

Python 3.11, torch 2.4 (cu121), diffusers 0.30.3, transformers 4.46.3. The venv
lives at `.venv/`; call it directly as `.venv/bin/python`.

---

## 2. Weights (already present under `weights/` → symlinked to DATANAS)

Four folders are required; check them with:

```bash
bash scripts/verify_weights.sh
```

| Folder | Model |
|---|---|
| `weights/sd15` | Stable Diffusion 1.5 (content prior) |
| `weights/animatediff-v3` | AnimateDiff v3 motion adapter |
| `weights/controlnet-qrm-sd15` | QR-Monster ControlNet (silhouette imprint) |
| `weights/sam2` | SAM 2 hiera base-plus (`sam2_hiera_base_plus.pt`) |

If missing, see `scripts/download_weights.sh`.

---

## 3. Run the demo

```bash
# canonical cxk → dog, τ = 0.6 (runs gpustat first)
bash scripts/run_demo.sh 0.6

# or call the CLI directly
.venv/bin/python -m src.illusion.cli \
    --source demo/cxk_basketball.mp4 \
    --prompt "a dog is jumping and playing in a scene, high quality, detailed fur, photo" \
    --temperature 0.6 \
    --output outputs/cxk_dog_tau0.6.mp4
```

Stages printed: `[1/4]` read onto working grid → `[2/4]` SAM 2 silhouettes →
`[3/4]` AnimateDiff-ControlNet pass → `[4/4]` restore source meta + write.
Each run writes `<output>.mp4` and a `<output>.json` sidecar recording the prompt,
τ, resolved knobs, seed, GPU and source/working geometry.

### Useful flags
| Flag | Meaning |
|---|---|
| `--temperature` | illusion strength τ ∈ [0,1] (only exposed knob) |
| `--working-res` | working long side in px (default 512; ≥512 for quality) |
| `--working-fps` | working fps (default 12) |
| `--point x,y` | manual SAM 2 seed click on frame 0 (else central box) |
| `--gpu N` | force a GPU index instead of auto-pick |
| `--seed` | RNG seed (default 1234) |

---

## 4. Performance envelope (measured on one A100-40GB)

| Clip | Working grid | Time | Peak mem |
|---|---|---|---|
| cxk 18.4 s (1103 frames @ 59.94 fps) | 221 frames @ 512 px, 20 steps | ~6 min | <15 GB |
| 16-frame window | 512 px, 20 steps | ~30 s | ~14 GB |

FreeNoise (`context_length=16, context_stride=4`) keeps memory ~constant as clip
length grows, so longer clips cost time, not memory. fp16 throughout.

---

## 5. Outputs

```
outputs/
  cxk_dog_tau0.6.mp4     # deliverable video (source length/fps/resolution)
  cxk_dog_tau0.6.json    # run metadata sidecar
```

`outputs/` is gitignored except `.gitkeep`. Nothing else is produced — no
checkpoints, no shards, no metrics unless the optional eval is run.

---

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Dark / glitchy near percept | working res too small or too few steps | use ≥512 px, ≥20 steps |
| Hidden pose invisible from afar | τ too low | raise `--temperature` |
| Hard outlines bleed into the dog | σ too small (silhouette too sharp) | lower τ, or raise `sigma_hi` in config |
| `motion_modules` AttributeError on FreeNoise | v3 mid-block has none | handled by `_patch_freenoise_for_v3()` in generate.py |
| `Expected a 'cpu' device ... generator` | FreeNoise wants a CPU generator | already uses `torch.Generator("cpu")` |
| No GPU picked | all GPUs <12 GB free | wait, or `--gpu N` after checking `gpustat` |
