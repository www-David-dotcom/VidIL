# CLAUDE.md

Guidance for working in this repo.

## What this project is

**Hidden-Motion Video Illusions** — a training-free system that makes a video read
as a text prompt up close but reproduce a source video's coarse motion from afar
(the video extension of a hybrid image). Full method in `proposal/proposal.md`.

The core deliverable is **fully training-free**: there is no training loop, no
teacher/student, no data factory. An older knowledge-distillation design (6-day
training + 671-h shard generation) was deleted; do not reintroduce it.

## Architecture (two pretrained functions, one diffusion pass)

- `src/illusion/silhouette.py` — **S**: SAM 2 video predictor propagates one seed
  on frame 0 → temporally-coherent mask per frame → white-on-black + Gaussian
  low-pass → blurred silhouette control frames.
- `src/illusion/generate.py` — **G**: one `AnimateDiffControlNetPipeline`
  (SD 1.5 + AnimateDiff v3 motion adapter + QR-Monster ControlNet). `tau_to_knobs`
  maps τ→(low-pass σ, ControlNet scale, control-end). FreeNoise extends to long
  clips; a monkeypatch (`_patch_freenoise_for_v3`) skips the v3 mid-block that has
  no `motion_modules`. The pipeline call uses a **CPU** generator (FreeNoise requirement).
- `src/illusion/video_io.py` — read onto a working grid (≤512 px, ~12 fps), restore
  source fps/length/resolution on write.
- `src/illusion/cli.py` — wires `S → G → restore → write`; exposes only
  `--temperature` plus IO/seed/GPU flags; writes an mp4 + json sidecar.

There is exactly one sampling loop. **Never stack models** (do not run one model on
another's output) — proposal §4.3 rejects that (Path 2) on purpose.

## Running

```bash
gpustat                              # ALWAYS first — shared node (see below)
bash scripts/verify_weights.sh       # sd15, animatediff-v3, controlnet-qrm-sd15, sam2
bash scripts/run_demo.sh 0.6         # canonical cxk → dog
.venv/bin/python -m src.illusion.cli --source demo/cxk_basketball.mp4 \
    --prompt "a dog is jumping and playing in a scene" --temperature 0.6 \
    --output outputs/out.mp4
```

- Use `.venv/bin/python` directly (uv-managed venv, Python 3.11).
- diffusers **0.30.3**, transformers **4.46.3** are pinned — the pipeline API
  depends on these versions; don't bump casually.
- SAM 2 is installed from source, not PyPI.

## Hard rule: gpustat before every GPU run

The A100 node is shared. **Always run `gpustat` and only launch if a GPU has
enough free memory (~15 GB at 512 px).** The CLI auto-picks the freest GPU (≥12 GB)
and pins `CUDA_VISIBLE_DEVICES`; `--gpu N` overrides. Never grab a contended GPU.

## Quality notes (learned the hard way)

- Generate at **≥512 px and ≥20 steps**; below that the near percept goes dark/glitchy.
- τ low → natural content, faint illusion; τ high → strong hidden pose, less natural.
- Control signal must be a **blurred silhouette**, not edges/pose/depth (those are
  high-frequency and carve visible outlines into the up-close percept).

## Conventions

- Keep it minimal: no `contracts.py`, `mock.py`, training code, or webdataset shards.
- `configs/illusion.yaml` is the single config; the CLI surfaces only `--temperature`.
- Delete throwaway test/scratch files once they're no longer needed.
- `outputs/`, `weights/`, `data/` large artifacts are gitignored.
- Lint with `.venv/bin/ruff check src/`.
