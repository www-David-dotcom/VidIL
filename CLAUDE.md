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
  on frame 0 → temporally-coherent mask per frame → **soft, mid-gray-based value
  field**: feathered float alpha (no hard outline) × median-centered source
  luminance, a modest-amplitude deviation from gray, then Gaussian low-pass. QR-Monster
  reads gray(128) as "free" and pulls dark/light by distance from gray, so this
  imprints a *ghost* (coarse structure) instead of a rigid pose-stencil. (A hard
  white-on-black binary fill is maximal constraint everywhere — do not go back to it.)
- `src/illusion/generate.py` — **G**: one `AnimateDiffControlNetPipeline`
  (SD 1.5 + AnimateDiff v3 motion adapter + QR-Monster ControlNet). `tau_to_knobs`
  maps τ→(low-pass σ, ControlNet scale, control-end). **FreeInit** (iterative
  low-freq noise reinit, ~3×runtime) + **FreeNoise** (`noise_type="repeat_context"`)
  give temporal coherence + a stable background over long clips; a monkeypatch
  (`_patch_freenoise_for_v3`) skips the v3 mid-block that has no `motion_modules`.
  The pipeline call uses a **CPU** generator (FreeNoise requirement).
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
bash scripts/run_demo.sh 0.6         # canonical cxk → dog (exports expandable_segments)
# Direct: name a scene-complete prompt (subject + stable background) and match the
# source motion (cxk is dynamic/vertical → a *leaping* dog fills his pose region).
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -m src.illusion.cli --source demo/cxk_basketball.mp4 \
    --prompt "a golden brown dog leaping in mid-air on a grassy lawn, blue sky, trees" \
    --temperature 0.6 --output outputs/out.mp4
```

- Use `.venv/bin/python` directly (uv-managed venv, Python 3.11).
- diffusers **0.30.3**, transformers **4.46.3** are pinned — the pipeline API
  depends on these versions; don't bump casually.
- SAM 2 is installed from source, not PyPI.

## Hard rule: gpustat before every GPU run

The A100 node is shared. **Always run `gpustat` and only launch on a near-idle GPU
with enough free memory** — a full-length clip peaks ~20 GB (FreeInit + all frames on
the 2D path), so prefer a GPU with ≥25 GB free *and* ~0% util; others' jobs can land
mid-run and OOM you. The CLI auto-picks the freest GPU by *free memory* (≥12 GB) but
does **not** check utilization, so pass `--gpu N` after eyeballing `gpustat`.

## Quality notes (learned the hard way)

- Generate at **≥512 px and ≥20 steps** (currently 25); below that the near percept
  goes dark/glitchy.
- τ low → natural content, faint illusion; τ high → strong hidden pose, less natural.
- Control signal must be **low-frequency** (blurred), not edges/pose/depth (those are
  high-frequency and carve visible outlines into the up-close percept).
- **The control image is a soft deviation from mid-gray, never a 0/255 fill.** Gray =
  "let the prompt decide"; a hard silhouette forces the dog into the source's literal
  pose (glowing-blob / splayed-legs failure). Median-center the source luminance so the
  field is zero-DC *structure*, not a bright blob.
- **Tune strength on a short sub-clip with FreeInit ON.** Turning FreeInit off to iterate
  faster changes the result (abstract blobs) and misleads. FreeInit is load-bearing for
  the dog to form coherently and for a steady background.
- **Align content with the source motion.** cxk's basketball moves are vertical/dynamic,
  so a *leaping* dog prompt fills his pose region naturally — far better than brute-forcing
  occupancy with high ControlNet scale (which produces a glowing humanoid).
- Operating point (validated): amplitude≈95, value_strength≈0.6, τ=0.6 → scale 1.6 /
  control_end 0.70 / σ 7.6. Full 221-frame clip needs `expandable_segments:True` + VAE
  tiling to stay ~20 GB.

## Conventions

- Keep it minimal: no `contracts.py`, `mock.py`, training code, or webdataset shards.
- `configs/illusion.yaml` is the single config; the CLI surfaces only `--temperature`.
- Delete throwaway test/scratch files once they're no longer needed.
- `outputs/`, `weights/`, `data/` large artifacts are gitignored.
- Lint with `.venv/bin/ruff check src/`.
