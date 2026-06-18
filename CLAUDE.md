# CLAUDE.md

Guidance for working in this repo.

## What this project is

**Hidden-Motion Video Illusions** — a training-free system that makes a video read
as a text prompt up close but reproduce a source video's coarse motion from afar
(the video extension of a hybrid image). Full method in `proposal/proposal.md`.

The core deliverable is **fully training-free**: there is no training loop, no
teacher/student, no data factory. An older knowledge-distillation design (6-day
training + 671-h shard generation) was deleted; do not reintroduce it.

## Architecture (pretrained functions, one diffusion pass)

- `src/illusion/silhouette.py` — **S**: SAM 2 video predictor propagates one seed on
  frame 0 → temporally-coherent mask per frame (`propagate_masks`); `render_control`
  turns each into a **soft, mid-gray-based value field**: feathered float alpha (no
  hard outline) × median-centered source luminance, at *strong* amplitude (~105/127,
  `value_strength` ~0.9) and *low* blur. QR-Monster v2 reads gray(128) as "free" and
  pulls dark/light by distance from gray. Strong real-luminance structure makes cxk
  clearly legible from afar (the Dalmatian black/white-outfit effect) while the dog
  stays natural up close. (A hard 0/255 fill = rigid pose-stencil; *too weak* = the
  illusion vanishes. Both fail — tune by the metrics below.)
- `src/illusion/depth.py` — optional **2nd control**: blurred subject-depth (cxk's
  coarse shape) for a `MultiControlNetModel` ([QR-Monster, depth]). Off by default
  (it darkens the dog); summed inside one sampling loop, so still a single pass.
- `src/illusion/generate.py` — **G**: one `AnimateDiff(Control|MultiControl)NetPipeline`
  (SD 1.5 + AnimateDiff v3 + QR-Monster v2 [+ optional depth]). `tau_to_knobs` maps
  τ→(σ, QR-Monster scale, control-end, depth scale/end). **FreeInit (Gaussian)** +
  **FreeNoise** (`repeat_context`) give coherence + a steady background; the
  `_patch_freenoise_for_v3` monkeypatch skips the v3 mid-block lacking `motion_modules`.
  CPU generator (FreeNoise requirement).
- `src/illusion/prompt_engineering.py` — rewrites the raw prompt for the objective
  (full-body subject, motion verbs from `motion_from_masks`, stable scene-complete
  background, photoreal tags, matched negative). On by default in the CLI.
- `src/illusion/postprocess.py` — classical-CV consistency: luminance deflicker
  (on by default in the CLI) + optional MKL color consistency (`--color`).
- `src/illusion/evaluate.py` — **every-frame** metrics (see below).
- `src/illusion/video_io.py` — working grid (≤512 px, ~12 fps) → restore source meta.
- `src/illusion/cli.py` — wires `S → enhance prompt → G → restore → deflicker → write`.

One sampling loop. A 2nd ControlNet (summed residuals) and classical post-processing
are **not** stacking; never run one diffusion model on another's output.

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

## Evaluation & autopilot (always measure, every frame)

`python -m src.illusion.evaluate --generated out.mp4 --source demo/cxk_basketball.mp4
--subject "a dog" --out-dir outputs/eval/X --gpu N` scores **every frame** and writes a
`[source | afar | generated | afar]` montage mp4 + plots + CSV. Metrics:
- **illusion NCC** (primary): figure-focused, subject-masked NCC of the from-afar bands
  of generated vs source. Use **NCC, not CLIP/LPIPS** — deep features collapse on
  blurred images. `≥0.5` per frame = hidden figure present. (Baseline of the failed
  "too vague" demo: −0.45 / 0% present. Fixed recipe: +0.8 / 100%.)
- **CLIP P(subject)** + P(crayon): is it a natural, recognizable subject up close.
- **RAFT warp-err + flicker MAE**: temporal coherence. **X-CLIP**: action coherence.

Tune with the metrics: maximize illusion NCC **and** CLIP-P(subject) together (a useful
scalar is `NCC × P(subject)`). Counterintuitively, *too weak* control gives **low** NCC
**and** crayon-like mush — there's a regime where stronger structure yields a *more*
coherent subject. Iterate strength on a short sub-clip; FreeInit must be ON (off → misleads).

## Quality notes (learned the hard way)

- Generate at **≥512 px and ≥28 steps**; below that the near percept goes dark/glitchy.
- The illusion has **two failure modes**: too rigid (hard 0/255 fill → literal pose
  stencil) and too vague (weak/over-blurred → figure vanishes). The fix is a **soft but
  strong** mid-gray-based value field: low blur (σ≈5 @512), high amplitude (~105),
  `value_strength` ~0.9 (carry real source luminance), QR-Monster **v2**, scale ~1.55.
- **FreeInit = Gaussian, not Butterworth.** Butterworth over-smooths → washed/"crayon".
- **Align content with source motion** (cxk is vertical/dynamic → leaping-dog prompt;
  `prompt_engineering` does this from the source silhouette).
- Depth 2nd control raises the figure NCC slightly but darkens the dog → off by default.
- **Deflicker** (post) cuts flicker ~½ with negligible CLIP cost; MKL color-to-mean
  washes the subject → keep color opt-in.
- Operating point (τ=0.6, metric-validated): amp 105, value 0.9, σ 5, scale 1.55,
  control_end 0.75, depth off. Full 221-frame clip needs `expandable_segments:True`
  + VAE tiling to stay ~20 GB.

## Conventions

- **Functionality/performance first** (the early "code-simplicity first" rule was lifted):
  added modules — `evaluate.py`, `depth.py`, `prompt_engineering.py`, `postprocess.py` —
  are fine when they earn their keep. Still no training loop / webdataset shards / data factory.
- **Change → measure.** Don't eyeball a few frames; run `evaluate.py` (every frame) and
  compare NCC / CLIP / flicker before and after. Iterate strength on a short sub-clip.
- `configs/illusion.yaml` is the single generation config; the CLI surfaces `--temperature`
  plus `--no-enhance` / `--no-postprocess` / `--gpu`.
- Delete throwaway test/scratch files (`_*.py`, `outputs/_*`, `outputs/_iter/`) when done.
- `outputs/`, `weights/`, `data/` large artifacts are gitignored. Lint: `.venv/bin/ruff check src/`.
- Extra dep beyond the pinned stack: `color-matcher` (post-proc). Eval models: CLIP
  (`weights/clip-vit-l`), DPT (`weights/dpt-midas`), RAFT (torchvision), X-CLIP (HF cache).
