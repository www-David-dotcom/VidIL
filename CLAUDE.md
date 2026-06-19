# CLAUDE.md

Guidance for working in this repo.

## What this project is

**Hidden-Motion Video Illusions** — a training-free system that makes a video read
as a text prompt up close but reproduce a source video's coarse motion from afar
(the video extension of a hybrid image). Full method in `proposal/proposal.md`.

The core deliverable is **fully training-free**: there is no training loop, no
teacher/student, no data factory. An older knowledge-distillation design (6-day
training + 671-h shard generation) was deleted; do not reintroduce it.

## Goal & non-negotiables (the user's STABLE bar — read this first)

Priority order, re-affirmed 2026-06-19 (see memory `illusion-first-holistic-expectations`):

1. **Illusion is THE principal focus.** The output's from-afar (blurred/downsampled)
   appearance must clearly reproduce the *source's* low-res features, legible to the
   naked eye. Bar is HIGH: illusion NCC both subject-masked **and whole-frame**.
2. **Holistic / whole-frame.** Subject + background are ONE scene that *collaborates* to
   form the low-res structure. **Never mask the illusion control to the subject only**, and
   never generate a subject and a background as two separate things (the fractured "real
   dog on a flat vector lawn" is the failure). The whole frame's low-freq → the source.
3. **"No drift" ≠ "still background."** Forbid identity flips / scene cuts, but *allow* a
   rich, photoreal, non-trivial natural background. Don't prompt for a "simple/static" bg.
4. **Realness via open-ended VQA, not a classifier.** Don't gate "is this a dog?" (CLIP
   rates fluffy blobs 0.97). Ask a VLM "what is this?" then check it names the subject.

**Hard lesson (do not repeat).** A Wan-VACE multi-pass detour (QRM→V2V→dog-mask→VACE→V2V)
got temporal coherence but **lost the illusion** (NCC 0.81→0.59, cxk no longer legible) and
fractured subject/bg — because it masked the illusion to the dog and let the bright bg fight
it. The proven illusion engine is the **whole-frame QR-Monster value field** below; build the
next iteration on it, not on a Wan backbone that cannot hide. Don't re-litigate Wan-vs-QRM.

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
  (SD 1.5 + AnimateDiff v3 + QR-Monster v2 [+ optional depth] [+ optional IP-Adapter]).
  `tau_to_knobs` maps τ→(σ, QR-Monster scale, control-end, depth scale/end). **FreeInit
  (Gaussian)** + **FreeNoise** (`repeat_context`) give coherence + a steady background; the
  `_patch_freenoise_for_v3` monkeypatch skips the v3 mid-block lacking `motion_modules`.
  CPU generator (FreeNoise requirement). **Identity/scene anchor (coherence fix):** a single
  fixed reference *scene* image fed via IP-Adapter (`load_ip_adapter`/`set_ip_adapter_scale`,
  supported in 0.30.3; weights in `weights/ip-adapter`) locks the dog's breed/colour AND the
  background across all frames — kills the black→white→yellow + grass→sand drift, still ONE
  sampling loop.
- `src/illusion/prompt_engineering.py` / `prompt_vlm.py` — rewrite the raw prompt for the
  objective (full-body subject, source-matched motion, **a coherent rich natural background —
  NOT a "still"/"simple" one**, photoreal tags, matched negative that forbids cuts/flips but
  not background richness). `prompt_vlm.py` (Qwen2.5-VL, `.venv-vlm` subprocess) is the
  general source→scene *reinforcer* (keeps the user's subject); no demo-specific defaults.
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
# Direct: name a scene-complete prompt (subject + a rich, coherent natural background —
# whose coarse luminance can match the source: a dark subject mass where cxk is dark, a
# lighter surround where he is light) and match the source motion (cxk is dynamic/vertical
# → a *leaping* dog fills his pose region). "Coherent" = no cuts/flips, NOT "static".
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
- **illusion NCC** (primary): NCC of the from-afar bands of generated vs source. Report
  BOTH the subject-masked (figure-focused) value AND a **whole-frame** value — the user's
  bar is whole-frame legibility, so a high masked NCC with a bright bg fighting the layout
  (low whole-frame NCC) is a FAIL. Use **NCC, not CLIP/LPIPS** — deep features collapse on
  blurred images. `≥0.5` per frame = hidden figure present.
- **Open-VQA realness** (replaces the binary classifier): a VLM (Qwen2.5-VL, `.venv-vlm`)
  is asked open-endedly "what is the main subject?" per keyframe; a frame passes only if the
  free-form answer names the intended subject. Catches fluffy unidentifiable blobs that CLIP
  P(subject) rates 0.97. CLIP P(subject)/P(crayon) kept as a cheap secondary signal.
- **RAFT warp-err + flicker MAE**: temporal coherence. **X-CLIP**: action coherence.
- **Semantic gate** (DINOv2 identity / HSV background / VideoMAE+flow action) for drift.

Tune with the metrics: maximize **whole-frame illusion NCC × open-VQA realness** together.
Counterintuitively, *too weak* control gives **low** NCC **and** crayon-like mush — there's a
regime where stronger structure yields a *more* coherent subject. Iterate on a short sub-clip;
FreeInit must be ON (off → misleads).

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
  control_end 0.75, depth off, **`global_strength` 0.5** (whole-frame holistic control — the
  iteration-5 win: 18 s whole-frame NCC 0.30→**0.44/94%**, masked held 0.80, vs UNIFIED's 0.06/0%).
  Full 221-frame clip needs `expandable_segments:True` + VAE tiling to stay ~20 GB.
- **Whole-frame control (`silhouette.global_strength`, `--global-strength`)** imprints the source's
  coarse luminance OUTSIDE the subject too → the surround collaborates on the from-afar illusion
  (the user's holistic requirement). Deliverable: `outputs/cxk_dog_holistic_18s.mp4`.
- **IP-Adapter** (`--ip-scale`): only helps with an **illusion-bearing anchor** (`--anchor-factor 1.0`);
  a clean-dog anchor washes the surround and *kills* the illusion (whole NCC 0.39→0.10). Even with the
  illusion-anchor it trades flicker (−40%) for slightly lower illusion + DINOv2 identity → off by default.
- **Residual gap = temporal identity coherence** (DINOv2 ~27%): the SD1.5+AnimateDiff backbone limit.
  The Wan backbone fixes coherence but cannot hide the figure (illusion is the priority — see Goal §).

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
