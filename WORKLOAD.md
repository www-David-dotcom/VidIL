# Workload — Hidden-Motion Video Illusions

**Team size:** 1 (solo). **Budget:** 2 days (48 h), one shared A100-40GB.
**Method:** fully training-free. No teacher, no data factory, no student, no training loop.

This file is the execution plan. The *what/why* is in `proposal/proposal.md`; the
*how to run on the cluster* is in `CLUSTER_WORKFLOW.md`.

---

## 1. What we are building

One CLI that turns a **source video** + a **text prompt** + an **illusion
temperature τ** into an output video that, up close, reads as the prompt (a dog
playing) but, from afar (blurred / squinted / downsampled), reproduces the coarse
motion of the source (cxk's basketball moves).

The whole system is two pretrained functions and a thin wrapper:

| Module | Role | Model (all pretrained, zero-shot) |
|---|---|---|
| `src/illusion/silhouette.py` | `S`: source → blurred silhouettes | SAM 2 video predictor + Gaussian low-pass |
| `src/illusion/generate.py` | `G`: silhouettes + prompt + τ → video | SD 1.5 + AnimateDiff v3 + QR-Monster ControlNet |
| `src/illusion/video_io.py` | fps/resolution preservation | imageio + opencv |
| `src/illusion/cli.py` | wire `S → G → restore → write` | — |

There is exactly **one** sampling loop (`AnimateDiffControlNetPipeline`). We never
run one model on another's output — see proposal §4.3 (Path 1 vs Path 2).

---

## 2. Do we train or fine-tune anything?

**No.** The core deliverable is training-free. SD 1.5, AnimateDiff, ControlNet are
built for zero-shot composition; QR-Monster already generalizes past QR codes;
SAM 2 is a pretrained segmenter. This is the central fix for the old plan's 6-day
training + 671-h shard generation, which is deleted.

**Optional stretch (OFF the critical path):** a ~30–60 min LoRA fine-tune of the
SD 1.5 UNet on a few dozen *(blurred-silhouette → natural image)* pairs could
sharpen a specific domain. `peft` is kept in deps for this only. Never on the
critical path; never from scratch.

---

## 3. Two-day plan

### Day 1 — get one good frame, then one good clip
- [x] Verify env + the 4 weight folders (`scripts/verify_weights.sh`).
- [x] Implement `S` (SAM 2 video seg + low-pass) and confirm clean silhouettes on the cxk clip.
- [x] Stand up `G` (AnimateDiff-ControlNet single pass) with the validated recipe.
- [x] First end-to-end at reduced res/short window; fix quality (≥512 px, ~20 steps).
- [x] Tune τ qualitatively (sweep res/steps/τ → 512 px / 20 steps is the operating point).

### Day 2 — scale, preserve metadata, document
- [x] Full clip via FreeNoise windows (221 working frames @ 512 px, ~6 min/run).
- [x] Restore source fps/length/resolution on write (1280×720 @ 59.94 fps, 1103 frames).
- [x] Small τ sweep (0.4 / 0.6 / 0.8) as the demo deliverable (`outputs/cxk_dog_tau0.{4,6,8}.mp4` + json sidecars).
- [ ] Optional eval (proposal §10): from-afar corr, near CLIP, τ curve.
- [x] Finalize `proposal.pdf`, `README.md`, this file.

### Iteration 2 — ghost illusion (quality pass, `feat/ghost-illusion`)
Fixes the two issues from `prompt.md`: the rigid pose-stencil and the incoherent,
monotone-background video.
- [x] **Diversity of mask:** replace the hard binary silhouette with a soft, mid-gray-based
  value field — feathered alpha + median-centered source luminance (Dalmatian black/white
  effect), modest amplitude. The hidden subject is now a transparent *ghost*, not a stencil.
- [x] **Semantic consistency:** FreeInit (3 iters) + FreeNoise `repeat_context` + scene-complete
  prompt + lower CFG → stable, coherent background and a dog that moves with the source.
- [x] Align content with source motion (leaping-dog prompt fills cxk's vertical pose naturally).
- [x] Memory-harden the full-length run (VAE tiling + `expandable_segments`) for the shared node.
- [x] Re-ran the full τ sweep (0.4 / 0.6 / 0.8) with the new pipeline; naturalness holds across
  the whole range. Operating point: amp 95, τ=0.6 → scale 1.6 / control_end 0.70 / σ 7.6.

### Iteration 3 — eval-driven revival (`feat/ghost-illusion`)
`prompt.md` rewrite: Iteration 2 made the illusion **invisible** (over-corrected to "ghost").
Demands: rigorous **every-frame** eval, a clearly-legible hidden figure, better feature
extractor / video model, post-processing, prompt preprocessing.
- [x] **Every-frame evaluation** (`evaluate.py`): figure-NCC (illusion present), CLIP
  recognizability/crayon, RAFT warp-err + flicker, X-CLIP action gate; montage video + CSV + plots.
- [x] **Revived the illusion** via metric-guided sweep: figure-NCC **−0.45 → +0.82 (0% → 100%
  present)**, CLIP-dog ~0.85, crayon ~0.1. QR-Monster **v2**, strong low-blur luminance control
  (amp 105 / value 0.9 / σ 5 / scale 1.55), FreeInit **Gaussian**. Dogs come out black-and-white
  (the Dalmatian effect). Operating point in `configs/illusion.yaml`.
- [x] **Feature extractors:** optional depth 2nd ControlNet (`depth.py`, single-pass MultiControlNet)
  — assessed, off by default (darkens dog). Luminance control alone carries the figure.
- [x] **Prompt preprocessing** (`prompt_engineering.py`): objective-aligned rewrite, motion verbs
  from the source silhouette; on by default in the CLI.
- [x] **Post-processing** (`postprocess.py`): luminance deflicker (flicker MAE −½, CLIP cost ~0)
  auto-applied in the CLI; MKL color consistency opt-in.
- [~] **Better video model (Wan2.1-VACE):** researched and **deferred** — "crayon" was a control-
  strength artifact (now crayon ~0.1, not a capacity ceiling), so the 30 GB model swap isn't
  warranted. Documented as the next step if higher per-frame fidelity is needed.

---

## 4. The one user control — τ

`τ ∈ [0,1]` maps monotonically to three knobs (all in `configs/illusion.yaml`):

| Knob | low τ (content) | high τ (structure) |
|---|---|---|
| ControlNet scale `0.6 + 1.4τ` | ≈0.6 | ≈2.0 |
| Control-end fraction `0.4 + 0.5τ` | 0.4 | 0.9 |
| Low-pass σ `(1−τ)σ_hi + τσ_lo` | large (only-from-afar) | small (more visible) |

Default τ = 0.6 (natural dog with a legible hidden pose). The CLI exposes only
`--temperature`.

---

## 5. Datasets & weights

**Training datasets: none.** Only input needed is `demo/cxk_basketball.mp4`. A
couple of DAVIS/UCF101 clips are nice-to-have extra test inputs, not requirements.

**Weights kept** (under `weights/`): `sd15`, `animatediff-v3`,
`controlnet-qrm-sd15`, `sam2`. Everything else (`ip-adapter*`,
`controlnet-depth/softedge`, `dpt-midas`, `grounding-dino`, `clip`/`dinov2`,
face landmarker) is droppable — the image-prompt and structure-stack branches are gone.

---

## 6. Definition of done

1. `scripts/run_demo.sh` produces an mp4 that, blurred, traces the source motion and,
   sharp, reads as the prompt — at the **same length/fps/resolution** as the source. ✅
2. τ visibly trades naturalness ↔ hidden-pose strength.
3. Proposal, README and this plan are consistent with the code.
4. Every GPU run was preceded by a `gpustat` check (see CLUSTER_WORKFLOW.md).
