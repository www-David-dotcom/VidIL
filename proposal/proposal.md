# Hidden-Motion Video Illusions

**Training-free spatial-frequency control of a video diffusion prior**

**Project proposal for Multimodal Deep Learning**
**Team size:** 1
**Time budget:** 2 days (48 h), single shared A100-40GB
**Date:** June 17, 2026

---

## 1. Objective

Given three inputs

1. a **source video** `V = {x_1, …, x_T}` of a scene with one or more salient subjects (a person, an animal, an object);
2. a **text prompt** `P` describing the desired content (e.g. `"a dog is jumping and playing in a scene"`);
3. an **illusion temperature** `τ ∈ [0, 1]` trading source-resemblance against text-fidelity,

produce an output video `V̂ = {ŷ_1, …, ŷ_T}` with the **same length, fps and resolution** as `V`, such that:

- **Up close**, every frame `ŷ_t` reads as the prompt `P` — a normal-looking dog playing.
- **From afar** (equivalently: blurred, squinted at, or downsampled) the *coarse motion* of `V̂` reproduces the coarse motion of `V` — the dog's silhouette traces Cai Xukun's basketball moves.

This is the **video extension of a hybrid image**. The canonical static example motivating the project is `demo/Dalmatian.png`: up close it is a dog, but viewed from a distance its light/dark structure resembles the wide-legged pose in `demo/cxk_basketball_screenshot.png`. We turn that single-image effect into a temporally-coherent video driven by the *motion* of a source clip.

We deliberately **dropped the earlier "image-prompt / reference-image" input**: a text prompt is more user-friendly, easier to implement, and removes an entire conditioning branch (IP-Adapter) from the system.

---

## 2. The perceptual principle (why this is a spatial-frequency problem)

The illusion is **not** a semantic or pose problem; it is a *spatial-frequency* problem, and recognizing this is what lets the whole system collapse to a single model.

**Hybrid images (Oliva, Torralba & Schyns, SIGGRAPH 2006).** Human contrast sensitivity is band-pass in spatial frequency measured in *cycles per degree of visual angle*. Viewing distance rescales an image's frequency content on the retina: doubling the distance halves the cycles/degree, so fine detail (high frequency) drops below the visibility threshold while coarse structure (low frequency) survives. Therefore an image whose

- **low-frequency band** encodes signal `A`, and
- **high-frequency band** encodes signal `B`

is perceived as `A` from afar and `B` up close. Let `G_σ` be a Gaussian low-pass with width `σ`. A hybrid image is

```
H = G_σ * A  +  (B − G_σ * B).
```

**Our video objective.** Let `s_t = S(x_t)` be the coarse structure (silhouette) of source frame `t`, and let `L_σ = G_σ *` denote low-pass filtering. We want each output frame to satisfy

```
far percept:   L_σ(ŷ_t)  ≈  L_σ(s_t)          (coarse structure follows the source)
near percept:  ŷ_t       ∈  manifold of images the prior assigns to prompt P
temporal:      {ŷ_t}     coherent, and L_σ({ŷ_t}) traces the source motion.
```

Written as an (implicit) inference-time objective over the natural-video manifold `M_θ(P)` induced by a pretrained diffusion prior `θ` conditioned on `P`:

```
V̂ = argmin_{ V̂ ∈ M_θ(P) }   Σ_t  ρ( L_σ(ŷ_t), L_σ(s_t) )   +   λ · T({ŷ_t})
```

where `ρ` is a low-frequency structural distance and `T` a temporal-incoherence penalty. **We never solve this explicitly.** We realize it by steering the diffusion sampler with two pretrained, training-free components (Section 4) whose inductive biases match exactly the two terms above:

- a **ControlNet** trained to imprint a control image's coarse luminance into a natural image ⇒ the `ρ(L_σ(ŷ_t), L_σ(s_t))` term;
- a **motion module** that ties frames into a coherent video ⇒ the `T({ŷ_t})` term.

The key consequence: **because the illusion lives in the low-frequency band, the correct conditioning signal is a *blurred silhouette*, not edges / pose / depth.** Edges and pose keypoints are high-frequency and sparse; forcing them would carve visible outlines into the near percept and break the "looks like a normal dog up close" requirement. A low-passed silhouette is precisely the band the eye integrates from a distance.

---

## 3. System overview (one model, one forward pass)

```
                 ┌──────────────────────────┐
 source video ──▶│  S: silhouette extraction │──▶ {s_1 … s_T}  (blurred subject masks)
      V          │     SAM 2 video seg + LPF │        │
                 └──────────────────────────┘        │
                                                      ▼
 text prompt P ─────────────────────────────▶ ┌────────────────────────────────┐
 temperature τ ──(s, control window, σ)──────▶ │  G: AnimateDiff-ControlNet      │──▶ V̂
                                               │  (SD1.5 + motion module + QRM)  │
                                               └────────────────────────────────┘
```

The system is exactly two functions:

- **`S` — silhouette extraction** (`V → {s_t}`): the answer to the first "fill in the blank".
- **`G` — controlled video generator** (`{s_t}, P, τ → V̂`): the answer to the second.

Both are **pretrained and used training-free** (Section 7 discusses why, and the one optional fine-tune we keep off the critical path).

---

## 4. Method

### 4.1 `S`: key-silhouette extraction — **SAM 2 video segmentation + low-pass**

> *Blank #1: "extract key silhouettes from the source video using ___" → SAM 2 promptable video segmentation, then a Gaussian low-pass.*

1. **Segment the subject across time with SAM 2.** SAM 2 (`facebookresearch/sam2`) is a promptable *video* segmentation model with a memory bank: seed the subject in the first frame and it propagates a temporally-consistent mask `m_t` to every subsequent frame. Because the mask is propagated (not re-detected per frame), it does not flicker — the control signal is smooth in time *by construction*. Seeding is automatic (SAM 2 automatic-mask-generation on frame 0, keep the largest central foreground component) with an optional manual `--point` override, or an optional Grounding-DINO `person . animal . object` box if fully-automatic open-vocabulary seeding is wanted.
2. **Render the control image.** Composite the subject as a light region on a dark field (`m_t → white subject / black background`), optionally keeping the source luminance inside the mask for richer structure.
3. **Low-pass to the perceptual band.** `s_t = G_σ * (composite)`. The blur removes high-frequency mask boundaries (which would otherwise force unnatural contours) and pushes energy into the "from-afar" band. `σ` is one of the temperature knobs.

Output: `{s_t}`, one RGB control frame per source frame, same resolution as the working generation grid.

### 4.2 `G`: controlled generator — **AnimateDiff + QR-Monster ControlNet over SD 1.5**

> *Blank #2: "feed the silhouettes and the text prompt into ___ to generate the output video" → a single AnimateDiff-ControlNet diffusion pass.*

Three pretrained pieces compose into **one** `diffusers` pipeline (`AnimateDiffControlNetPipeline`), so there is a single sampling loop — no model is run on the output of another:

| Piece | Weight | Role | Answers user question |
|---|---|---|---|
| **SD 1.5** | `runwayml/stable-diffusion-v1-5` | latent image prior over "a dog playing" (the **content**, from text) | multimodal input: **text** via cross-attention |
| **AnimateDiff motion module** | `guoyww/animatediff v3` | pretrained temporal self-attention inserted into the UNet → frames share motion & appearance | "**semantics aligned over time**" with no training |
| **QR-Monster ControlNet** | `monster-labs/control_v1p_sd15_qrcode_monster` | imprints the control image's coarse luminance into the generated frame so it is legible only when blurred / from afar | "**feed so many silhouettes**": one control frame per generated frame; multimodal input: **mask** via ControlNet residuals |

**Why QR-Monster is the right ControlNet.** It was trained to hide a QR code's light/dark pattern inside an otherwise natural image such that the pattern reappears only when the image is squinted at or scanned from a distance — i.e. it is a *learned hybrid-image factorizer*. The control image need not be a QR code; we feed it our blurred silhouette and it imprints exactly the low/mid-frequency structure the far-percept needs while leaving the prompt in charge of the near-percept. No fine-tuning required.

**Long video (≤ 20 s) via FreeNoise.** AnimateDiff's motion module has a native window of 16 frames. FreeNoise (`pipe.enable_free_noise(context_length, context_stride)`) reschedules and window-averages the latent noise across overlapping windows, producing arbitrarily long, coherent video at *constant* memory. This is how we reach hundreds of frames without a second model.

**fps / resolution preservation.** Diffusion runs on a working grid (e.g. 512 px, ~12–16 fps) chosen for compute; on write-out we resample temporally to the source fps and spatially to the source resolution, so the output file carries the **same length, fps and resolution** as `V`.

### 4.3 The two reference paths, and why we pick Path 1

- **Path 1 — directly generate the video (CHOSEN).** Exactly the single AnimateDiff-ControlNet pass above: a video diffusion generator with per-frame structure control. One model, one pass, intrinsic temporal coherence.
- **Path 2 — per-frame illusion images, then a separate video-diffusion smoother.** Generate each frame independently as a hybrid image (SD + QR-Monster), then run a *second* video model to de-flicker. We reject this as the default: it **stacks two models**, and independent per-frame illusions drift in their low-frequency layout, producing flicker that a downstream smoother cannot fully remove. We keep it only as a documented contrast/ablation, not a fallback.

This honors the instruction *"do not try to stack models"*: the deliverable is a single composed pipeline.

---

## 5. The illusion temperature `τ`

`τ ∈ [0, 1]` is the **single** user control. It maps monotonically onto three sampling knobs that all move the far↔near, structure↔content trade-off in the same direction:

| Knob | Symbol | Low `τ` (content) | High `τ` (structure) | Mechanism |
|---|---|---|---|---|
| ControlNet scale | `s(τ)` | `≈0.6` | `≈2.0` | strength of the silhouette imprint |
| Control end step | `e(τ)` | `≈0.4` | `≈0.9` | fraction of denoising steps control is active; early steps fix coarse global layout, late steps add natural texture |
| Low-pass width | `σ(τ)` | large (very low-freq, only-from-afar) | small (more visible) | which frequency band the silhouette occupies |

Defaults: `s = 0.6 + 1.4τ`, `e = 0.4 + 0.5τ`, `σ = (1−τ)·σ_hi + τ·σ_lo`. All live in one YAML; the CLI exposes only `--temperature`.

Reading: `τ` is literally *where on the structure-vs-content trade-off we sit*. Low `τ` → a beautiful dog that only faintly echoes the source from very far away; high `τ` → an unmistakable hidden pose at some cost to the dog's naturalness.

---

## 6. Code structure (clean and minimal)

The entire system is a handful of files:

```
src/illusion/
  video_io.py     # decode/encode, fps & resolution preservation, frame resampling
  silhouette.py   # S: SAM 2 video segmentation → blurred silhouette control frames
  generate.py     # G: AnimateDiff-ControlNet wrapper, τ→knobs, FreeNoise, long-video windows
  cli.py          # `python -m src.illusion.cli --source … --prompt … --temperature …`
configs/illusion.yaml   # one config (model paths, working grid, τ schedule)
scripts/verify_weights.sh   # check the 4 required weight folders exist
scripts/run_demo.sh         # the canonical cxk → dog demo
```

No `contracts.py`, no `mock.py`, no `teacher/`, no `student/`, no data factory, no webdataset shards, no training loop. "Data processing" = `silhouette.py`; "training" is replaced by *inference* in `generate.py`; "evaluation" is an optional small script (Section 9).

---

## 7. Do we need to train or fine-tune a model?

**No — the core deliverable is fully training-free.** Every component above is used zero-shot:

- SD 1.5, AnimateDiff and ControlNet are *designed* for zero-shot composition;
- QR-Monster already generalizes from QR codes to arbitrary control images;
- SAM 2 is a pretrained promptable segmenter.

This is the central fix for the problem report: the old plan's 6-day training run and 671-hour data-shard generation came entirely from a teacher→data-factory→student **distillation** scheme. That scheme is deleted. Nothing in the new pipeline trains.

**Optional stretch (off the 2-day critical path, documented only).** If a specific domain needs a sharper illusion, a short **LoRA** fine-tune (~30–60 min on one A100) of the SD 1.5 UNet on a few dozen *(blurred-silhouette → natural image)* pairs can deepen the effect, or the motion module can be lightly adapted to the target fps. We explicitly forbid any from-scratch training and never put fine-tuning on the critical path.

---

## 8. Datasets and weights actually needed

**Datasets for training: none.** The method is training-free. The only required input is the demo source video `demo/cxk_basketball.mp4`. A few extra public clips (e.g. one DAVIS or UCF101 clip) are *nice-to-have* test inputs for variety, not requirements. The old reference-image datasets (Places365 / ADE20K / COCO-Stuff) are dropped with the image-prompt branch.

**Model weights (already present under `weights/`, ~ the only ones we keep):**

| Weight | Purpose |
|---|---|
| `sd15` | base latent diffusion prior |
| `animatediff-v3` | motion module (temporal coherence) |
| `controlnet-qrm-sd15` | QR-Monster ControlNet (silhouette imprint) |
| `sam2` | subject video segmentation |

**Droppable** (no longer used): `ip-adapter*`, `controlnet-depth`, `controlnet-softedge`, `dpt-midas`, `grounding-dino` (kept only as optional auto-seed), `clip-vit-l` / `dinov2` (only if the optional eval is run), `face_landmarker`, MediaPipe.

---

## 9. Feasibility — 2 days, solo

**Day 1.** Verify env & weights; implement `S` and produce silhouettes for the cxk clip; first end-to-end generation at reduced resolution / short window; tune `τ` qualitatively.
**Day 2.** Scale to full clip length via FreeNoise windows and to working resolution; preserve source fps/resolution on write; produce the demo and a small `τ` sweep; write up.

**Compute budget.** A 16-frame window at 512 px, ~20 steps takes tens of seconds on one A100. An 18 s clip at a 12-fps working rate ≈ ~220 frames ≈ ~14 overlapping windows runs end-to-end (SAM 2 + generation + resample) in ~6 minutes at <15 GB. The full project fits in 48 h with wide margin — the opposite of the old 6-day plan.

### Risks and mitigations

| Risk | Why | Mitigation |
|---|---|---|
| Illusion too weak / too strong | wrong `τ` | `τ`-sweep; defaults from Section 5 |
| Near percept distorted by hard mask edges | silhouette too high-frequency | Gaussian low-pass `σ`; QR-Monster (not Canny/pose) |
| Residual flicker over long clips | window boundaries | FreeNoise overlap (`context_stride < context_length`); shared seed |
| GPU contention on shared node | others' jobs | **`gpustat` before every run**; pick a free GPU; fp16 keeps us <10 GB |
| fps mismatch in output container | working fps < source fps | temporal resample on write-out |

---

## 10. Evaluation (optional; not required for this milestone)

If time remains, three cheap, principled metrics validate the two percepts and `τ`:

- **From-afar fidelity:** `corr( L_σ(ŷ_t), L_σ(s_t) )` — does the blurred output match the source structure?
- **Near-content fidelity:** `CLIP(ŷ_t, P)` — does each frame read as the prompt?
- **Temporal coherence:** L2 between consecutive frames after flow alignment (the motion module should make this small).
- **`τ` trade-off curve:** plot the first two against `τ` to visualize the structure↔content frontier.

---

## 11. Contribution

Not "we invented optical illusions" nor "we invented video diffusion". The contribution is the **integration and the framing**: recognizing the hidden-motion video illusion as a *low-frequency spatial-frequency control problem* and solving it with a **single training-free pass** of AnimateDiff + QR-Monster ControlNet driven by SAM 2 silhouettes and a single interpretable temperature `τ` — a clean, reproducible system that runs in minutes on one GPU.

---

## 12. Ethics

Because the system hides one subject inside another, it could be misused to conceal identity or content. We use only the consenting/public demo clip, document outputs as synthetic, and keep hidden subjects benign and disclosed.
