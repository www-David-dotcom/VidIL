# METHOD.md — current method (as of iteration 3, `feat/ghost-illusion`)

This is a precise description of what the system **currently** does: objective, math,
model architecture, algorithms, and operating point. The companion `PROBLEM.md` lists
what is still wrong and the planned changes. Keep both in sync with the code.

---

## 1. Objective

Inputs: a source video `V = {x_1..x_T}` (a salient subject, e.g. cxk playing
basketball), a text prompt `P`, and an illusion temperature `τ ∈ [0,1]`.
Output: `V̂ = {ŷ_1..ŷ_T}` with the **same length/fps/resolution** as `V`, such that

- **near** (full resolution): each `ŷ_t` reads as `P` (a natural dog);
- **far** (low-pass / downsampled): the coarse luminance of `ŷ_t` reproduces that of
  the source subject in `x_t` — so the blurred video traces the source's motion.

This is the video extension of a **hybrid image** (Oliva–Torralba–Schyns 2006):
`H = G_σ * A + (B − G_σ * B)`, perceived as `A` (low freq) from afar and `B` (high
freq) up close. Formally we want, per frame,

```
far:   L_σ(ŷ_t) ≈ L_σ(s_t)              s_t = source subject structure
near:  ŷ_t ∈ M_θ(P)                     prior manifold for prompt P
time:  {ŷ_t} temporally coherent
```

We never optimize this objective explicitly. We steer a pretrained diffusion sampler
with components whose inductive biases match the `far` term (a ControlNet that imprints
control luminance) and the `time` term (a motion module). **This temporal term is
currently the weak point** (see PROBLEM.md).

---

## 2. Pipeline (one diffusion pass)

```
source V ─► S: SAM2 masks ─► render soft gray value-field control {c_t}
                              │
prompt P ─► prompt_engineering (enhanced P', negative N')
τ ────────► tau_to_knobs (σ, qrm scale, control_end, [depth scale/end])
                              ▼
        G: AnimateDiff-v3 + QR-Monster v2 ControlNet (SD1.5), single sampling loop
           FreeInit (Gaussian) + FreeNoise (repeat_context)
                              ▼
        restore to source fps/length/res ─► luminance deflicker ─► V̂.mp4
```

Files: `silhouette.py` (S), `depth.py` (optional 2nd control), `generate.py` (G),
`prompt_engineering.py`, `postprocess.py`, `evaluate.py`, `video_io.py`, `cli.py`.

---

## 3. S — control-signal construction (`silhouette.py`)

1. **Mask propagation** (`propagate_masks`): SAM 2 video predictor
   (`sam2_hiera_base_plus`) is seeded with a central box (or a click) on frame 0 and
   propagated to a temporally-coherent binary subject mask `m_t` for every frame
   (memory bank → no per-frame flicker in the mask).
2. **Soft gray value field** (`render_control`): the control image is NOT a binary
   silhouette. For frame `t`:
   - feathered alpha `α_t = blur(m_t, feather=4)` ∈ [0,1] (no hard outline);
   - signed luminance `v_t`: source luma, **median-centered** over the mask and scaled
     by the 2–98 percentile spread to ≈[−1,1] (zero-DC → relative dark/light *structure*,
     not a bright blob);
   - blend `b_t = (1−value_strength)·(+1) + value_strength·v_t` (a small bright-occupancy
     floor + real luminance structure), `value_strength≈0.9`;
   - `c_t = 128 + amplitude·α_t·b_t`, `amplitude≈105/127`, then Gaussian low-pass `σ`.

   Rationale: QR-Monster reads mid-gray (128) as "unconstrained" and pulls dark/light by
   distance from gray. A strong, low-blur, real-luminance field makes the source subject
   legible from afar (the black/white-outfit → black/white-dog "Dalmatian" effect) while
   gray elsewhere lets the prompt govern the near percept.

**Optional 2nd control** (`depth.py`, off by default): DPT depth of the source subject,
masked + blurred, fed to a depth ControlNet to push the dog's coarse *shape* toward the
subject. Summed with QR-Monster inside one loop (`MultiControlNetModel`). Off because it
darkens the dog.

---

## 4. G — controlled generation (`generate.py`)

One `AnimateDiff(Control|MultiControl)NetPipeline` (diffusers 0.30.3):

- **SD 1.5** latent prior (content from text via cross-attention).
- **AnimateDiff v3** `MotionAdapter` — temporal self-attention inserted into the UNet;
  native window 16 frames.
- **QR-Monster v2** ControlNet — imprints `c_t`'s luminance as ControlNet residuals.
- **Scheduler**: DDIM (linear beta, `clip_sample=False`, `timestep_spacing=linspace`).
- **FreeInit** (`method="gaussian"`, 3 iters, D₀=0.25): iteratively reinitialises the
  low-frequency band of the latent noise across the whole clip → better global coherence
  / steadier background. ~3× runtime.
- **FreeNoise** (`context_length=16, context_stride=2, noise_type="repeat_context",
  weighting_scheme="pyramid"`): overlapping-window denoising with a shared noise block,
  extends to ~220 frames at ~constant memory.
- A monkeypatch (`_patch_freenoise_for_v3`) skips the v3 UNet mid-block (no
  `motion_modules`). CPU generator (FreeNoise requirement).

**τ → knobs** (`tau_to_knobs`), linear schedules:
`σ = 8→3`, `qrm_scale = 1.0→1.92`, `control_end = 0.55→0.88` (control_start 0),
`depth_scale = 0.25→0.6`, `depth_end = 0.30→0.60`. Operating point τ=0.6 →
σ=5, scale=1.55, control_end=0.75, depth off; steps=28, CFG=7.5.

**Memory**: VAE slicing+tiling + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
keep a 221-frame/512px clip at ~20 GB on the 40 GB A100.

---

## 5. Prompt engineering (`prompt_engineering.py`)

Deterministic, rule-based rewrite: keeps the user subject, adds (only if missing)
full-body + motion verbs (from `motion_from_masks`, which reads the source mask
aspect/centroid travel) + a scene-complete background + photoreal/quality tags, and a
matched negative. **Demo-specific weakness:** the default background ("grassy lawn, blue
sky, trees") and motion verbs are generic-but-baked-in heuristics, not derived from a
real understanding of the source — and the operating defaults were tuned on "a dog".

---

## 6. Post-processing (`postprocess.py`)

Luminance deflicker (gentle per-frame gain toward a rolling-mean brightness, clamp
[0.85,1.15]) — on by default in the CLI; halves flicker MAE at ~no CLIP cost. Optional
MKL temporal color consistency (opt-in; washes the subject when matched to the temporal
mean, so off).

---

## 7. Evaluation (`evaluate.py`) — every frame

- **illusion NCC** (primary, keep): subject-masked, figure-focused NCC between the
  low-pass (afar) bands of generated vs source. NCC because CLIP/LPIPS collapse on blur.
  `≥0.5` ⇒ hidden figure present.
- **CLIP P(subject)** + P(crayon) (`weights/clip-vit-l`): near recognizability / style drift.
- **RAFT warp-error** + **flicker MAE**: temporal stability.
- **X-CLIP** zero-shot: action coherence.
- Outputs a `[source | afar | generated | afar]` montage mp4 + per-frame CSV + plots + summary.

Current best (τ=0.6, enhanced prompt + deflicker): illusion NCC **+0.81 / 100% present**,
CLIP P(dog) **0.93**, crayon **0.03**, flicker **0.077**, warp-err **0.18**, X-CLIP **0.996**.

---

## 8. What the method does NOT yet do (pointer to PROBLEM.md)

- No mechanism enforces **subject-identity persistence** or **background persistence**
  across the clip — AnimateDiff-v3 is an image model + motion glue, so over 18 s the
  identity and background drift (the metrics above don't yet penalise this).
- The illusion is imprinted on a **single object**; there is no decomposition of the
  source into parts mapped to **multiple scene elements**.
- Prompt engineering is heuristic and was tuned around the demo subject.
- Evaluation has no **semantic gate** (identity/background/coherent-action).
