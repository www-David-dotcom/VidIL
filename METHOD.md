# METHOD.md — current method (iteration 5, `feat/ghost-illusion`)

Precise description of what the system does: objective, math, architecture, algorithms,
operating point. Companion `PROBLEM.md` lists the remaining gaps and the concrete plan to
close them. Keep both in sync with the code and `WORKLOG.md`.

The guiding principle (user, re-affirmed 2026-06-19): **the illusion is the principal
focus, generated holistically.** The whole frame's from-afar (low-frequency) appearance must
reproduce the source's; the subject and background are one collaborating scene, not two
things composited. See `CLAUDE.md` → "Goal & non-negotiables".

---

## 1. Objective

Inputs: source video `V = {x_1..x_T}` (one salient subject, e.g. cxk playing basketball),
text prompt `P` (the up-close content, e.g. "a dog"), illusion temperature `τ ∈ [0,1]`.
Output `V̂ = {ŷ_1..ŷ_T}` with the **same length/fps/resolution** as `V`, such that

```
far  (low-pass / downsample):  L_σ(ŷ_t) ≈ L_σ(x_t)     — WHOLE FRAME, not just the subject
near (full resolution):        ŷ_t ∈ M_θ(P)            — a natural, recognizable scene for P
time:                          {ŷ_t} coherent          — one identity, one scene, no cuts
```

This is the video extension of a **hybrid image** (Oliva–Torralba–Schyns 2006):
`H = L_σ(A) + (B − L_σ(B))`, read as `A` from afar (low-freq) and `B` up close (high-freq).
Here `A` = the source frame's coarse luminance layout, `B` = the prompt scene. Crucially the
far term is over the **entire frame** `L_σ(ŷ_t) ≈ L_σ(x_t)` — the dog, the ground, the sky and
any shadows together reproduce the source's coarse light/dark structure. We never optimize
this explicitly; we steer a pretrained sampler whose components' inductive biases match each
term (a learned hiding ControlNet ⇒ far; a motion module + an identity/scene anchor ⇒ time).

---

## 2. Pipeline (one diffusion pass)

```
source V ─► S  : SAM2 masks ─► soft mid-gray whole-figure value field {c_t}
prompt P ─► P': VLM reinforce (Qwen2.5-VL) → scene prompt + matched negative
           A : one reference SCENE image (SD1.5+QRM on c_0)  ── identity/bg anchor
τ ───────► tau_to_knobs (σ, qrm scale, control_end)
                              ▼
        G : AnimateDiff-v3 + QR-Monster v2 ControlNet (SD1.5) + IP-Adapter(A), one loop
            FreeInit(Gaussian) + FreeNoise(repeat_context)
                              ▼
        restore source fps/length/res ─► luminance deflicker ─► V̂.mp4
                              ▼
        evaluate.py (every frame): whole-frame + masked NCC, open-VQA realness, drift gate
```

Files: `silhouette.py` (S), `prompt_vlm.py`/`prompt_engineering.py` (P'), `generate.py` (G,
incl. the IP-Adapter anchor), `postprocess.py`, `evaluate.py`, `video_io.py`, `cli.py`.
`depth.py` is an optional 2nd ControlNet (off). The Wan modules (`generate_wan.py`,
`generate_wan_v2v.py`, `prep_control.py`) are a **deprecated contrast branch** (§8).

---

## 3. S — whole-figure control signal (`silhouette.py`)

1. **Mask propagation** (`propagate_masks`): SAM 2 video predictor (`sam2_hiera_base_plus`),
   seeded by a central box (or `--point`) on frame 0, propagates a temporally-coherent binary
   subject mask `m_t` per frame (memory bank → no mask flicker). For cxk the seed box is the
   central column `(0.2,0.05,0.8,0.98)` so `m_t` covers his **whole vertical figure** — this
   large footprint is what makes the illusion whole-frame, not a small blob.
2. **Soft mid-gray value field** (`render_control`), per frame `t`:
   - feathered alpha `α_t = blur(m_t, feather=4) ∈ [0,1]` (no hard outline);
   - signed luminance `v_t = clip((gray(x_t) − median)/half_spread, −1, 1)` inside the mask
     (median-centered ⇒ zero-DC ⇒ relative dark/light *structure*, not a bright blob);
   - `b_t = (1−value_strength)·(+1) + value_strength·v_t`, `value_strength≈0.9`;
   - `c_t = 128 + amplitude·α_t·b_t`, `amplitude≈105/127`, then Gaussian low-pass `σ`.

   QR-Monster reads mid-gray(128) as "free / let the prompt decide" and pulls a pixel
   dark/light by its distance from 128. So a strong, low-blur, median-centered real-luminance
   field over cxk's whole figure makes his coarse structure legible from afar (the Dalmatian
   black-top/light-bottom effect) while gray elsewhere lets `P` paint the rest of the scene —
   which, conditioned by the prompt to be a *complete* scene, also lands in the far band.

**Non-negotiable:** the value field is **not** masked down to the generated subject (that
regression killed the illusion in the Wan branch — §8). The control covers the source figure
footprint; the surrounding scene is governed by the prompt + the anchor, not blanked.

---

## 4. G — controlled generation (`generate.py`)

One `AnimateDiffControlNetPipeline` (diffusers 0.30.3), single sampling loop:

- **SD 1.5** latent prior — scene content from `P` via cross-attention.
- **AnimateDiff v3** `MotionAdapter` — temporal self-attention in the UNet; native 16-frame
  window. `_patch_freenoise_for_v3` guards the v3 mid-block (no `motion_modules`).
- **QR-Monster v2** ControlNet — the *learned hybrid-image factorizer*: imprints `c_t`'s
  coarse luminance as residuals so the far band matches while the near band stays natural.
  This learned prior is the one component that reliably hides; no video model has its
  equivalent (§8). Conditioning scale `s(τ)`, active for the first `e(τ)` of steps.
- **IP-Adapter (identity/scene anchor, NEW)** — a single fixed reference *scene* image `A`
  (a dog in a natural scene, generated once with SD1.5+QRM on `c_0`) is injected every frame
  via `load_ip_adapter`/`set_ip_adapter_scale(λ_ip)`. It biases appearance toward one
  breed/colour AND one background across all 220 frames → directly attacks identity drift
  (black→white→yellow) and background drift (grass→sand) **without a second model / pass**.
  `λ_ip≈0.4–0.7` anchors without overriding the ControlNet structure (tuned by the gate).
- **Scheduler** DDIM (linear β, `clip_sample=False`, `timestep_spacing=linspace`).
- **FreeInit** (`method="gaussian"`, 3 iters, D₀=0.25): re-initialises the latent noise's
  low-freq band across the whole clip each iter → global coherence / steadier scene. ~3×.
- **FreeNoise** (`context_length=16, context_stride=2, noise_type="repeat_context",
  weighting_scheme="pyramid"`): overlapping-window denoising with a shared noise block →
  ~220 frames at ~constant memory. CPU generator (FreeNoise requirement).

**τ → knobs** (`tau_to_knobs`, linear): `σ = 8→3`, `qrm_scale = 1.0→1.92`,
`control_end = 0.55→0.88`. Operating point τ=0.6 → σ=5, scale≈1.55, control_end≈0.75;
steps=28, CFG=7.5, ≥512 px. Memory: VAE slice+tile + `expandable_segments:True` ⇒ ~20 GB
for 221 frames on a 40 GB A100.

**Why this satisfies the objective.** Far term: QR-Monster on the whole-figure field. Near
term: SD1.5 + the scene prompt. Time term: AnimateDiff + FreeNoise (smoothness) **and** the
IP-Adapter anchor (a fixed identity + scene the windows cannot re-improvise).

---

## 5. P' — prompt reinforcement (`prompt_vlm.py`, `prompt_engineering.py`)

The prompt must request a **complete natural scene whose coarse luminance can match the
source**: a full-body subject filling the source-figure footprint, source-matched motion (so
the natural pose aligns with the figure), and a **rich, coherent natural background** (NOT a
"still"/"simple/uncluttered" one — that misread caused the flat-vector look). Matched negative
forbids drift (scene cut, montage, identity flip, flicker) but **not** background richness.

- `prompt_vlm.py` (Qwen2.5-VL-7B, `.venv-vlm` subprocess): a general source→scene
  *reinforcer* — keeps the user's subject, reads the source keyframes for motion + coarse
  light/dark layout, emits a refined prompt + negative as JSON. **No demo-specific tokens.**
- `prompt_engineering.py`: dependency-free fallback (same objective, deterministic rewrite).
  Its `motion_from_masks` aligns motion verbs to the source silhouette.

---

## 6. Post-processing (`postprocess.py`)

Luminance deflicker (per-frame gain toward a rolling-mean brightness, clamp [0.85,1.15]) — on
by default; halves flicker MAE at ~no realness cost. Optional MKL temporal colour (opt-in;
washes the subject when matched to the temporal mean, so off). Classical CV, not a model pass.

---

## 7. Evaluation (`evaluate.py`) — every frame

- **illusion NCC** — low-pass+downsample both frames (the from-afar percept), zero-mean NCC.
  Two variants: **figure-masked** (primary; validated to match perception — final 0.81 >
  illusion-losing UNIFIED 0.59) and **band-pass whole-frame** (holistic "does the *entire*
  blurred frame trace the source", gradient-removed — final +0.30/52% > fractured UNIFIED
  +0.06/0%). NB: *raw* whole-frame NCC is gradient-dominated and misranks (UNIFIED 0.38 >
  final 0.17), so the whole-frame metric subtracts the global gradient. NCC, not CLIP/LPIPS
  (deep features collapse on blur). `masked ≥0.5`, `whole ≥0.2` ⇒ present.
- **Open-VQA realness (NEW)** — Qwen2.5-VL asked open-endedly "what is the main subject?" on
  keyframes; a frame passes only if the free-form answer names the subject. Replaces the
  binary CLIP P(subject) (which rated UNIFIED's fluffy blobs 0.97). CLIP P(subject)/P(crayon)
  kept as a cheap secondary signal.
- **Temporal/semantic gate** — RAFT warp-err + flicker MAE; DINOv2 subject-identity
  persistence; HSV background consistency; VideoMAE/X-CLIP + flow-direction action coherence.
- Writes `[source | afar | generated | afar]` montage mp4 (NCC burned in) + per-frame CSV +
  plots + summary. Tuning objective: **whole-frame NCC × open-VQA realness**, on a short
  sub-clip with FreeInit ON, confirmed on the full clip.

Reference points (subject-masked NCC): `final_tau0.6` +0.81 / 100% present, CLIP-dog 0.93
(whole-frame NCC + VQA realness to be measured as the new baseline); `UNIFIED_18s` +0.59 /
80%, min −0.39 (illusion lost — see §8).

---

## 8. Deprecated contrast branch — Wan-VACE multi-pass (kept only as a lesson)

`generate_wan.py` / `generate_wan_v2v.py` / `prep_control.py` and `scripts/run_unified_18s.sh`
implement a 5-pass recipe (QRM illusion → V2V clean → SAM **dog-mask** → Wan-VACE generate →
V2V polish). It SOLVED temporal coherence (Wan is a video DiT with global 3-D attention) but:
(a) **lost the illusion** — Wan-VACE grayscale control *recolours* structure, it is not a
learned hiding prior; latent low-freq injection and two-stream Factorized Diffusion in Wan
both plateaued (NCC ≈0.5) because the illusion lives in a learned image prior Wan lacks; and
(b) **fractured subject/bg** — masking the illusion to the dog left the bright background free
to fight the source's dark-figure layout (whole-frame NCC collapses). Conclusion, now encoded
in §3–§4: keep the hiding mechanism (QR-Monster, whole-frame) on the SD side; add coherence
on the same side (IP-Adapter anchor) rather than swapping to a backbone that cannot hide.

Research basis: Factorized Diffusion (Geng/Park/Owens, CVPR'24, 2404.11615) — hybrid images
by composite noise `ε = L_σ(ε_A) + (ε_B − L_σ(ε_B))`, incl. "inverse hybrids" (fix one
component from a real image, generate the rest). It works best in **pixel space** with **high
sample variance**; in a latent video DiT it degrades — consistent with the Wan plateau. It is
the principled statement of our far term; QR-Monster is its reliable learned realization.
