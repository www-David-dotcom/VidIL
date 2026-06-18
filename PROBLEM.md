# PROBLEM.md — open problems & plan (iteration 4)

Companion to `METHOD.md`. Each problem: **symptom → evidence → root cause → planned
change → open questions**. Sections marked `[RESEARCH]` are refined by the three
research streams in flight (video models+control / compositional illusion / VLM
prompting + semantic-gate metrics). This file is iterated until the plan is concrete.

The focus of this iteration, in the user's words: **Semantic Consistency and
Interpretability.**

---

## P1 — No temporal consistency (THE priority)

**Symptom.** The output is "a concatenation of adjacently-similar frames", not a video.
Over 18 s: the subject's **identity flips** (black dog → white dog → yellow dog), the
**background changes** (gray → green grass → tan sand), and **pose/motion is random** —
frames are only *positionally* similar.

**Evidence.** `outputs/cxk_dog_final_tau0.6.mp4` sampled at 0/2/4/6/9/12/15/17 s shows a
different-looking dog and a different background in each sample. Current metrics
(illusion NCC, CLIP) do **not** penalise this — they're per-frame and identity-blind.

**Root cause.** SD 1.5 + AnimateDiff-v3 is an **image generator with a 16-frame motion
module**; FreeNoise stitches windows and FreeInit smooths low-freq noise, but nothing
enforces a *persistent identity* or a *persistent background* across 220 frames. The
QR-Monster control is recomputed per frame from the (correctly coherent) mask, but the
*content* the prior paints into the free (gray) regions is re-improvised each window.

**Planned change.** Move to a **video-native diffusion model** with per-frame structural
control and explicit identity/background anchoring. `[RESEARCH: choose Wan2.1-VACE-1.3B
vs CogVideoX-ControlNet vs LTX-Video for a 40 GB A100 / ~18 s; how each carries a
luminance "illusion" control; reference-frame / first-frame anchoring for identity;
flow-matching shift tuning.]` Likely shape:
- generate with a model whose temporal attention is global (DiT video model), not a
  bolted-on 16-frame window;
- **anchor identity**: a fixed reference image / first-frame latent reused across the clip;
- **anchor background**: a single scene latent / reference so the background is one place;
- carry the illusion via a control modality the video model supports (gray/tile/depth/
  brightness via VACE or a ControlNet), or via keyframe illusion + coherent video infill.

**Open questions.** Does the chosen model accept a per-frame luminance control strong
enough to imprint the illusion without breaking coherence? 18 s in one pass vs chained
chunks + interpolation? VRAM at 220 frames (offload/quantize)?

---

## P2 — Illusion crammed onto one object (interpretability)

**Symptom.** All of cxk's features are forced onto the single dog → blurry, ambiguous
"furry blobs" that aren't clearly a dog (and which CLIP fails to flag), while the
background is kept monotone to avoid interfering.

**Evidence.** User inspection + the blob frames in earlier sweeps; the background is
deliberately empty because any background structure fights the single-object imprint.

**Root cause.** The control is a single subject-shaped luminance field → the generator
must explain *all* source structure with one object. cxk's parts (head, black top,
lighter bottom, limbs) don't map naturally onto one dog.

**Key insight (user).** Different source features should be carried by **different scene
elements**: e.g. a white hat → white **clouds**; a dark outfit → a dog's body or a
**shadow**; limbs → branches. The generated scene should be an **interpretable
composite** that collectively reproduces the source's coarse structure, while each
element stays a natural, persistent thing.

**Planned change.** Compositional illusion: `[RESEARCH: source part-decomposition
(SAM2 parts / panoptic / luminance clustering) → assign each part a scene element →
regional control (regional prompting / MultiDiffusion / regional IP-Adapter / attention
masking) combined with the illusion control, training-free.]` Likely shape:
- decompose the source frame into K coarse regions (by luminance band + spatial part);
- a layout/prompt assigns each region a scene element consistent with its luminance
  (dark→dark object/shadow, light→cloud/sky/light fur);
- regional control imprints each region's luminance via its assigned element;
- the assignment **persists across frames** (track regions over time) for P1.

**Open questions.** How many regions before it stops being a coherent scene? How to keep
the region→element map temporally stable? Fully training-free, or a light fine-tune?

---

## P3 — Prompt preprocessing is demo-specific

**Symptom.** `prompt_engineering.py` bakes in subject/background/motion assumptions tuned
around "a dog"; not general.

**Root cause.** Rule-based heuristics + defaults chosen for the demo. The user wants
prompt preprocessing to mean *understanding the source video and composing a good target
prompt for any input.*

**Planned change.** Replace heuristics with a **small VLM** that captions the source
(content, motion, coarse light/dark layout) and proposes a target scene prompt +
compositional layout (feeding P2) + negatives. `[RESEARCH: Qwen2.5-VL / InternVL2 /
MiniCPM-V on 40 GB; video-frame input; structured prompt output.]` Must contain **no**
demo-specific tokens; the demo is just one input.

---

## P4 — No semantic gate in evaluation

**Symptom.** Metrics can't see identity drift, background drift, or random-popping motion;
a blurry blob can pass CLIP.

**Planned change.** Keep the well-tuned feature metrics (illusion NCC, CLIP). **Add an
every-frame semantic gate** `[RESEARCH: subject-identity persistence (DINOv2/CLIP crop
embedding cosine across frames, SAM2-tracked), background consistency (masked-background
embedding/histogram stability), coherent action (RAFT flow smoothness + VideoMAE/X-CLIP
stability)]`, aggregated to a single pass/fail, demo-agnostic. This becomes the primary
driver for P1/P2 tuning.

---

## P5 — Quality / fine-tuning (secondary)

Post-processing beyond deflicker (stabilization, color) and an optional **metric-guided
fine-tune** (e.g. LoRA) if training-free plateaus. Model-based post-processing allowed if
needed. Bounded by time/GPU; only after P1–P4.

---

## Constraints (unchanged)

- gpustat before every GPU run; near-idle GPUs only.
- Functionality/performance first (complexity OK); but **no demo-specific shortcuts**.
- Keep one coherent method; classical post-proc and a single better generator/control are
  fine; don't chain two diffusion generators on each other's output without reason.
- Maintain a **working log** of each run (change → result → insight → next).

---

## Decision log (research complete 2026-06-18)

- [x] **Video model (P1) = Wan2.1-VACE-1.3B** (`WanVACEPipeline`, diffusers ≥0.33, isolated
  `.venv-wan`). Native video DiT (full 3-D attention) → real temporal coherence; fits 40 GB
  (~8 GB). Fallbacks: Wan-VACE-14B (offload), CogVideoX-5B+ControlNet, LTX-Video.
- [x] **Illusion control (P1/P2) = VACE grayscale control video.** VACE's grayscale mode +
  mid-gray(128) inpaint convention is mechanically the *same* as our QR-Monster value field,
  so `silhouette.render_control` output feeds straight in as the per-frame control track.
  `conditioning_scale` is the illusion-strength dial (analog of the old QR scale ~1.55).
- [x] **Temporal fixes (P1):** VACE **reference image** (identity anchor) + **clip-overlap
  conditioning** across 81-frame (4k+1) chunks for 18 s + steady background; **`flow_shift`**
  (the "model shift" we lacked: 3.0@480p) + optional **FreeLong++** spectral fusion.
- [x] **Compositional illusion (P2):** luminance-cluster the source into 3–5 regions
  (k-means on low-pass luma) → per-region grayscale control sub-targets + **cross-attention
  regional prompting** (each region's phrase attends only in its mask) so different scene
  elements (clouds/shadow/branches) carry different source parts. Spatial-mask Factorized-
  Diffusion / MultiDiffusion is the principled engine; SAM2 part-propagation keeps the
  region→element map temporally stable. Build incrementally *after* P1 lands.
- [x] **VLM prompting (P3) = Qwen2.5-VL-7B** (isolated `.venv-vlm`, subprocess → prompt JSON;
  needs transformers≥4.49). Proposes a target scene whose silhouette/luminance/motion match
  the source; emits structured JSON → `enhance_prompt`. No demo tokens.
- [x] **Semantic gate (P4) — DONE:** DINOv2 identity + HSV background + RAFT-flow/VideoMAE
  action, every frame, aggregated to `semantic_gate_pass`. Validated: current demo FAILs
  (identity 6%, background 2%). This is the acceptance test for P1/P2.

## Build order (autopilot)

1. **[downloading]** `.venv-wan` + Wan-VACE-1.3B; `.venv-vlm` + Qwen2.5-VL-7B.
2. **Wan-VACE generator** (`generate_wan.py`, runs in `.venv-wan`): feed `render_control`
   grayscale track + reference frame; chunked 81-frame overlap for 18 s; sweep
   `conditioning_scale`/`flow_shift`. Acceptance = **semantic gate PASS** + illusion NCC held.
3. **VLM prompt** (`prompt_vlm.py`, `.venv-vlm` subprocess) → general source→scene JSON.
4. **Compositional illusion**: region decomposition + per-region control/prompting.
5. Post-proc / optional fine-tune if a metric plateaus.

Each step: gpustat → run → `evaluate.py` every-frame → log to `WORKLOG.md` → commit.
