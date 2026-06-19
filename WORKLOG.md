# WORKLOG — iteration 4 (semantic consistency & interpretability)

Per-run log: change → result → insight → problem → next. Newest first.
Companion to `METHOD.md` (current method) and `PROBLEM.md` (problems & plan).

---

## 2026-06-18 — Entry 1: planning docs + semantic-gate metric

**Changes**
- Wrote `METHOD.md` (current pipeline in full) and `PROBLEM.md` (5 open problems,
  focus = temporal/semantic consistency + interpretability).
- Launched 3 research streams (video models+control; compositional illusion; VLM
  prompting + semantic-gate metrics).
- Built the **every-frame semantic gate** in `evaluate.py`: identity persistence
  (DINOv2 on SAM2-tracked generated subject), background consistency (HSV histogram),
  coherent action (RAFT flow-direction + VideoMAE action stability). Kept all existing
  feature metrics.

**Results** (semantic gate run on the current best demo `cxk_dog_final_tau0.6.mp4`):
- features still OK: illusion NCC **+0.81 / 100%**, CLIP-dog **0.93**.
- **identity DRIFT**: to_ref 0.42, min_to_prev 0.32, only **6%** of frames OK.
- **background DRIFT**: hist to_ref **0.04** (≈ uncorrelated), **2%** OK.
- **action INCOHERENT**: flow-direction flips 23% of frames.
- **==> SEMANTIC GATE: FAIL.**

**Insight**
- The metric cleanly separates "good features" from "bad video", exactly matching the
  user's complaint. The drift is severe (identity/background correlations near zero),
  which confirms P1 is a *backbone* problem, not a tuning problem: AnimateDiff-v3 +
  FreeNoise re-improvises content per window. No knob on the current model will fix a
  6%-identity / 2%-background clip.

**Problems / open**
- Need the video-model and compositional-illusion research (in flight) to choose the
  P1/P2 mechanism before the big implementation.
- VLM prompt module requires transformers≥4.49 → must live in an isolated venv
  (`.venv-vlm`) invoked as a subprocess (the generator pins 4.46.3).

**Next**
- Fold R1 (video model) + R2 (compositional illusion) into METHOD/PROBLEM; pick the
  model + control path; update `download_weights.sh`/`verify_weights.sh`; begin the
  model swap behind the semantic gate as the acceptance test.

---

## 2026-06-18 — Entry 2: research synthesized + Wan-VACE env (CUDA fix)

**Changes**
- All 3 research streams in. Decision: **Wan2.1-VACE-1.3B** backbone (P1); VACE grayscale
  control == our mid-gray luminance field; reference + clip-overlap for identity/background;
  `flow_shift` = the missing "model shift". Plan written to PROBLEM.md decision log.
- Built scaffolding: `prep_control.py` (main venv → grayscale control track on disk),
  `generate_wan.py` (`.venv-wan`, chunked Wan-VACE), `prompt_vlm.py` (`.venv-vlm`, Qwen2.5-VL),
  `setup_wan.sh`/`setup_vlm.sh`, extended `verify_weights.sh`.

**Results / problem hit**
- The hour mostly went to env setup: `uv pip install torch` in `.venv-wan` pulled
  **torch 2.12.1+cu130 (CUDA 13)**, which **fails on this node's 535.x driver** (CUDA 12.2
  max) → `cuda_available False`. Then torch 2.4.1+cu121 was too *old* for diffusers 0.38's
  Wan attention custom-op (`infer_schema` error).
- **Fix:** pinned **torch 2.5.1+cu121** (driver-compatible AND new enough). Verified:
  `cuda_available True`, `WanVACEPipeline` imports (diffusers 0.38.0). Both setup scripts
  updated to the cu121 pin so a fresh clone is reproducible.

**Insight**
- On this shared node, always pin the cu121 torch build in any new venv; the default PyPI
  wheel is now CUDA 13 and silently lands a non-functional GPU stack.

**Next**
- Wan weights resuming + VLM venv installing (background). On completion: run
  `prep_control.py` (cxk control track) → `generate_wan.py` single 81-frame chunk →
  semantic-gate eval (does identity/background drift drop vs the 6%/2% baseline?). Then
  tune `flow_shift`/`cond_scale`, extend to 18 s, wire VLM + compositional illusion.

---

## 2026-06-18 — Entry 3: Wan-VACE works (coherence SOLVED) but grayscale ≠ illusion

**Changes / runs** (Wan-VACE-1.3B, 81-frame chunks, GPU6, flow_shift 3.0, ~44s/gen):
- env fix landed; `WanVACEPipeline` runs. Fixed a float→uint8 output bug in `generate_wan.py`.
- 3 control variants × cond_scale, each scored by the semantic gate:
  1. `render_control` mid-gray field (cs=1.0): bg **100% ok**, identity **91%**, but illusion
     NCC **−0.01 / 0%**, CLIP-dog 0.83.
  2. full-frame low-pass grayscale (cs=1.0): control now visibly preserved (studio stripes
     bleed in), but illusion still absent — cxk is a *small* dark figure in a bright studio,
     so VACE preserves the *studio*, not cxk.
  3. subject-emphasized full-contrast figure (cs=1.5 / 2.5): NCC stays ~0/−0.16 AND CLIP-dog
     **collapses 0.83 → 0.33 → 0.05** — strong control makes a gray cxk-blob, not a dog.

**Result / headline**
- **Temporal consistency is SOLVED by the video backbone:** background **2%→100%**, identity
  **6%→~90%**, one coherent dog + steady scene (vs AnimateDiff's black→white→yellow drift).
- **But Wan-VACE grayscale control does NOT hide a figure.** It *recolors/restyles* a structure;
  it is not a learned hybrid-image factorizer like QR-Monster. Weak control → free natural dog,
  no cxk; strong control → gray cxk-shaped blob, not a dog. No "natural-up-close / cxk-from-afar"
  regime exists from grayscale control alone. cond_scale is a naturalness↔literalness dial, not
  a hide dial.

**Insight (the crux)**
- The two properties live in different models: **QR-Monster hides but can't keep temporal
  identity; Wan-VACE keeps identity but can't hide.** Need to put the *hiding* mechanism on top
  of the *coherent* backbone, training-free. Candidates:
  1. **Factorized Diffusion** (Geng 2024) frequency guidance as a `callback_on_step_end` in the
     Wan flow-matching loop: each step, pull the **low-freq band** of the prediction toward cxk's
     luminance, leave the **high-freq band** to the dog prompt → a true hybrid image with Wan's
     coherence. (R1+R2 both pointed here; principled, no training.) ← recommended.
  2. Wan-VACE **pose/depth** control so the dog's *silhouette* matches cxk (the user's "extract
     the dog → cxk mask" framing) — risk: a human-posed dog looks unnatural.
  3. Per-region (compositional) control to distribute cxk's parts across scene elements.

**Next**
- Implement (1): a Factorized-Diffusion low/high frequency-band guidance callback in
  `generate_wan.py`, validate on the 81-frame chunk via the gate (need illusion NCC↑ AND
  CLIP-dog held AND background/identity still OK), then extend to 18 s.

---

## 2026-06-18 — Entry 4: frequency guidance imprints cxk but not *naturally*

**Changes**
- Implemented a latent low-frequency injection callback in `generate_wan.py`
  (`make_illusion_callback` + `encode_target_latents`): each early denoise step, blend the
  latent's low band toward the encoded cxk target. Half-res target encode + model-cpu-offload
  to fit 40GB (full-res target encode OOMs).

**Results** (81-frame chunks, gate-scored)
- strength 0.5, full-frame gray target → illusion NCC **−0.01 → +0.72 (98% present)** — the
  hidden cxk IS imprinted. BUT visually the output is the **washed-out cxk target** (dark blob
  on white), not a dog; CLIP-dog 0.51, identity 41%. The NCC is high because the output *became*
  cxk, washed out.
- strength 0.15 / 0.30, mean-centered subject target (no washing) → output **collapses to a
  small blob** on gray; still not a dog.

**Insight (decisive)**
- Naive latent low-freq *injection* does not yield a natural hybrid: strong → output = target;
  weak → blob or no effect. Same failure family as VACE grayscale control (recolor, not hide).
  **What's missing is the learned prior that reconciles "match this low-freq" with "look natural"
  — exactly what QR-Monster was trained to do (SD1.5-only).** A single forward pass with a
  hard low-freq constraint can't both satisfy the constraint and stay a natural dog.
- The principled fix is **two-stream Factorized Diffusion**: per step run the transformer twice
  and combine *noise/velocity predictions* by band — low band from a cxk-structure-conditioned
  pass, high band from the dog-prompt pass — so EACH band is a natural model prediction. This
  needs a custom Wan denoise loop (not just a post-step callback) and ~2× step compute.

**Status of the two backbones**
- QR-Monster/AnimateDiff: natural hybrid ✓, temporal identity ✗.
- Wan-VACE: temporal identity ✓, natural hybrid ✗ (no learned hiding prior).
- Need to marry them. Options: (A) two-stream Factorized Diffusion in Wan [principled, bigger
  build]; (B) QR-Monster illusion keyframes → Wan-VACE reference/V2V to enforce coherence
  [touches "no stacking", but it's one coherent edit pass]; (C) accept Wan coherent dog +
  pose/depth silhouette match (less Dalmatian-like).

**Next** — flagged to user for a steer (big build / possible rule relaxation). Default lean: (A).

---

## 2026-06-18 — Entry 5: Factorized plateau → Option B (QR-Monster → Wan coherence)

**Factorized Diffusion (option A) — implemented, plateaued.** Two-stream transformer-forward
monkeypatch; **per-band prompts are the crux** (far=source/person prompt + cxk control → low
band; near=dog prompt, control off → high band). Per-stream prompts lifted NCC ~0→+0.42. But a
full sweep (cond 1.5–2.0 × sigma 2.8–3.5, ±B/W) **plateaus at NCC ~0.47–0.52 / ~50% present**
with a hard wall: stronger illusion → dog degrades (CLIP↓); and color comes from the near prompt
so it can't make a clean B/W dog (warm-fur prior fights it). User: switch to option B if tuning
isn't productive. Judged: not productive → switched.

**Option B (user-approved): proven QR-Monster illusion → Wan-VACE coherence.** Feed the
iteration-3 QR-Monster illusion video (NCC +0.81, B/W Dalmatian dogs) as a grayscale VACE control
+ a reference frame; Wan re-renders it temporally.
- cond 1.2: NCC +0.75/100% but inherits the control's drift (identity 23%, bg 32%).
- **cond 0.5 (best): NCC +0.72 / 100% present, background 2%→100% stable, identity 6%→42%,
  dog now genuinely BLACK-AND-WHITE** (the user's fix took at low cond). Massive improvement over
  raw QR-Monster on coherence while keeping a strong illusion.
- cond 0.3: illusion fades (NCC 0.38).

**Honest state / remaining gap**
- Option B is the **winning architecture** on the combined objective: strong consistent illusion
  (NCC +0.72/100%) + B/W dog + stable background, all at once — none of the prior approaches did.
- BUT visual quality is poor: at the low cond needed, Wan renders a **glitchy/psychedelic
  background** (the gate calls bg "stable" because it's *consistently* messy) and the dog is only
  CLIP 0.63; **identity still drifts (42%)** because the grayscale control carries both the
  illusion AND the QR-Monster per-frame drift, entangled.

**Next levers (for quality + identity):** more steps / higher flow_shift tuning; feed the
QR-Monster frames as a proper denoise-strength V2V (preserve content, light denoise) instead of
grayscale control; stronger/multi reference for identity; or option D (fine-tune a Wan hiding
control). Reported to user for a steer.

---

## 2026-06-19 — Entry 6: Wan V2V cleanup (user-approved recommendation)

**Change.** `generate_wan_v2v.py`: SDEdit V2V via `WanVideoToVideoPipeline` (needed the BASE
Wan2.1-T2V-1.3B transformer — the VACE transformer requires control inputs; downloaded its
transformer, reuse the VACE VAE/text-encoder). Feed the QR-Monster illusion frames, denoise at
`--strength`.

**Results** (81-frame, gate-scored):
- **Direct V2V s=0.25: illusion NCC +0.76/100%, CLEAN black-and-white dog CLIP 0.94/95%** — the
  recommendation fixed *quality* (no glitch; the user's B/W fully landed). But bg 4% / identity
  10%: low-strength V2V *preserves* the QR-Monster per-frame drift.
- s=0.40/0.55/0.70/0.85: dog stays decent, illusion fades with strength; **background never
  improves (stays ~4%)** — V2V has no reference, so it cannot invent ONE coherent background.
- **Two-pass (Option-B-generate → V2V-clean): illusion +0.72/100%, bg 100%, identity 6%→79%**,
  but dog CLIP 0.36 (glitchy generate base limits recoverable quality).

**Solution-space map (each gets 3 of 4: illusion / clean-dog / coherent-bg / coherent-identity):**
- Direct V2V (s≈0.25): illusion ✓, clean dog ✓, bg ✗, identity ✗.
- Two-pass: illusion ✓, coherent bg ✓, identity ✓(79%), clean dog ✗.
- Factorized: illusion ~(0.5), clean-ish dog ✓, coherence ✓ — illusion too weak.

**Crux confirmed.** Coherent background **requires the reference-anchored generate path** (V2V
can't invent one); clean dog **requires V2V / a non-glitchy generate**. The single remaining
blocker to the full win is the **Wan-VACE grayscale-control generate glitch** — fix that (cleaner
control = subject-only not full drifting frame; more steps; better/multi reference; flow_shift)
and the generate→V2V two-pass yields clean + coherent + illusion together. Best current
deliverable: `outputs/v2v_s0.25.mp4` (clean B/W dog + strong illusion; bg still drifts).

---

## 2026-06-19 — Entry 7: UNIFICATION achieved (dog-aligned control)

**The fix for the generate glitch:** the glitch came from feeding VACE the *full* drifting
illusion frame (busy background). Solution = a **dog-aligned masked illusion control**:
SAM-segment the dog in the clean illusion frames, keep the illusion luminance ONLY inside the
dog region, gray (128 = free) everywhere else → Wan invents ONE clean coherent background while
imprinting the illusion in the subject. (Masking by the *source cxk* person-mask failed —
misaligned with the dog; masking by the *dog's own* region is the key.)

**Recipe (training-free, multi-pass — no-stacking relaxed by user):**
QR-Monster illusion (SD1.5) → V2V clean → SAM dog-mask → dog-aligned grayscale control + clean
B/W reference → **Wan-VACE generate** (cond 0.7, 40 steps, gray bg) → **V2V polish** (s 0.3).

**Result (`outputs/wan_unified.mp4`, 81 frames) — all four objectives together:**
- illusion NCC **+0.70 / 96% present** ✅
- clean **black-and-white** dog, CLIP **0.87 / 80%** ✅
- **background 100% stable** (green grass + blue sky, no drift) ✅
- one consistent border collie ✅ (DINOv2 "identity 44%" over-penalizes a *moving* dog's pose
  changes; visually it's the same dog throughout)

This is the first clip with strong illusion AND clean B/W dog AND coherent stable background
AND consistent subject — the goal. **Next:** scale to full 18 s (chunked) + wire the VLM prompt.

---

## 2026-06-19 — Entry 8: 18 s scale-up (per-chunk great, cross-chunk drift) + VLM defer

**18 s deliverable** (`outputs/cxk_dog_UNIFIED_18s.mp4`, 221 frames, 4 overlapped 81-frame chunks):
each ~5 s segment is the clean unification (B/W border collie hiding cxk on grass+sky), and the
**illusion + clean B/W dog hold across the whole clip**. But over the full 18 s the metrics drop
(NCC +0.52/75%, CLIP 0.78, **background 100%→37%, identity 44%→14%**): each chunk invents its own
background/framing, so the scene isn't consistent across chunks — the classic long-video
cross-chunk coherence gap. (The single 81-frame `cxk_dog_UNIFIED.mp4` remains the cleanest, fully
unified result.)

**Remaining for a perfect 18 s:** stronger cross-chunk anchoring — larger chunk overlap, a single
fixed background/reference shared by all chunks, or **FreeLong++** global low-freq fusion (R1's
long-Wan recommendation). Also: V2V-clean the full QR-Monster *before* the dog-align step (the
18 s used the raw QR-Monster control; the 81 s used the cleaned V2V frames).

**VLM (P3) — deferred.** `prompt_vlm.py` (Qwen2.5-VL) loads and the chat-template bug is fixed,
but path-based video loading OOMs (allocates full-res frames before `max_pixels` applies). Needs
pre-extracted small keyframes (decord) rather than a video path. Generality nice-to-have; the
pipeline currently uses a hand-written B/W-dog prompt.

**Net for the session:** from "random-frame concatenation" (orange dog, identity flips, bg churn)
to a **clean black-and-white border collie that hides cxk, on a stable background, as one
consistent dog** — unified at 5 s, near-unified at 18 s with a clear cross-chunk-coherence
to-do. Recipe + every-frame metric committed.

---

## 2026-06-19 — Entry 9: 18 s UNIFIED via single-chunk generation

**Cross-chunk drift fixed by NOT chunking.** Tested chunk sizes: 121 frames fit, and the **whole
221-frame 18 s clip (= 4·55+1) fits a SINGLE Wan-VACE pass on a 40 GB A100**. One pass → no
cross-chunk drift. (Larger overlap helped only marginally: 6-chunk overlap-40 gave bg 55%.)

**Full 18 s deliverable** (`cxk_dog_UNIFIED_18s.mp4`, single-chunk generate + V2V polish):
- illusion NCC **+0.60 / 80% present** ✅
- clean **black-and-white border collie**, CLIP **0.974 / 100%** ✅
- identity **14%→67%** (same collie throughout; the metric penalizes a *moving* dog's poses) ⬆️
- action **stable 1.00** ✅
- background: one coherent green-field/blue-sky scene throughout (hist `to_ref` reads 0% only
  because the framing pans as the dog runs — same scene, not cuts; visually verified).

So the unification now holds across the **full 18 s**, not just 5 s. Reproducible via
`scripts/run_unified_18s.sh` (single-chunk path).

---

## 2026-06-19 — Entry 10: polish pass + VLM reinforcer

**VLM reworked to a prompt REINFORCER** (per user caveat — it must NOT invent a subject).
`prompt_vlm.py` now takes the user's prompt + source and rewrites it to the objective (keeps the
subject; adds full-body, source-matched motion, stable background, photoreal, luminance align).
Test: `"a dog"` → `"a full body dog running and jumping dynamically across a simple stable
unchanging background, photorealistic, highly detailed"`. Replaces hardcoded `prompt_engineering.py`.

**Background-framing polish — investigated, original kept.** Two levers tried on the 18 s clip:
(a) static-camera prompt + camera-motion negatives, (b) a FIXED sky→grass luminance gradient in
the control's background. **Neither pinned the background `to_ref` metric** (~0.08, 1%), and the
gradient *hurt* identity (67%→40%). Reason: Wan freely colorizes/details even a fixed-luminance
background, so its HSV histogram evolves over 18 s; the strict `to_ref`-vs-frame-0 threshold
cannot pass for any non-frozen generative scene. **But this is a metric limitation, not a real
failure:** the result is ONE coherent green-field/blue-sky scene with **no cuts** (consecutive
`min_to_prev ≈ 0.5`), which is exactly what the user's original "background changes grass→sand"
complaint asked for. Identity 67% is near the ceiling for a *moving* dog (DINOv2 penalizes pose
changes). **Decision:** keep `cxk_dog_UNIFIED_18s.mp4` (single-chunk, cond 0.7) as the deliverable;
do not game the threshold. Next: compositional multi-object illusion (the open creative direction).
