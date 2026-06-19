# PROBLEM.md — open problems & plan (iteration 5)

Companion to `METHOD.md`. Format per problem: **symptom → evidence → root cause → planned
change → open questions**. This iteration's mandate (user, 2026-06-19): make the **illusion
the principal focus**, generate the scene **holistically** (subject+background collaborate),
keep backgrounds **rich but coherent** ("no drift" ≠ "still"), and judge realness by
**open-ended VQA**, not a classifier. Build on the proven whole-frame QR-Monster illusion; do
**not** swap to a Wan backbone that cannot hide (METHOD §8).

Why the last two demos missed (proven by frame inspection + metrics 2026-06-19):
- `final_tau0.6` (whole-frame QRM): illusion **strong** (NCC 0.81, cxk legible from afar) but
  identity/background **drift** over 18 s and some up-close frames are ambiguous blobs.
- `UNIFIED_18s` (Wan 5-pass): coherent but illusion **weak** (NCC 0.59, min −0.39 — cxk not
  legible: the bright grass/sky fights the dark-figure layout), **fractured** real-dog-on-flat-
  lawn, and fluffy artifacts that CLIP still rated P(dog)=0.97.

---

## P0 — Evaluation can't see the two things the user cares most about (enabling fix)

**Symptom.** (a) Illusion NCC is only subject-masked, so a frame with a great masked match but
a bright bg fighting the whole-frame layout still scores high. (b) Realness is a binary CLIP
classifier that rates fluffy blobs 0.97.

**Evidence.** UNIFIED: masked NCC 0.59 but whole-frame legibility absent; CLIP-dog 0.974 on
blob frames the user calls "unidentifiable".

**Finding (measured 2026-06-19).** Raw whole-frame NCC is **gradient-dominated** and misranks:
it scored UNIFIED (+0.38) ABOVE final_tau0.6 (+0.17) because UNIFIED's bright-sky/dark-ground
matches the source's gross top/bottom gradient — not cxk. Removing the global gradient
(**band-pass** whole-frame NCC) ranks correctly: final_tau0.6 **+0.30 / 52% present** vs the
fractured UNIFIED **+0.06 / 0%**. So the holistic metric must be the band-pass, and the
figure-**masked** NCC remains the validated primary (final 0.81 > UNIFIED 0.59).

**Planned change.** [DONE]
1. Add a **band-pass whole-frame NCC** (gradient removed) alongside the masked one in
   `illusion_and_flicker`; report both. Masked NCC stays the primary "cxk legible" gate;
   band-pass whole-frame is the "whole frame collaborates" gate. (Raw whole-frame NCC dropped
   as a gate — it misranks.)
2. Add an **open-VQA realness** pass: Qwen2.5-VL (`.venv-vlm` subprocess, reuse `prompt_vlm`
   infra) asked open-endedly "What is the main subject of this image? Answer in 1–3 words."
   on N keyframes; frame passes iff the answer names the subject (substring/synonym match).
   Surface `vqa_realness_frac`. Keep CLIP P(subject)/P(crayon) as a cheap secondary.
3. Tuning scalar becomes **whole-frame NCC × vqa_realness** (replacing NCC × CLIP).

**Open questions.** VQA latency (batch keyframes, ~16/clip); synonym list per subject.

---

## P1 — Whole-frame illusion must be strong AND the background must collaborate (THE focus)

**Symptom.** When the background is "free", its luminance fights the source's coarse layout,
so the *whole-frame* far percept doesn't read as cxk even when the figure does.

**Evidence.** UNIFIED's bright grass/sky → whole-frame cxk illegible. `final_tau0.6` works
because the whole-figure field + a scene prompt put dark/light in the right coarse places.

**Root cause.** The illusion was treated as a subject-only imprint; the background was either
blanked (gray) or freely generated, never *enlisted* to carry source luminance.

**Planned change.**
1. **Whole-figure control, never subject-masked-to-output** (METHOD §3) — revert the Wan
   dog-mask regression; keep the large cxk-footprint field.
2. **Background collaborates by construction:** the scene prompt + reference anchor describe a
   scene whose coarse luminance *matches* the source — a dark animal mass where cxk is dark, a
   lighter surround (sky/ground/haze) where he is light. Optionally extend the value field with
   a gentle **whole-frame** (un-masked) low-freq term from the source so even the surround is
   nudged toward the source's coarse light/dark — tune so it never imposes a literal scene.
3. Re-tune the operating point against **whole-frame** NCC (sweep `qrm_scale`, `σ`,
   `control_end`, and the new whole-frame term on a short sub-clip).

**Open questions.** How strong can the whole-frame term be before the near percept reads as
the source rather than the dog? (This is the τ trade-off, now measured whole-frame.)

---

## P2 — Interpretability: a clearly recognizable natural subject, no fluffy blobs

**Symptom.** Some frames are ambiguous furry masses, not a clear dog (both demos).

**Root cause.** (a) SD1.5 fidelity ceiling; (b) over-strong control in some frames mushes the
subject; (c) the binary metric never penalized it, so tuning never optimized against it.

**Planned change.**
1. Drive control strength by the **open-VQA realness** gate (P0): pick the operating point /
   per-τ schedule that keeps every frame's free-form answer = the subject.
2. Tighten the prompt/negative for a single, full-body, photoreal subject; ensure the anchor
   image `A` is itself a clean, clearly-recognizable subject (regenerate `A` until VQA-clean).
3. Stretch (only if SD1.5 plateaus on realness): an SDXL QR-Monster keyframe for fidelity, or
   a light final refine — measured, single-pass, must not drop whole-frame NCC.

**Open questions.** Does IP-Adapter anchoring (P3) already remove most blob frames by fixing a
clean appearance? (Measure realness with/without the anchor.)

---

## P3 — Temporal/semantic coherence without sacrificing the illusion or freezing the bg

**Symptom.** Over 18 s `final_tau0.6` flips identity (black→white→yellow) and background
(grey→green→tan); the clip is positionally-similar frames, not one scene.

**Evidence.** Semantic gate on `final_tau0.6`: identity 6%, background 2% OK.

**Root cause.** SD1.5+AnimateDiff is an image model + a 16-frame motion module; FreeNoise/
FreeInit smooth noise but nothing *anchors* one identity or one scene; each window
re-improvises content in the gray (free) regions.

**Planned change.** **IP-Adapter identity/scene anchor** (METHOD §4): one fixed reference
*scene* image fed every frame (`load_ip_adapter`/`set_ip_adapter_scale`, native in 0.30.3;
`weights/ip-adapter`). Locks breed/colour AND background appearance across all frames —
single sampling loop, no extra pass. Sweep `λ_ip≈0.4–0.7` on the gate (identity↑, background↑
while whole-frame NCC held). Keep FreeInit+FreeNoise; consider FreeLong-style global low-freq
fusion for 18 s if drift persists. **Coherence is "no cuts/flips", not a frozen scene** — the
anchored background may still move/parallax naturally.

**Open questions.** Does IP-Adapter fight the ControlNet at the scale needed for identity? Does
anchoring the *background* over-stabilize motion (looks static)? Reference image source —
generate one from `c_0`, or the medoid generated frame.

---

## P4 — Prompt preprocessing: general (no demo tokens) and "no drift" ≠ "still background"

**Symptom.** `prompt_engineering.py` bakes in demo defaults ("grassy lawn, blue sky, trees")
and forces a "simple, stable, scene-complete background" — which produced the flat-vector look
and is the literal "still background" the user did NOT ask for.

**Planned change.**
1. Wire the **VLM reinforcer** (`prompt_vlm.py`, Qwen2.5-VL, `.venv-vlm` subprocess) into the
   CLI as the default prompt path; keep `prompt_engineering.py` as the offline fallback.
2. Re-word both toward a **rich, coherent natural background** (remove "simple/uncluttered/
   stable"); keep only anti-**drift** negatives (scene cut, montage, identity flip, flicker).
3. Remove demo-specific defaults; the subject/scene come from the user prompt + source.

**Open questions.** VLM keyframe loading OOM (use pre-extracted small frames, not a video
path). Subprocess JSON contract already exists (`scene_to_prompt`).

---

## Constraints (unchanged)

- gpustat before every GPU run; near-idle GPU with ≥25 GB free.
- Functionality/performance first (complexity OK); **no demo-specific shortcuts**.
- One coherent pipeline / single sampling loop; IP-Adapter, a 2nd ControlNet, and classical
  post-proc are not "stacking". Do **not** revive the Wan 5-pass chain.
- Maintain `WORKLOG.md` per run: change → result → insight → next.

## Build order (autopilot)

1. **P0 eval upgrade** — whole-frame NCC + open-VQA realness in `evaluate.py`; re-score the two
   existing demos to set the true baseline (whole-frame NCC, VQA-realness) before changing G.
2. **P1 whole-figure illusion** — confirm whole-figure control reproduces `final_tau0.6`'s
   illusion; add the optional whole-frame low-freq term; re-tune τ knobs on whole-frame NCC.
3. **P3 IP-Adapter anchor** — add to `generate.py`; sweep `λ_ip`; gate on identity+background
   up, whole-frame NCC held. This is the headline coherence fix.
4. **P2 realness** — VQA-gated strength schedule; clean anchor; (stretch) SDXL/ refine.
5. **P4 prompt** — VLM reinforcer wired in; "no drift" wording; demo tokens removed.

Each step: gpustat → run on a short sub-clip → `evaluate.py` every-frame → log to `WORKLOG.md`
→ commit. Acceptance = whole-frame illusion NCC held high **and** VQA-realness ≈100% **and**
identity/background drift gate materially improved over `final_tau0.6`, on the full 18 s clip.
