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
