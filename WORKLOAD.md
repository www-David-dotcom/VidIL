# Workload

## 0. Expected Results

**Inputs**

| Input | Concrete value | Notes |
|---|---|---|
| `source.mp4` | 5 s clip of Cai Xukun playing basketball, 24 fps, 512×512 | Dribbling low, jumping for a shot at t≈2.8 s, landing at t≈4.2 s. The "鸡你太美" meme clip. Provides **motion and silhouette**, not appearance. |
| `reference.jpg` | A black-and-white dotted Dalmatian | A dotted-fur reference domain. Provides **appearance and semantic domain**, not motion. |
| Text prompt `P` | `"a black-and-white dotted dog playing, running, jumping outdoors"` | Optional; describes the semantic domain the output should inhabit. If it's not provided, the system should choose the most appropriate scenario itself on inference.|
| Hiddenness α | `0.5` | Knob in [0, 1]: low = CXK is barely traceable in the dog's motion, high = CXK's pose dominates and the dog looks contorted. |

**Output the system produces**

`output.mp4` — same length, fps, and resolution as input. Every frame is **both** a Dalmatian doing something a Dalmatian would plausibly do, **and** an encoding of CXK's basketball pose at that instant — simultaneously.

**Expected dual perception**

| Look at output... | What the viewer sees |
|---|---|
| At normal viewing distance | A Dalmatian running, jumping, and playing in a coherent self-consistent way — looks like a normal short video of a happy dog |
| Standing 3 m back, squinting, or downsampled to 64×64 | Cai Xukun playing basketball — dribbling, jumping for a shot, landing |

This is the same dual-reading idea as a static dotted-fur hidden-image illusion, now extended to **motion**: the dog's pose and trajectory across the video silently encode CXK's basketball moves, while at each instant the dog still looks like a dog doing dog things.

**Expected temporal behaviour**

| Event in `source.mp4` (CXK's motion) | What `output.mp4` shows at that timestamp |
|---|---|
| t=0.0 s — CXK standing, holding ball at hip | Dog standing on all fours, attentive, head slightly lowered toward something in front of it |
| t=1.5 s — CXK bouncing the ball low | Dog in a play-bow stance, front paws low to the ground — silhouette echoes CXK's bent posture |
| t=2.8 s — CXK jumps, arms raised for shot | Dog mid-leap, body extended vertically, front paws stretched upward — silhouette echoes CXK's vertical body + raised arms |
| t=3.5 s — peak of CXK's jump | Dog at the apex of its leap, fully airborne, body elongated |
| t=4.2 s — CXK lands | Dog landing front-paws-first, body compressing |

**Two coupled constraints that must both hold at every frame**

1. **Semantic coherence of the reference domain (per-frame).** Each frame must read as *a real dog doing a real dog thing*, not as a contorted blob shaped like a human. A standalone observer looking at any single frame in isolation should describe it as "a Dalmatian playing." Enforced by the reference branch (IP-Adapter on the Dalmatian + prompt) and by per-frame reference-similarity loss `L_ref`.
2. **Silhouette correspondence with the source (per-frame, but coupled across frames).** The dog's pose and position at frame *t* must be one whose low-frequency silhouette aligns with CXK's silhouette at the same frame *t*. Enforced by the structure-conditioning branch (subject mask + depth + edges + low-frequency luminance from the source) and by structure-fidelity loss `L_struct`.

The trick the model must find: among all plausible "dog playing" poses, pick the one whose blurred silhouette matches "CXK at this instant." The space of plausible dog poses is large enough that there is usually a member that satisfies both constraints without breaking either.

**Semantic-temporal consistency (the part a per-frame baseline cannot do)**

The dog must be **the same dog** for the whole clip — the same fur-spot pattern, body proportions, collar, surroundings, lighting. When CXK dribbles for 2 seconds, the output must show *one* Dalmatian doing *one* continuous play-bow-to-leap motion for 2 seconds, not a freshly-resampled new dog every frame. This is what the keyframe + RAFT-flow temporal module (teacher) and the trained motion adapter (student) provide; a naive per-frame baseline would shimmer into a different dog every frame.

**How the demo reel proves the effect to a viewer**

Each output clip is played twice in sequence:

```
┌──────────────────────┐     ┌──────────────────────┐
│                      │     │ [pixelated 64×64]    │
│  output.mp4 normal   │ ──► │  same video,         │
│  (looks like a dog)  │     │  downsampled         │
│                      │     │  (CXK emerges)       │
└──────────────────────┘     └──────────────────────┘
        Pass 1                    Pass 2 (the reveal)
```

If a viewer says *"Wait — that was Cai Xukun playing basketball the whole time?"* after Pass 2, the system worked. The human study measures exactly this reaction on a 5-point Likert scale across α ∈ {0.2, 0.4, 0.6, 0.8}.

**Generalisation: source content is not restricted to a person**

The CXK→Dalmatian example uses a single human subject, but the system is general. The source video can contain any combination of subjects (one person, multiple people, a person plus a dog, an animal alone) and any background scene features (a fountain, a moving car, a distinctive skyline). The structure-extraction module produces a 5-channel stack (subject masks + depth + edges + low-frequency luminance + optional face landmarks if a face is detected) that captures all of this generically. The reference image can likewise be any visually-rich domain — a creature, a scene, an object collection, a texture.

| `source.mp4` content | `reference.jpg` | Intended output |
|---|---|---|
| CXK playing basketball (canonical) | A Dalmatian | Dalmatian playing whose motion silhouettes CXK's basketball moves |
| Teammate walking through a park | Dense forest scene | Forest where trees and shadows arrange to suggest a walking figure across frames |
| Two people shaking hands | A bowl of fruit (Arcimboldo style) | Fruit composition that re-arranges across frames to encode the handshake |
| A dog running across a yard | Coral reef with fish | Reef where fish-clusters track the dog's silhouette across the run |
| A person waving + a passing car | Fireworks at night | Firework bursts whose bright patterns trace both the waving arm and the car's trajectory |

---

## 1. Model Architecture

**Approach: hybrid teacher–student.** Two complementary methods built in parallel; both are course-worthy, the second is more ambitious and depends loosely on the first.

| | **Teacher (training-free)** | **Student (trained)** |
|---|---|---|
| Generator | PTDiffusion (CVPR 2025, SD 1.5) on keyframes + RAFT optical-flow warping + low-strength SD 1.5 img2img refinement on intermediates | A trained **Hidden-Illusion Conditioner** — a ControlNet-style adapter wrapping AnimateDiff (SD 1.5 + motion-adapter-v1-5-3); single-pass per clip |
| Inference cost | ~5 min / 10-sec clip on one A100 (sequential keyframes + flow) | ~20 sec / 10-sec clip on one A100 (one pipeline call) |
| Compute on 48× A100 | Trivial; mostly used for data factory (Person A) and ablation sweeps (Person C) | Adapter training: ~6–12 h on 8× A100. Multiple training runs (hyperparam search) in parallel: ~48 GPU-days total |

Why hybrid: the teacher is the safety net (guaranteed result if the student under-trains), the student is the headline. Both go into the final report; the comparison itself is the contribution.

**Base for everything: SD 1.5** (`stable-diffusion-v1-5/stable-diffusion-v1-5`). Picked because (1) PTDiffusion uses it natively, (2) AnimateDiff motion adapter is best-supported here, (3) latent space is shared end-to-end so the student can be trained against teacher latents directly. **Stretch upgrade to SDXL** (motion adapter `guoyww/animatediff-motion-adapter-sdxl-beta`) is reserved for Person B if Week-2 milestones are met; do not start there.

---

### Framework

```
              ┌────────────────────────────────────────────────────────────┐
              │                       Person A                              │
              │            Teacher Pipeline + Data Factory                  │
              │                                                              │
   x_t  ─────►│ MediaPipe (landmarks) ┐                                     │
              │ SAM 2 (silhouette)    │── S(x_t) per-frame structure stack   │── S(x_t)
              │ MiDaS / DPT (depth)   │                                       (5 channels)
              │ Canny + low-freq blur ┘                                     │
              │                                                              │
              │ RAFT flow F_{t→t+1}                                          │── F_t
              │                                                              │
              │ PTDiffusion(SD 1.5; ref=R, prompt=P, α)  on keyframes        │
              │ Flow warp + 0.15-strength img2img refine on intermediates    │── ŷ_t^teacher
              └────────────────────────────────────────────────────────────┘
                                              │
                                              ▼  (50k–200k triplets)
              ┌────────────────────────────────────────────────────────────┐
              │                       Person B                              │
              │              Student Model + Training                       │
              │                                                              │
              │  Hidden-Illusion Conditioner (adapter)                       │
              │    Inputs:  S(x_t) stack, IP-Adapter(R), α scalar            │
              │    Backbone: AnimateDiff (SD 1.5 UNet + motion adapter v3)   │
              │    Loss:    L_recon + λ_temp L_temporal + λ_ref L_clip_dino  │
              │    Trained on Person A's triplets                            │
              │                                                              │
              │  Output: ŷ_t^student in a single pipeline call               │
              └────────────────────────────────────────────────────────────┘
                                              │
                                              ▼
              ┌────────────────────────────────────────────────────────────┐
              │                       Person C                              │
              │       Evaluation + Baselines + Human Study                  │
              │                                                              │
              │  Metrics: 6 axes (structure / reference / temporal)          │
              │  Baselines: AdaIN, per-frame ControlNet+IPA, AnyV2V+QR-Mon   │
              │  Ablations: α sweep, structure-map type, w/o temporal refine │
              │  Human study: AB Likert                                     │
              └────────────────────────────────────────────────────────────┘
```

---

## 1.1 Environment

**We manage the Python environment with [`uv`](https://docs.astral.sh/uv/), not conda or plain pip.** All dependencies — runtime, dev, optional — live in a single [`pyproject.toml`](pyproject.toml) at the project root. There is no `environment.yml` and no `requirements.txt`.

**Why uv:** it's ~10× faster than pip, produces a single deterministic lockfile (`uv.lock`) we can commit, manages the `.venv/` automatically, and works identically on local machines and on the cluster.

**Setup on each machine (local + every cluster node):**

```bash
# 1. Install uv (one-time)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. From the project root: install everything
uv sync                           # creates .venv/ and installs pyproject.toml deps + dev group
```

**Daily usage:**

```bash
uv run python -m src.pipeline --teacher ...      # run the teacher
uv run accelerate launch -m src.student.train    # launch student training
uv add diffusers                                 # add a runtime dep
uv add --group dev ipython                       # add a dev dep
uv remove streamlit                              # remove a dep
uv lock --upgrade                                # bump everything to latest compatible
```

**Rules:**

- **All three teammates edit `pyproject.toml` only via `uv add` / `uv remove`** — never hand-edit. This keeps `uv.lock` in sync.
- **Commit `pyproject.toml` AND `uv.lock`** so the cluster reproduces the local environment byte-identically.
- **SLURM scripts source `.venv/bin/activate`** and then call `uv run ...` (see `scripts/launch_*.sh`).
- **Heavy / source-installed deps** (SAM 2, Grounding DINO, vendored PTDiffusion, vendored AnyV2V) are NOT in `pyproject.toml`; they are pulled by `scripts/install_extras.sh` from upstream git repos.

---

## 2. Dataset

Source videos are deliberately general — the hidden subject can be a person in
motion, an animal, an object, or a multi-subject scene (§0). Faces are one
subset, not the focus.

**Source videos (training + eval pool)** — normalized to 512×512, 24 fps, 5–10 s clips.

| Family | Source | Notes |
|---|---|---|
| Human action / sports / dance | UCF101, Kinetics-700 (subset), AIST++ | whole-body motion; closest to the canonical CXK basketball case; strong silhouette/pose signal |
| Animal / object / scene video | DAVIS, YouTube-VOS | clean subject masks for animals, objects, and scenes — matches the §0 generalization table |

**Reference images**

| Use | Source | Notes |
|---|---|---|
| Scene references | [`ljnlonoljpiljm/places365-256px`](https://huggingface.co/datasets/ljnlonoljpiljm/places365-256px) | Filter `town`, `forest_*`, `street`, `field_*`, `mountain_*` categories — scene source pool |
| High-aesthetic refs | [`laion/aesthetics_v2_4.75`](https://huggingface.co/datasets/laion/aesthetics_v2_4.75) | Hand-pick ~30 |
| Arcimboldo / dotted-dog refs | Generated with FLUX.1-dev | ~30 candidates, hand-pick 10 |

**Total final reference set: 50 hand-curated images at 1024×1024**, committed in the repo.

**Final eval set: 30 (source video × reference image) pairs**, spanning the general source families (frozen by `scripts/make_eval_pairs.py`).

---

## 3.  Pretrained weights

```
SD 1.5 base ─────────► stable-diffusion-v1-5/stable-diffusion-v1-5  (~4 GB fp16)
                        v1-5-pruned-emaonly.ckpt for PTDiffusion compatibility

Motion adapter ────────► guoyww/animatediff-motion-adapter-v1-5-3   (~1.7 GB)
                        guoyww/animatediff-motion-adapter-sdxl-beta  (stretch upgrade)
                        wangfuyun/AnimateLCM                         (4-step distill fallback)

ControlNet (teacher) ──► monster-labs/control_v1p_sd15_qrcode_monster
                        lllyasviel/control_v11p_sd15_softedge
                        lllyasviel/control_v11f1p_sd15_depth
                        lllyasviel/control_v11p_sd15_openpose
                        Custom student adapter trained from scratch (Person B)

IP-Adapter ────────────► h94/IP-Adapter           (ip-adapter-plus_sd15.bin)
                        h94/IP-Adapter-FaceID    (optional — face subset only; main path uses plain IP-Adapter)

Structure tools ──────► MediaPipe Face Landmarker (face_landmarker_v2_with_blendshapes.task)
                        facebook/sam2-hiera-base-plus (video segmentation)
                        intel/dpt-hybrid-midas        (depth, fast)
                        princeton-vl/RAFT             (raft-things.pth)

Eval encoders ────────► openai/clip-vit-large-patch14
                        facebook/dinov2-base
                        laion/CLIP-ViT-bigG-14       (for OpenCLIP reference score, optional)
```

Total disk: ~25 GB. Single shared cache.

---

## Repository layout

```
project-root/
├── README.md
├── WORKLOAD.md                       (this file)
├── environment.yml                    (python=3.10, torch=2.3, diffusers=0.30+,
│                                       transformers=4.44, peft=0.12, accelerate=0.33)
├── requirements.txt
├── configs/
│   ├── teacher.yaml
│   ├── student.yaml
│   └── eval.yaml
├── data/
│   ├── references/                    (50 curated scene images, committed)
│   ├── eval_pairs.json                (30 frozen video×reference pairs, committed)
│   ├── source_videos/                 (gitignored — pulled via scripts/)
│   └── training_triplets/             (gitignored — produced by Person A on cluster)
├── src/
│   ├── structure/                     (Person A)
│   │   ├── landmarks.py               MediaPipe
│   │   ├── silhouette.py              SAM 2
│   │   ├── edges.py                   Canny + HED + low-freq
│   │   ├── depth.py                   MiDaS / DPT
│   │   └── stack.py                   produces 5-channel S(x_t)
│   ├── teacher/                       (Person A)
│   │   ├── ptdiffusion/               vendored from XiangGao1102/PTDiffusion
│   │   ├── keyframe.py                keyframe scheduling
│   │   ├── refine.py                  flow-warp + low-strength img2img
│   │   ├── pipeline.py                end-to-end teacher
│   │   └── data_factory.py            distributed PTDiffusion run for triplet generation
│   ├── flow/                          (shared, owned by Person A)
│   │   ├── raft.py                    flow estimator
│   │   └── warp.py                    softmax-splat warp
│   ├── student/                       (Person B)
│   │   ├── conditioner.py             Hidden-Illusion Conditioner adapter (the trained model)
│   │   ├── losses.py                  L_recon, L_temporal, L_ref
│   │   ├── train.py                   accelerate-launched DDP training
│   │   ├── inference.py               single-call student inference
│   │   └── configs/                   model + training config files
│   ├── eval/                          (Person C)
│   │   ├── metrics/
│   │   │   ├── structure.py           pose/landmark MSE, silhouette IoU, edge SSIM
│   │   │   ├── reference.py           CLIP-I, DINOv2 sim
│   │   │   └── temporal.py            warping error E_warp, CLIP-T-Sim
│   │   ├── baselines/
│   │   │   ├── adain.py
│   │   │   ├── perframe_cn_ipa.py     ControlNet + IP-Adapter, no temporal
│   │   │   ├── anyv2v_qrm.py          AnyV2V wrapping QR-Monster first-frame edit
│   │   │   └── teacher_only.py        wraps Person A's teacher for fair comparison
│   │   ├── run_grid.py                full ablation grid runner
│   │   └── human_study/               Streamlit app
│   └── pipeline.py                    top-level CLI: --teacher | --student
├── scripts/
│   ├── download_weights.sh
│   ├── download_data.sh
│   ├── make_eval_pairs.py             freezes the 30 eval pairs
│   ├── launch_data_factory.sh         SLURM script for Person A's data factory
│   └── launch_student_train.sh        SLURM script for Person B's training
└── outputs/
    ├── teacher/                       teacher videos per eval pair
    ├── student_ckpts/                 student checkpoints
    ├── student/                       student videos per eval pair
    ├── baselines/                     baseline videos per eval pair
    └── metrics/                       JSON per (method, eval pair) + final tables
```

---

## 3. Workload split


| Contract | Producer | Consumer | Format |
|---|---|---|---|
| **`S(x_t)` structure stack** | Person A | Person B | `(T, 5, H, W)` torch tensor — [subject mask, Canny+HED edges, depth, low-freq luminance, optional landmark heatmap], all normalized to [0, 1]. Channel order is fixed by `src/contracts.py`. Saved as `.pt` per clip in `data/structures/{clip_id}.pt`. |
| **`(S, R, α, ŷ^teacher)` training triplet** | Person A | Person B | webdataset shard `data/training_triplets/shard-{i:06d}.tar`. Per sample: `structure.pt`, `reference.jpg`, `alpha.txt`, `target_video.mp4` (24 fps, 16 frames at 512 px). Schema documented in `data/README.md`. |
| **`ŷ` output video** | Person A & B | Person C | `outputs/{teacher,student,baselines/<name>}/{eval_pair_id}.mp4` plus a sidecar `{eval_pair_id}.json` with the α used. |

---

### 3.1 Person A — Teacher pipeline + Data factory

**Total scope.** Owns everything that turns raw source videos and reference images into either (a) a high-quality teacher video output, or (b) a (S, R, α, ŷ_teacher) training triplet for Person B. This subtree is the project's safety net: even if the student never trains, Person A's outputs alone are a complete course-project result.

**What Person A builds, owns, and ships:**

1. **Source video ingestion.** Pull the general source families from §2 (human action/sports/dance — UCF101, Kinetics-700 subset, AIST++; animal/object/scene — DAVIS, YouTube-VOS; curated multi-subject stock — Pexels / Pixabay / team-recorded covering single-person whole-body action, person-plus-animal, animal-only, and distinctive-background scenes) **plus** an optional talking-head subset (CelebV-HQ / HDTF) where the landmark channel helps. Normalize all to 512×512 at 24 fps, 5–10 second clips, deduplicate. Produce `data/source_videos/<split>/<clip_id>.mp4`. The canonical demo clip — CXK playing basketball — lives here as `data/source_videos/demo/cxk_basketball.mp4`.
2. **Structure extraction stack** (`src/structure/`). General-purpose — not face-specific. All five maps for every frame:
   - **Subject masks**: SAM 2 video predictor, seeded by Grounding DINO open-vocabulary detection on frame 0 with prompts `"person . animal . prominent object"`. Produces one or more temporally-tracked masks for any salient subject (a person, a dog, both). Channel is the union of subject masks.
   - **Canny + HED edges**: captures background structure too (buildings, trees, skylines), not just subject outlines.
   - **DPT depth**: general scene geometry, subject-agnostic.
   - **Gaussian-blurred grayscale low-frequency luminance**: preserves coarse global composition; this is the channel most directly responsible for the "squint and see the source" effect.
   - **Landmark heatmap (optional, face-conditional)**: MediaPipe Face Landmarker → 478 landmarks → rasterized heatmap, **only when a face is detected with confidence ≥ 0.7**; otherwise this channel is zeroed. This gives extra fidelity for face-containing clips (HDTF, talking-head) without breaking on non-face clips (dog running, CXK whole-body action).
   - Concatenate into 5-channel `S(x_t)` tensor. **This tensor is the structure contract** with Person B; the schema is fixed regardless of which source content is in the clip.
3. **Optical flow** (`src/flow/raft.py`, `src/flow/warp.py`). RAFT `raft_large` from `torchvision`; softmax-splat forward warp. Used by both the teacher pipeline (intermediate-frame propagation) and Person C (temporal metric). Person A is the canonical owner of this module.
4. **PTDiffusion integration** (`src/teacher/ptdiffusion/`). Vendor the upstream `XiangGao1102/PTDiffusion` code, refactor `inference.py` into a stateful class that exposes `generate(reference_image, prompt, structure_map, alpha) → image`. Add support for batched reference images. Critical: expose `direct_transfer_steps`, `decayed_transfer_steps`, `async_ahead_steps`, and `exponent` as the α-knob axes.
5. **Teacher temporal pipeline** (`src/teacher/pipeline.py`). End-to-end runner:
   - Pick keyframes at adaptive intervals (every 8 frames + scene-change detection via flow magnitude)
   - Run PTDiffusion on each keyframe with shared seed
   - Warp keyframes forward/backward along RAFT flow to fill intermediates
   - Run SD 1.5 img2img at strength 0.15–0.30 with the same ControlNet (softedge + depth) and IP-Adapter on warped intermediates as a refinement pass
   - Optional: temporal smoothing in latent space (running average over a 3-frame window)
6. **Data factory** (`src/teacher/data_factory.py`, `scripts/launch_data_factory.sh`). Distributed teacher run that produces the training corpus:
   - Cartesian product of 5,000 source clips × 12 reference images × 4 α values = ~240K candidate triplets; subsample/filter to ~60K final triplets that pass quality gates (DINOv2 sim > τ_ref AND silhouette IoU > τ_struct)
   - SLURM array job across all 48 GPUs; each GPU produces ~1,500 triplets, total run ~24 h wall time
   - Output webdataset shards consumed directly by Person B's training loop
   - Each shard is self-contained, so Person B can start training as soon as the first shard lands
7. **Quality control + dataset card.** Run automated DINOv2 reference-similarity + structure-fidelity pass; reject the bottom 20%. Write `data/training_triplets/README.md` with schema, license info, and known failure modes.
8. **Teacher inference for the 30 eval pairs.** Run the teacher on every (source video, reference) pair in `data/eval_pairs.json`, emit `outputs/teacher/{eval_pair_id}.mp4`. This is the teacher's contribution to Person C's metric tables.

**Person A's deliverables:**
- `src/structure/`, `src/flow/`, `src/teacher/` (working modules)
- `data/source_videos/` (filtered, normalized)
- `data/training_triplets/` (~60K triplets, ~400 GB on shared FS)
- `outputs/teacher/` (30 teacher videos)
- A 4-page section in the report: "Teacher pipeline + data factory"

**What Person A does NOT do:** does not implement the student, does not implement evaluation metrics, does not run baselines beyond the teacher itself.

---

### Person B — Student model + Training

**Total scope.** Owns the trained Hidden-Illusion Conditioner end-to-end: design, training, inference, and serving for evaluation. Works against Person A's triplet contract; can develop against a 16-sample synthetic mock for the first 3 days while the data factory ramps up.

**What Person B builds, owns, and ships:**

1. **Adapter architecture** (`src/student/conditioner.py`). A ControlNet-style adapter wrapping the SD 1.5 UNet with AnimateDiff motion adapter v3. Specifically:
   - A small encoder (3 conv blocks + 1 transformer block) that maps the 5-channel `S(x_t)` stack to a per-timestep residual injected into the UNet's encoder blocks — same residual addition pattern as ControlNet, but trained from scratch and made motion-adapter-aware
   - Reference image conditioning via `h94/IP-Adapter` cross-attention path (frozen, off-the-shelf)
   - Hiddenness α injected as an FiLM modulation on the adapter's intermediate features (single MLP from α → γ, β per block)
   - Total trainable parameters: ~120M (adapter only; UNet and motion adapter frozen during initial runs)
   - Optional unfrozen run: also LoRA on motion adapter (rank 16) — stretch in the same training script
2. **Training loop** (`src/student/train.py`). Accelerate + DDP across 8 GPUs per run:
   - Sample 16-frame clips at 512 px from the triplet shards
   - Loss = `L_recon` (MSE on diffusion ε prediction against teacher latents) + `λ_temp · L_temporal` (warping loss on decoded frames using RAFT flow precomputed by Person A) + `λ_ref · L_ref` (1 − CLIP-I sim between decoded frame and reference)
   - Standard EMA on adapter weights
   - Mixed precision bf16
   - Checkpoints every 2K steps, full eval on a held-out 200-sample subset every 5K steps (uses Person C's metrics package — see contract below)
3. **Hyperparameter search.** With 48 GPUs, run 5 parallel training configs (8 GPUs each) — vary `(λ_temp, λ_ref, learning rate, structure-channels-used)`. Pick the best run by combined eval score from Person C. Plan for ~3 full training cycles, each ~36 h wall.
4. **Single-call student inference** (`src/student/inference.py`). One Python entry point: `student_generate(source_video_path, reference_image_path, alpha) → output_video_path`. Internally extracts structure with Person A's module, calls the trained UNet+adapter+motion in a single `AnimateDiffControlNetPipeline`-style call. Target wall-time: <30 s for a 10-sec clip on one A100.
5. **Student inference for the 30 eval pairs.** Mirror of Person A's step 8: run the best-checkpoint student on every eval pair, emit `outputs/student/{eval_pair_id}.mp4`.
6. **(Stretch, only if Week-2 student baseline beats per-frame baseline)** Repeat the entire pipeline on top of SDXL + `guoyww/animatediff-motion-adapter-sdxl-beta`. Reuse losses unchanged; retrain adapter from scratch (~24 h on 8 A100s). If this works, it becomes the headline; otherwise it's a footnote.

**Person B's deliverables:**
- `src/student/` (architecture + training + inference)
- `outputs/student_ckpts/best.pt` (final adapter checkpoint, ~500 MB)
- `outputs/student/` (30 student videos)
- A 4-page section in the report: "Student model + training"

**What Person B does NOT do:** does not produce training data (Person A does); does not write evaluation metrics (Person C does — but Person B *imports* `src/eval/metrics/` for intra-training validation); does not run any baseline other than the student itself.

---

### Person C — Evaluation, Baselines, Human Study

**Total scope.** Owns every number that appears in the results section. Works entirely against the `ŷ` output contract — Person C does not need to know how the videos were produced, only that they exist on disk in the agreed format. Develops infrastructure starting from a 5-frame `randn` mock and is fully independent of A and B until the eval-pair freeze in Week 2.

**What Person C builds, owns, and ships:**

1. **Metric package** (`src/eval/metrics/`). Six metrics, fully automated, each a pure function `(output_video, source_video, reference_image) → float`. Because source content is general (faces, whole bodies, animals, scenes), structure metrics are computed on the modality most appropriate for the clip; the per-clip aggregate reports whichever was applicable.
   - `pose_mse` (general): RTMPose / MMPose whole-body 133-keypoint error on output vs source when a person is detected; falls back to `landmark_mse` (MediaPipe 68 face landmarks) when only a face is detected; falls back to `silhouette_centroid_mse` when neither (e.g., dog-only clips). Reported with a flag indicating which sub-metric fired.
   - `silhouette_iou`: SAM 2 on output vs source, mean IoU over all subject masks. Works for any subject (person, animal, object) — this is the primary structure metric for non-face clips.
   - `edge_ssim`: Canny edges, SSIM over the binarized maps. Content-agnostic.
   - `clip_i_ref`: cos-sim of CLIP-L image embeddings, output vs reference. Content-agnostic.
   - `dinov2_ref`: cos-sim of DINOv2-base embeddings, output vs reference. Content-agnostic.
   - `warp_error`: ‖ŷ_{t+1} − W(ŷ_t, F_{t→t+1})‖₁, mean over t. Content-agnostic.
   - Each metric returns both per-frame and per-clip aggregates. **Person B imports this package for intra-training validation** — this is the only inbound dependency for Person C.
2. **Baselines** (`src/eval/baselines/`). Four baselines, each as an independent CLI:
   - `adain`: per-frame AdaIN, no temporal, no hidden structure (sanity floor)
   - `perframe_cn_ipa`: SD 1.5 + ControlNet (softedge + depth) + IP-Adapter per frame, no temporal — this is the "naive multimodal" baseline
   - `anyv2v_qrm`: AnyV2V (TIGER-AI-Lab) wrapping a QR-Monster-edited first frame as the keyframe — directly tests "could a 2024 tuning-free vid2vid method do this without the work Person A and B added?"
   - `teacher_only`: invokes Person A's teacher with a frozen pinned config
   - Each baseline produces `outputs/baselines/<name>/{eval_pair_id}.mp4`
3. **Eval-pair freeze** (`scripts/make_eval_pairs.py`). 30 (source video × reference image) pairs covering:
   - 4 reference domains × 7–8 source clips each
   - 5 self-recorded clips for the demo reel
   - Frozen and committed in `data/eval_pairs.json` by end of Week 1. No one changes this file after freeze; if a clip is broken, it gets *replaced* by a deterministic substitute, never re-rolled.
4. **Ablation grid runner** (`src/eval/run_grid.py`). For each method × each ablation axis × each eval pair, compute all 6 metrics and save to `outputs/metrics/{method}/{ablation_axis}/{eval_pair_id}.json`. Axes to sweep:
   - α ∈ {0.2, 0.4, 0.6, 0.8} (hiddenness)
   - structure-channel subset: {landmarks-only, silhouette-only, edges-only, depth-only, all-5}
   - temporal: {independent frames, fixed-seed, keyframe+warp, full pipeline}
5. **Result aggregation + visualization.** Aggregator script that produces:
   - the headline 4×3 grid (method × α) with bolded best-per-column
   - per-domain breakdown (town / forest / mosaic / texture)
   - α-recognizability curve (the key finding)
   - flicker-vs-reference scatter plot
6. **Human study** (`src/eval/human_study/`). Streamlit app deployed locally:
   - 20 participants × 30 clips each (8 student, 8 teacher, 8 baseline mix, 6 self-recorded for sanity)
   - Per clip, two 5-point Likert questions: (a) "Does this look like a `<domain>`?" (b) "Can you see the hidden subject in it?"
   - Save responses as CSV; compute Spearman correlation between α and recognizability, plus per-method preference rates
   - Recruit from the multimodal class; offer chocolate
7. **Final results section.** Person C drafts the results+ablations sections of the report, including all tables, all plots, and all human-study figures.

**Person C's deliverables:**
- `src/eval/` (metrics, baselines, runners, human-study app)
- `outputs/baselines/` (3 baselines × 30 pairs = 90 videos)
- `outputs/metrics/` (all metric JSONs)
- Final tables, plots, and human-study CSV
- A 4-page section in the report: "Evaluation, baselines, human study"

**What Person C does NOT do:** does not produce teacher or student videos (A and B do); does not modify the structure stack, the training loop, or the teacher pipeline.

---

## 4. Report Writing 
Each person owns ~4 pages. The report skeleton (drafted Week 1, filled Week 3) is:

1. Introduction + motivation (joint, 1 page)
2. Related work (joint, 1 page)
3. Method — teacher (Person A, 2 pages)
4. Method — student (Person B, 2 pages)
5. Method — structure + temporal (split A/C, 1.5 pages)
6. Experiments — setup + metrics (Person C, 1 page)
7. Experiments — baselines + ablations (Person C, 2 pages)
8. Experiments — human study (Person C, 1 page)
9. Discussion + limitations + ethics (joint, 1 page)

Plus a 5-minute video reel: 4 self-recorded clips × 3 reference domains × {teacher, student, best baseline} = 36 short panels.

---

