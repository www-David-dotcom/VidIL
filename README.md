# VidIl — Hidden-Motion Video Illusions

**Training-free spatial-frequency control of a video diffusion prior.**

VidIl turns a *source* video into a new video with **two readings**:

- **Up close** it looks like your text prompt — e.g. *a dog*.
- **From afar** — blurred, downsampled, or squinted at — its coarse light/dark motion
  reproduces the **source** video (e.g. Cai Xukun's basketball moves).

It is the *video extension of a hybrid image* (Oliva, Torralba & Schyns 2006). There is
**no training and no fine-tuning** — a single diffusion sampling pass over pretrained models.
Runs in a few minutes on one A100-class GPU.

The canonical demo hides the motion of `demo/cxk_basketball.mp4` inside *“a dog”*, producing
`outputs/cxk_dog_holistic_ip_18s.mp4`: a recognizable dog up close whose blurred silhouette
traces the source — at the **same length, fps, and resolution** as the source.

> Full method write-up: [`proposal/proposal.md`](proposal/proposal.md).

---

## Table of contents

1. [How it works](#how-it-works)
2. [Requirements](#requirements)
3. [Setup (from a fresh clone)](#setup-from-a-fresh-clone)
4. [Download the model weights](#download-the-model-weights)
5. [Reproduce the demo](#reproduce-the-demo)
6. [Seeing the illusion](#seeing-the-illusion)
7. [Evaluate (optional)](#evaluate-optional)
8. [Run on your own video](#run-on-your-own-video)
9. [Configuration & knobs](#configuration--knobs)
10. [Repository layout](#repository-layout)

---

## How it works

One diffusion sampling loop; every component is pretrained. No model is run on another
model's output (no stacking).

```
                      ┌──────────────────────────────────────────────────────────┐
 source video ─┬────▶ │ S  SAM 2 video segmentation → soft, mid-gray VALUE FIELD  │
               │      │    (whole-frame "holistic" control, not a hard silhouette) │
               │      └──────────────────────────────────────────────────────────┘
               │                                  │ control frames
               │      ┌───────────────────────────▼──────────────────────────────┐
               └────▶ │ P  PROMPT: windowed VLM reinforcer (Qwen2.5-VL) + a        │
 user prompt ───────▶ │    deterministic assembler → one illusion-aligned prompt   │
 (e.g. "a dog")       └───────────────────────────┬──────────────────────────────┘
                                                   │ prompt + negative
 temperature τ ──────────────────────────────────▶│
                      ┌────────────────────────────▼─────────────────────────────┐
                      │ G  one AnimateDiff-ControlNet pass: SD 1.5 + AnimateDiff v3│
                      │    + QR-Monster ControlNet (+ IP-Adapter scene anchor),    │
                      │    FreeInit + FreeNoise for long, coherent video           │
                      └────────────────────────────┬─────────────────────────────┘
                                                    │
                          restore source fps/length/resolution → deflicker → mp4
```

- **`S` — silhouette/value field** (`src/illusion/silhouette.py`): SAM 2 propagates one seed on
  frame 0 to a temporally-coherent mask on every frame, rendered as a *soft, mid-gray-based value
  field* carrying the source's coarse luminance. With `global_strength > 0` the whole frame
  (subject **and** surround) collaborates on the from-afar percept (the "holistic" illusion).
  QR-Monster v2 reads mid-gray as "free" and pulls light/dark by distance from gray.
- **`P` — prompt** (`src/illusion/prompt_vlm.py`): a small vision-language model (Qwen2.5-VL)
  watches the source as **ordered time-windows** and writes short illusion-aligned fields for
  *your* subject (coloring, texture, source-matched motion, a bright open background) — it
  describes the user's subject, never the source's. A deterministic assembler wraps those fields
  around the user's own noun (so the subject can never be swapped) in a fixed scaffold (full-body
  framing, photoreal/quality tags, a high-contrast fallback, a matched anti-drift negative),
  yielding a rich prompt automatically. Pass a bare prompt (`"a dog"`) and let the source fill in
  the rest, or `--no-enhance` to use your prompt verbatim.
- **`G` — generator** (`src/illusion/generate.py`): a single `AnimateDiffControlNetPipeline`
  (SD 1.5 + AnimateDiff v3 motion module + QR-Monster ControlNet). FreeInit (Gaussian) and
  FreeNoise give long, temporally-coherent video at near-constant memory. An optional IP-Adapter
  *scene anchor* (one fixed reference frame injected every step) locks the subject's identity and
  the background across the clip, so it stays "always a dog" with no drift.
- **τ (temperature)** is the one creative knob: it trades naturalness (low) against hidden-pose
  strength (high) by jointly scheduling the ControlNet scale, control-end fraction, and low-pass
  width.

The illusion lives in the **low-frequency band**, so the control is a *blurred value field* — not
edges/pose/depth, which are high-frequency and would carve visible outlines into the up-close image.

---

## Requirements

**Hardware**

- One NVIDIA GPU. The full ~18 s demo peaks around **20 GB**; a 24 GB card is comfortable, a 40 GB
  A100 is what it was developed on. Multi-GPU is not required.
- ~35 GB free disk for model weights (≈15 GB generator + eval encoders, plus ≈16 GB for the
  Qwen2.5-VL prompt model).

**Software**

- Linux, NVIDIA driver **535.x** (the pinned PyTorch is a **CUDA 12.1** build).
- [`uv`](https://docs.astral.sh/uv/) (manages the Python env and a reproducible lockfile).
- Python **3.10–3.12** (3.11 recommended; provided by `uv`).
- `ffmpeg` available on `PATH` (used for video IO and the optional blur preview).

**Pinned versions (do not bump casually)** — the pipeline API depends on them:
`diffusers==0.30.3`, `transformers==4.46.3`, torch `>=2.3,<2.5` (cu121). These live in
`pyproject.toml` / `uv.lock`. The prompt VLM needs `transformers>=4.49`, which conflicts with the
generator's pin, so it lives in its **own** virtualenv (`.venv-vlm`) and is only ever invoked as a
subprocess — the two never co-import.

---

## Setup (from a fresh clone)

```bash
git clone <this-repo> vidil && cd vidil

# 1. Install uv (one-time, if you don't have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create the main generator venv (.venv) from the lockfile
uv sync

# 3. Install SAM 2 from source (it is not on PyPI)
uv pip install "git+https://github.com/facebookresearch/sam2.git"

# 4. Create the isolated prompt-VLM venv (.venv-vlm) + download Qwen2.5-VL
#    (needed for the default prompt stage; skip only if you always pass --no-enhance)
bash scripts/setup_vlm.sh
```

This yields two virtualenvs:

| venv        | purpose                                              | key deps                          |
|-------------|------------------------------------------------------|-----------------------------------|
| `.venv`     | the generator + every-frame evaluation               | diffusers 0.30.3, transformers 4.46.3, SAM 2 |
| `.venv-vlm` | the windowed VLM prompt reinforcer (subprocess only) | transformers ≥4.49, Qwen2.5-VL    |

Always call the interpreters directly, e.g. `.venv/bin/python -m src.illusion.cli …`.

---

## Download the model weights

All weights live under `weights/` (which may be a symlink to a large-disk location). The download
script pulls everything the demo + evaluation need (~15 GB):

```bash
bash scripts/download_weights.sh     # sd15, animatediff-v3, controlnet-qrm-sd15,
                                      # ip-adapter, sam2, clip-vit-l, dinov2-base
                                      # (+ optional depth ControlNet + DPT)

bash scripts/verify_weights.sh       # checks the required folders are present
```

`verify_weights.sh` prints `ok` / `MISS` for each required weight and `todo` for the optional VLM
venv. The Qwen2.5-VL weights are fetched by `setup_vlm.sh` (step 4 above). The X-CLIP and VideoMAE
encoders used by the evaluator auto-download from the Hugging Face hub on first use; RAFT ships with
torchvision.

Required for the demo: `sd15`, `animatediff-v3`, `controlnet-qrm-sd15`, `ip-adapter`, `sam2`.
Required for evaluation: `clip-vit-l`, `dinov2-base`. Optional (only if you enable the 2nd depth
ControlNet, off by default): `controlnet-depth-sd15`, `dpt-midas`.

---

## Reproduce the demo

This node is shared, so **always check the GPUs first** (`run_demo.sh` does it for you):

```bash
gpustat                              # pick a near-idle GPU with ≥ ~25 GB free

bash scripts/run_demo.sh 0.6         # temperature 0.6; auto-picks the freest GPU
# or pin the GPU and output path:
bash scripts/run_demo.sh 0.6 outputs/cxk_dog_holistic_ip_18s.mp4 6
```

Equivalently, the explicit command the demo script runs:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -m src.illusion.cli \
    --source demo/cxk_basketball.mp4 \
    --prompt "a dog" \
    --temperature 0.6 \
    --ip-scale 0.4 \
    --anchor-factor 1.0 \
    --gpu 6 \
    --output outputs/cxk_dog_holistic_ip_18s.mp4
```

The prompt is intentionally **bare** (`"a dog"`): the windowed VLM watches the source and fills in
the illusion-aligned details (high-contrast coloring, a bright open background, source-matched
motion); the assembler adds the full-body / photoreal scaffold and the matched negative.

**Outputs** (next to `--output`):

- `cxk_dog_holistic_ip_18s.mp4` — the result, at the source's fps/length/resolution.
- `cxk_dog_holistic_ip_18s.json` — a sidecar recording the exact prompt, negative, knobs, seed,
  and config used.
- `cxk_dog_holistic_ip_18s_anchor.png` — the IP-Adapter reference scene frame.
- `_vlm_prompt.json` — the structured slots the VLM extracted from the source.

Runtime is a few minutes on an idle A100. The full 221-frame working clip peaks ~20 GB; the
`expandable_segments:True` allocator setting (exported by the script) plus VAE tiling keep it there.

---

## Seeing the illusion

The hidden motion lives in the **low frequencies**, so you reveal it by removing the high
frequencies — step back from the screen, squint, or downscale/blur the video:

```bash
# Make a tiny, blurred "from-afar" version and compare it to the source side by side
ffmpeg -i outputs/cxk_dog_holistic_ip_18s.mp4 -vf "scale=64:-2,scale=512:-2:flags=neighbor" \
       outputs/_afar.mp4
```

Up close `cxk_dog_holistic_ip_18s.mp4` reads as a dog; in `_afar.mp4` (or just by squinting) the
coarse bright/dark layout tracks the basketball motion of the source. The evaluator below also
writes a `[source | afar | generated | afar]` montage that makes this explicit.

---

## Evaluate (optional)

Every-frame metrics, a montage, plots, and a CSV/JSON summary:

```bash
.venv/bin/python -m src.illusion.evaluate \
    --generated outputs/cxk_dog_holistic_ip_18s.mp4 \
    --source    demo/cxk_basketball.mp4 \
    --subject   "a dog" \
    --out-dir   outputs/eval/demo \
    --gpu 6
```

Key metrics written to `outputs/eval/demo/summary.json`:

- **illusion NCC** — normalized cross-correlation of the from-afar bands, generated vs source,
  both figure-masked (primary) and whole-frame band-pass (holistic). `≥0.5` per frame ⇒ the hidden
  figure is present.
- **CLIP P(subject)** / **P(crayon)** — a cheap recognizability signal.
- **RAFT warp-error** & **flicker MAE** — temporal coherence. **X-CLIP** — action coherence.

For the authoritative **"is it unambiguously the subject?"** check, use the open-ended VQA gate
(Qwen2.5-VL, in `.venv-vlm`) — it asks *what* the subject is rather than gating a classifier:

```bash
.venv-vlm/bin/python -m src.illusion.vqa_realness \
    --video outputs/cxk_dog_holistic_ip_18s.mp4 \
    --subject "dog" --n-frames 16 \
    --out outputs/eval/demo/vqa.json --gpu 6
```

**Expected (demo, τ=0.6, mask-smooth 1.0):** figure-masked illusion NCC ≈ **0.74** (present every
frame, above the 0.5 bar), CLIP P(dog) ≈ **0.99**, open-VQA recognizability ≈ **100 %** (every frame
reads as a dog). With mask-smoothing off (`--mask-smooth 0`) the illusion is sharper (NCC ≈ 0.78) but
the subject snaps more mechanically to the source's pose.

---

## Run on your own video

```bash
.venv/bin/python -m src.illusion.cli \
    --source path/to/your_source.mp4 \
    --prompt "a <subject>" \
    --temperature 0.6 \
    --ip-scale 0.4 --anchor-factor 1.0 \
    --output outputs/your_result.mp4
```

- Pass a **bare** subject (`"a cat"`, `"a car"`, `"a robot"`); the windowed VLM adapts the scene,
  motion, and contrast to your source. Add `--no-enhance` to use your prompt verbatim (then write a
  full prompt yourself — the VLM/`.venv-vlm` is not required in that case).
- For best illusions the source should have a clear foreground subject on a contrasting background.
- Everything is general-purpose; nothing about the dog/basketball demo is hard-coded.

---

## Configuration & knobs

`configs/illusion.yaml` is the single generation config (working resolution/fps, the SAM 2 value
field, FreeInit/FreeNoise, the τ→knob schedules). The CLI surfaces the common knobs:

| flag | meaning | default |
|------|---------|---------|
| `--temperature` | illusion strength in [0,1] (ControlNet scale, control-end, low-pass) | 0.6 |
| `--ip-scale` | IP-Adapter scene-anchor strength (>0 enables; locks identity+background) | 0.4 in the demo |
| `--anchor-factor` | anchor control multiplier; `1.0` = illusion-bearing anchor | 1.0 in the demo |
| `--global-strength` | whole-frame (holistic) illusion strength; overrides config (0.5) | 0.5 (config) |
| `--mask-smooth` | temporally smooth the control (σ in frames); subject flows through the motion vs snapping to each source pose | 1.0 (config) |
| `--no-enhance` | skip the VLM and use `--prompt` verbatim | off |
| `--no-postprocess` | skip the luminance-deflicker post-pass | off |
| `--gpu` | CUDA index (auto-picks the freest with ≥12 GB if unset) | auto |

---

## Repository layout

```
.
├── README.md                      ← this file
├── proposal/                      ← proposal.md / proposal.tex (method write-up)
├── configs/illusion.yaml          ← the single generation config
├── scripts/
│   ├── download_weights.sh        ← fetch all model weights (~15 GB)
│   ├── verify_weights.sh          ← check required weights are present
│   ├── setup_vlm.sh               ← create .venv-vlm + download Qwen2.5-VL
│   └── run_demo.sh                ← canonical cxk → dog demo (gpustat first)
├── src/illusion/
│   ├── video_io.py                ← decode/encode, fps & resolution preservation
│   ├── silhouette.py              ← S: SAM 2 → soft value field (+ geometry hint)
│   ├── prompt_vlm.py              ← P: windowed VLM extractor + deterministic assembler
│   ├── generate.py                ← G: AnimateDiff-ControlNet, IP-Adapter, τ→knobs
│   ├── depth.py                   ← optional 2nd (depth) ControlNet, off by default
│   ├── postprocess.py             ← luminance deflicker (+ optional color matching)
│   ├── evaluate.py                ← every-frame metrics + montage/plots/CSV
│   ├── vqa_realness.py            ← open-ended VQA recognizability gate (.venv-vlm)
│   └── cli.py                     ← wires S → prompt → G → restore → deflicker → mp4
├── demo/                          ← cxk_basketball.mp4 (+ reference images)
├── weights/                       ← model weights (gitignored; see download_weights.sh)
└── outputs/                       ← generated mp4 + sidecars (gitignored)
```
