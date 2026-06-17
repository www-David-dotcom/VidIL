# Hidden-Motion Video Illusions

**Training-free spatial-frequency control of a video diffusion prior.**

Turn a source video into a new video with **two readings**: up close it looks like
a text prompt (a dog playing); from afar — blurred, squinted at, or downsampled —
its coarse motion reproduces the source (Cai Xukun's basketball moves). It is the
*video extension of a hybrid image* (Oliva, Torralba & Schyns 2006).

No training. No fine-tuning. One diffusion pass. Runs in minutes on one A100.

See [`proposal/proposal.md`](proposal/proposal.md) for the full method,
[`WORKLOAD.md`](WORKLOAD.md) for the plan, and
[`CLUSTER_WORKFLOW.md`](CLUSTER_WORKFLOW.md) for the cluster runbook.

## Canonical demo

| Input | Value |
|---|---|
| `--source` | `demo/cxk_basketball.mp4` (18.4 s, 1280×720 @ 59.94 fps) |
| `--prompt` | `"a dog is jumping and playing in a scene"` |
| `--temperature` | `0.6` |

→ `outputs/cxk_dog_tau0.6.mp4`: a dog playing, whose blurred silhouette traces
cxk's basketball moves — at the **same length, fps and resolution** as the source.

## How it works (two functions, both pretrained)

```
 source video ─▶ S: SAM 2 video seg + Gaussian low-pass ─▶ {blurred silhouettes}
                                                                 │
 text prompt P ──▶                                               ▼
 temperature τ ──▶  G: one AnimateDiffControlNetPipeline  ─────────────▶ illusion video
                       (SD 1.5 + AnimateDiff v3 + QR-Monster ControlNet)
```

- **`S`** (`src/illusion/silhouette.py`) — SAM 2 propagates one seed on frame 0 to a
  temporally-coherent mask on every frame, rendered as a low-passed silhouette.
- **`G`** (`src/illusion/generate.py`) — a single sampling loop: SD 1.5 gives the
  content (text), AnimateDiff ties frames together, QR-Monster imprints the
  silhouette so it is legible only from afar. FreeNoise extends to long clips at
  constant memory.
- **τ** is the one user knob, trading naturalness (low) vs hidden-pose strength
  (high) via ControlNet scale, control-end fraction and low-pass width.

The illusion lives in the **low-frequency band**, so the control signal is a
*blurred silhouette* — not edges/pose/depth, which are high-frequency and would
carve visible outlines into the up-close percept.

## Repository tour

```
.
├── README.md / WORKLOAD.md / CLUSTER_WORKFLOW.md
├── proposal/            ← proposal.md, proposal.tex (the writeup)
├── src/illusion/
│   ├── video_io.py      ← decode/encode, fps & resolution preservation
│   ├── silhouette.py    ← S: SAM 2 video seg → blurred silhouette control frames
│   ├── generate.py      ← G: AnimateDiff-ControlNet, τ→knobs, FreeNoise
│   └── cli.py           ← python -m src.illusion.cli --source … --prompt … --temperature …
├── configs/illusion.yaml         ← the one config
├── scripts/verify_weights.sh     ← check the 4 weight folders
├── scripts/run_demo.sh           ← canonical cxk → dog demo (gpustat first)
├── demo/                ← cxk_basketball.mp4, Dalmatian.png, screenshot
├── weights/             ← sd15, animatediff-v3, controlnet-qrm-sd15, sam2 (symlink)
└── outputs/             ← generated mp4 + json sidecar (gitignored)
```

## Setup

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh    # one-time
uv sync                                            # creates .venv
uv pip install "git+https://github.com/facebookresearch/sam2.git"
bash scripts/verify_weights.sh                     # check weights/
```

## Run

```bash
# always check the shared GPUs first (run_demo.sh does this for you)
gpustat

bash scripts/run_demo.sh 0.6
# or:
.venv/bin/python -m src.illusion.cli \
    --source demo/cxk_basketball.mp4 \
    --prompt "a dog is jumping and playing in a scene, high quality, detailed fur, photo" \
    --temperature 0.6 \
    --output outputs/cxk_dog_tau0.6.mp4
```

## Do we train anything?

No — the core deliverable is fully training-free. An optional ~30–60 min LoRA
fine-tune of the SD 1.5 UNet (off the critical path) can sharpen a specific
domain, but is never required and never from scratch. See [WORKLOAD.md §2](WORKLOAD.md).
