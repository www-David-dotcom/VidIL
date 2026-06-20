# VidIL — Hidden-Motion Video Illusions

**VidIL** turns a video into a new video with a text prompt. **Up close** it looks like your text prompt, but **from afar**, whether blurred, downsampled, or squinted at, it will preserve the coarse motion of the source video. It is the video extension of *hybrid image* (Oliva, Torralba & Schyns 2006). There is **no training and no fine-tuning**, with a single diffusion sampling pass over pretrained models.

The production of the demo video runs in about 10 minutes on one A100-40GB GPU. It hides the motion of `demo/cxk_basketball.mp4` inside a text prompt "a dog", producing a recognizable dog up close whose blurred silhouette traces the source at the **same length, fps, and resolution**.

![VidIL demo — cxk's basketball motion hidden inside "a dog" (panels: source | from-afar | generated | from-afar)](report/assets/demo.gif)

*Up close it's a dog; from afar (the blurred panels) it traces the source motion.*
[▶ full-resolution video](demo/demo.mp4)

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

## How it works

![pipeline](report/assets/vidil_pipeline.png)

- **`S` — silhouette/value field** (`src/illusion/silhouette.py`)

 SAM 2 propagates one seed on frame 0 to a temporally-coherent mask on every frame, rendered as a *soft, mid-gray-based value field* carrying the source's coarse luminance. With `global_strength > 0` the whole frame (subject **and** surround) collaborates on the from-afar percept (the "holistic" illusion). QR-Monster v2 reads mid-gray as "free" and pulls light/dark by distance from gray.

- **`P` — prompt** (`src/illusion/prompt_vlm.py`)

A small vision-language model (Qwen2.5-VL) watches the source as **ordered time-windows** and writes short illusion-aligned fields for your subject. A deterministic assembler wraps those fields around the user's own prompts in a fixed scaffold, yielding a richer prompt automatically. You can opt to pass a bare prompt and let the source fill in the rest, or `--no-enhance` to use your raw prompt. A great prompt can sometimes decisively strengthen the generation quality.

- **`G` — generator** (`src/illusion/generate.py`)

A single `AnimateDiffControlNetPipeline` (SD 1.5 + AnimateDiff v3 motion module + QR-Monster ControlNet). FreeInit (Gaussian) and FreeNoise give long, temporally-coherent video at near-constant memory. An optional IP-Adapter *scene anchor* (one fixed reference frame injected every step) locks the subject's identity and the background across the clip, so it stays consistent with no drift.


---

## Requirements

A single NVIDIA A100-40GB GPU (or equivalent) with cuda 12.1+ is capable of running the project. All the environment requirements are managed by `uv` and is verified with the above hardware and software requirements. Also ~35GB of disk space is needed for the model weights.

---

## Setup 

First-time setup:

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


This will produce two virtualenvs:

| venv        | purpose                                              | key deps                          |
|-------------|------------------------------------------------------|-----------------------------------|
| `.venv`     | the generator + evaluation models               | diffusers 0.30.3, transformers 4.46.3, SAM 2 |
| `.venv-vlm` | the windowed VLM prompt reinforcer (subprocess only) | transformers ≥4.49, Qwen2.5-VL    |



All weights live under `weights/` (which may be a symlink to a large-disk location). The download script below pulls everything the demo + evaluation need:

```bash
bash scripts/download_weights.sh   
bash scripts/verify_weights.sh       # checks the required folders are present
```

- Required for the demo: `sd15`, `animatediff-v3`, `controlnet-qrm-sd15`, `ip-adapter`, `sam2`.
- Required for evaluation: `clip-vit-l`, `dinov2-base`. 
- Optional: `controlnet-depth-sd15`, `dpt-midas`.

---

## Reproduce the demo
```bash
bash scripts/run_demo.sh 0.6         # temperature 0.6; auto-picks the freest GPU
```
Or if you want to pin to a GPU yourself:

```bash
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

---

## Evaluate
```bash
.venv/bin/python -m src.illusion.evaluate \
    --generated outputs/cxk_dog_holistic_ip_18s.mp4 \
    --source    demo/cxk_basketball.mp4 \
    --subject   "a dog" \
    --out-dir   outputs/eval/demo \
    --gpu 6
```

Key metrics written to `outputs/eval/demo/summary.json`:

- **illusion NCC** — How the illusion from source video is preserved.
- **RAFT warp-error** & **flicker MAE** — temporal coherence. 
- **X-CLIP** — action coherence.

Another metric is **VQA gate**. It asks *what* the subject is to check whether we've fully integrated the user prompt instead of generating artifacts:

```bash
.venv-vlm/bin/python -m src.illusion.vqa_realness \
    --video outputs/cxk_dog_holistic_ip_18s.mp4 \
    --subject "dog" --n-frames 16 \
    --out outputs/eval/demo/vqa.json --gpu 6
```

Metrics of the demo is shown below:

![demo metrics](report/assets/metrics.png)

---

## Run on your own video

```bash
.venv/bin/python -m src.illusion.cli \
    --source path/to/your_source.mp4 \
    --prompt "<prompt>" \
    --temperature 0.6 \
    --ip-scale 0.4 --anchor-factor 1.0 \
    --output outputs/your_result.mp4
```

You can tune these in `configs/illusion.yaml` to generate different styles of videos.

| flag | meaning | default |
|------|---------|---------|
| `--temperature` | illusion strength in [0,1] (ControlNet scale, control-end, low-pass) | 0.6 |
| `--ip-scale` | IP-Adapter scene-anchor strength (>0 enables; locks identity+background) | 0.4 in the demo |
| `--anchor-factor` | anchor control multiplier; `1.0` = illusion-bearing anchor | 1.0 in the demo |
| `--global-strength` | whole-frame (holistic) illusion strength; overrides config (0.5) | 0.5 (config) |
| `--mask-smooth` | temporally smooth the control. The larger, the more it will suppress movement and add to smoothness. | 1.0 (config) |
| `--no-enhance` | skip the VLM and use `--prompt` verbatim | off |
| `--no-postprocess` | skip the luminance-deflicker post-pass | off |
| `--gpu` | CUDA index (auto-picks the freest with ≥12 GB if unset) | auto |

---

