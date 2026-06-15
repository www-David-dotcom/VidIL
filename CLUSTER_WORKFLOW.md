# Cluster Experiment Workflow

This runbook describes the full production workflow for the Temporal Hidden-Subject Illusion project after merging Person A, Person B, and Person C work. It assumes a GPU cluster or shared compute environment with A100 GPUs, shared storage, internet/Hugging Face access, and enough disk for raw data, generated triplets, checkpoints, videos, and metrics.

## 0. What the final pipeline produces

Expected generated artifacts are intentionally ignored by Git:

- `weights/` — pretrained model weights.
- `demo/` — committed demo pair media tracked with Git LFS.
- `data/raw/` — downloaded raw datasets.
- `data/source_videos/` — normalized train/eval/demo clips.
- `data/structures/` — optional cached structure tensors.
- `data/training_triplets/` — WebDataset shards for Person B.
- `outputs/teacher/` — teacher videos.
- `outputs/student_ckpts/` — student checkpoints, including `best.pt`.
- `outputs/student/` — student eval videos.
- `outputs/baselines/` — Person C baseline videos.
- `outputs/metrics/` — metric JSONs, tables, plots, and human-study CSV.

The production training shard schema is:

```text
data/training_triplets/shard-000000.tar
  sample_key.structure.pt   # (16, 5, 512, 512), float32 in [0, 1]
  sample_key.flow.pt        # (15, 2, 512, 512), RAFT dx/dy forward flow in pixels
  sample_key.reference.jpg  # RGB 1024x1024
  sample_key.alpha.txt      # float in [0, 1]
  sample_key.target.mp4     # 16-frame teacher output, 24 fps, 512x512
```

If student training reports a missing `flow.pt`, delete the old shards and regenerate them with this branch's data factory.

## 1. Clone and select the integration branch

```bash
git clone https://github.com/www-David-dotcom/Multimodal_project.git
cd Multimodal_project

# Use the branch that contains the non-squash merges of Person A and Person C plus Person B.
git fetch origin
git switch person-b/final-integration
```

When this branch is later merged to remote `main`, use GitHub's **Create a merge commit** option, not squash merge, so Person A, Person B, and Person C commits remain visible in history and contributor attribution.

## 2. Prepare the Python environment

Use `uv` from the login node or an interactive GPU allocation:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync
```

For CUDA-specific PyTorch wheels, uncomment the CUDA index block in `pyproject.toml` if your cluster needs it, then refresh the environment with:

```bash
uv sync
```

No local smoke tests are required by this workflow. Runtime validation happens through the cluster commands below.

## 3. Authenticate with Hugging Face and download weights

Some model repositories may require accepting licenses or logging in. Remember to manually authenticate LAION dataset for access in the browser at hugginface. Then run:

```bash
uv run hf auth login
```

The script writes into `weights/` by default. To place weights on shared scratch:

```bash
export WEIGHTS_DIR=/path/to/shared/weights
bash scripts/download_weights.sh
ln -sfn "$WEIGHTS_DIR" weights
```

Required weights include SD 1.5, AnimateDiff v3, ControlNet softedge/depth/QR-Monster, IP-Adapter, SAM2, Grounding DINO, DPT/MiDaS, CLIP-L, DINOv2, and the MediaPipe face landmarker task file.

## 4. Download and normalize raw datasets

```bash
export DATA_DIR=/path/to/shared/data
bash scripts/download_data.sh
ln -sfn "$DATA_DIR/raw" data/raw
```

AIST++ videos are downloaded from the current AIST Dance Video Database URL list. The script prints the terms page; review it before downloading. By default it fetches the first 200 refined 2 Mbps videos for a manageable cluster run. Override with:

```bash
AIST_MAX_VIDEOS=500 AIST_QUALITY=2M bash scripts/download_data.sh
```

Set `AIST_MAX_VIDEOS=all` only if you really want the full URL list.

The download step leaves raw archives and parquet files under:

```text
# source videos (best-effort; set WITH_GENERAL_SOURCES=0 to skip)
data/raw/ucf101/**                       # UCF101 — human action (videos)
data/raw/aist/*.mp4                      # AIST++ — dance videos
data/raw/davis/**                        # DAVIS — animal/object/scene (frame folders)
# reference images
data/raw/places365-256/**/*.parquet
data/raw/laion-aes-475/**/*.parquet
```

The data factory enumerates `data/source_videos/**/*.mp4` and `data/references/**/*.{jpg,jpeg,png}`. Before launching the data factory, normalize/extract your training/eval/demo clips into the expected layout:

```bash
uv run python -m scripts.normalize_data --data-root data
```

The normalizer processes all raw videos and embedded parquet references by default and shows progress bars for each dataset. The source families (UCF101 + AIST++ as video trees, DAVIS as frame folders) are ingested automatically, each split within itself into train/eval per `GENERAL_VIDEO_SOURCES`; absent raw dirs are skipped with a warning. For smaller test runs, optionally cap outputs with `--max-train-videos N`, `--max-eval-videos N`, and/or `--max-reference-pictures N`; omitting them means no limit.

The normalizer writes:

```text
data/source_videos/train/*.mp4
data/source_videos/eval/*.mp4
data/references/*.jpg
data/normalization_manifest.json
```

Training clips must have at least 16 decodable frames. The project normalizes generated triplets to 16 frames at 512×512. The normalizer streams `videos.tar`, `videos.zip`, and parquet row groups; it does not unpack full raw datasets or load full parquet files into memory. Existing valid outputs are skipped by default. 

LAION Aesthetics parquet files may contain URL metadata rather than embedded image bytes. The normalizer intentionally does not download remote LAION image URLs; if LAION produces too few embedded references, replace or augment auto-normalized references with hand-curated 1024×1024 images before freezing eval pairs.

The canonical demo pair is committed under `demo/` and managed by Git LFS:

```text
demo/cxk_basketball.mp4
demo/Dalmatian.png
```

Keep generated or bulk-normalized videos under `data/source_videos/`; keep only small, intentional demo assets under `demo/`.

## 5. Freeze the eval pairs

`data/eval_pairs.json` is a general (v2) eval set that spans the source families. The committed file is an **unfrozen v2** containing only the canonical demo pair; the previous face-heavy v1 (29 HDTF→places365 pairs) was retired in the hidden-subject refactor. Freeze the full 30-pair set only after normalization has produced stable `data/source_videos/eval/` and `data/references/` contents — `make_eval_pairs.py` selects pairs round-robin across families (human_action / animal_object_scene):

```bash
uv run python -m scripts.make_eval_pairs --freeze --output data/eval_pairs.json
```

After freezing, do not re-roll eval pairs. If a broken clip is found, replace it with a deterministic substitute and document the substitution.

## 6. Launch Person A's data factory

Equivalent direct command for one shard is:

```bash
uv run python -m src.teacher.data_factory \
  --shard-index [shard_id] \
  --total-shards [total_shards] \
  --output-dir data/training_triplets \
  --config configs/teacher.yaml
```

Each shard task:

1. Builds the 5-channel source structure stack.
2. Computes RAFT forward flow and writes `flow.pt`.
3. Runs the teacher keyframe/warp/refine path.
4. Keeps only samples passing DINOv2 reference similarity and silhouette-IoU gates.
5. Writes a WebDataset shard under `data/training_triplets/`.



The default student config expects:

```text
data/training_triplets/shard-{000000..000047}.tar
```

Regenerate all shards if you change the triplet contract, resolution, frame count, or quality gates.

## 7. Launch Person B student training


Equivalent direct command inside an 8×A100 allocation:

```bash
uv run accelerate launch \
  --num_processes [num_processes] \
  --multi_gpu \
  --mixed_precision bf16 \
  -m src.student.train \
  --config configs/student.yaml
```

Important config keys in `configs/student.yaml`:

- `data.triplet_shards` — WebDataset shard pattern.
- `adapter.in_channels` — must stay `5` to match the structure contract.
- `train.n_frames` — defaults to `16`.
- `train.resolution` — defaults to `512`.
- `train.batch_size` and `train.grad_accum` — tune for A100 memory.
- `loss.recon`, `loss.temporal`, `loss.ref` — loss weights.
- `train.checkpoint_dir` — defaults to `outputs/student_ckpts`.

Training writes:

```text
outputs/student_ckpts/step_00002000.pt
outputs/student_ckpts/step_00004000.pt
...
outputs/student_ckpts/best.pt
outputs/student_ckpts/last.pt
```

The final save currently writes `best.pt` and `last.pt` at the end of the run. If you run multiple hyperparameter configs, use separate config files with different `train.checkpoint_dir` values, compare them with Person C metrics, then copy the selected checkpoint to:

```bash
mkdir -p outputs/student_ckpts
cp /path/to/best/run/best.pt outputs/student_ckpts/best.pt
```

## 8. Run hyperparameter search

Create multiple config files, for example:

```bash
cp configs/student.yaml configs/student_lr1e-4_temp0.5_ref0.1.yaml
cp configs/student.yaml configs/student_lr5e-5_temp0.7_ref0.1.yaml
cp configs/student.yaml configs/student_lr1e-4_temp0.3_ref0.2.yaml
```

Edit each file's `train.lr`, `loss.temporal`, `loss.ref`, and `train.checkpoint_dir`, then launch up to five training commands on available 8-GPU allocations:

```bash
uv run accelerate launch \
  --num_processes 8 \
  --multi_gpu \
  --mixed_precision bf16 \
  -m src.student.train \
  --config configs/student_lr1e-4_temp0.5_ref0.1.yaml
```

Run additional configs the same way when GPUs are available.

## 9. Generate teacher outputs for eval pairs

For the canonical demo:

```bash
uv run python -m src.pipeline --teacher \
  --source data/source_videos/demo/cxk_basketball.mp4 \
  --reference data/references/dalmatian.jpg \
  --prompt "a black-and-white dotted dog playing, running, jumping outdoors" \
  --alpha 0.5 \
  --output outputs/teacher/cxk_dalmatian.mp4 \
  --config configs/teacher.yaml
```

For all eval pairs, use a small wrapper that reads `data/eval_pairs.json` and calls `src.pipeline --teacher` for each pair, writing:

```text
outputs/teacher/{eval_pair_id}.mp4
outputs/teacher/{eval_pair_id}.json
```

## 10. Generate student outputs for eval pairs

Canonical demo after training:

```bash
uv run python -m src.pipeline --student \
  --source data/source_videos/demo/cxk_basketball.mp4 \
  --reference data/references/dalmatian.jpg \
  --prompt "a black-and-white dotted dog playing, running, jumping outdoors" \
  --alpha 0.5 \
  --output outputs/student/cxk_dalmatian.mp4 \
  --config configs/student.yaml \
  --checkpoint outputs/student_ckpts/best.pt
```

For all eval pairs, run the same command from a small wrapper and write:

```text
outputs/student/{eval_pair_id}.mp4
outputs/student/{eval_pair_id}.json
```

The student inference path extracts structure from the source video, loads `outputs/student_ckpts/best.pt`, generates AnimateDiff latent videos with the trained Hidden-Illusion Conditioner, and writes a contract-compliant sidecar.

## 11. Run Person C baselines

The baseline dispatcher accepts both short names and canonical method names:

```bash
uv run python -m src.eval.baselines perframe_cn_ipa \
  --source data/source_videos/demo/cxk_basketball.mp4 \
  --reference data/references/dalmatian.jpg \
  --prompt "a black-and-white dotted dog playing, running, jumping outdoors" \
  --alpha 0.5 \
  --eval-pair-id cxk_dalmatian \
  --outputs-root outputs
```

Run the same pattern for:

- `adain`
- `perframe_cn_ipa`
- `anyv2v_qrm`
- `teacher_only`

`anyv2v_qrm` requires the official AnyV2V checkout. Set:

```bash
export ANYV2V_ROOT=/path/to/TIGER-AI-Lab/AnyV2V
```

Outputs are written under each canonical baseline method directory in `outputs/`.

## 12. Run the evaluation grid

After teacher, student, and baselines have produced videos:

```bash
uv run python -m src.eval.run_grid --config configs/eval.yaml
```

To evaluate only the student:

```bash
uv run python -m src.eval.run_grid --config configs/eval.yaml --methods student
```

Metrics are written to:

```text
outputs/metrics/{method}/{axis_label}/{eval_pair_id}.json
```

The temporal metric uses Person A's RAFT backend through `src.flow.estimate_flow`.

## 13. Human study

Launch the Streamlit app on a cluster login node or visualization node with port forwarding:

```bash
uv run streamlit run src/eval/human_study/app.py -- \
  --eval-pairs data/eval_pairs.json \
  --outputs-root outputs \
  --responses outputs/metrics/human_study_responses.csv
```

Each saved response appends one CSV row containing participant ID, method, eval pair, alpha, and the two 1–5 Likert scores.

## 14. Common failure modes

### `flow.pt` missing during training

The shard was produced before the production triplet contract was updated. Remove old shards and rerun the data factory:

```bash
rm -f data/training_triplets/shard-*.tar
uv run python -m src.teacher.data_factory \
  --shard-index 0 \
  --total-shards 48 \
  --output-dir data/training_triplets \
  --config configs/teacher.yaml
```

### CUDA out of memory

Lower `configs/student.yaml`:

- `train.batch_size`
- `train.grad_accum` only if you need lower effective batch size
- `generation.n_inference_steps` for inference

Keep `train.n_frames=16` unless you regenerate triplets with a different contract.

### Missing local weights

Confirm `weights/` exists and contains the subdirectories written by `scripts/download_weights.sh`. The code falls back to Hugging Face model IDs when local directories are absent, but cluster runs are more reliable with local weights.

### SAM2 / Grounding DINO import errors

Person A's subject masks require source-installed SAM2/Grounding DINO support. Install those extras in the same `uv` environment according to the upstream repositories, then rerun structure extraction/data factory.

### AnyV2V baseline missing

Set `ANYV2V_ROOT` to the official AnyV2V checkout before running the `anyv2v_qrm` baseline.

### Eval grid skips outputs

`src.eval.run_grid` only evaluates videos it can find under the expected paths. Check that each method writes canonical sidecars and videos under `outputs/{method}/{eval_pair_id}.mp4` or one of the ablation-specific paths accepted by the grid runner.

## 15. Suggested final artifact checklist

Before writing results/report sections, collect:

```text
data/eval_pairs.json
outputs/teacher/*.mp4
outputs/student/*.mp4
outputs/baselines/*/*.mp4
outputs/student_ckpts/best.pt
outputs/metrics/**/*.json
outputs/metrics/human_study_responses.csv
```

Do not commit generated videos, checkpoints, raw data, training shards, metrics, or `proposal/` artifacts. They are intentionally ignored.




