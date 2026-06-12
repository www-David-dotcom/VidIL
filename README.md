# Temporal Hidden-Subject Illusion

A 3-week multimodal-learning project that generates videos with **dual visual readings**: each output video looks like one thing up close (e.g. a Dalmatian playing) and another thing from far away or when blurred (e.g. Cai Xukun playing basketball). The hidden source subject is general — a person in motion, an animal, or a whole scene — not restricted to faces.

See [WORKLOAD.md](WORKLOAD.md) for the implementation plan and team workload split.

## Canonical demo

| Input | Concrete value |
|---|---|
| `source.mp4` | 5-second clip of Cai Xukun playing basketball |
| `reference.jpg` | A black-and-white dotted Dalmatian |
| Prompt | `"a black-and-white dotted dog playing, running, jumping outdoors"` |
| α (hiddenness) | 0.5 |

→ `output.mp4` is a 5-second clip of a Dalmatian whose motion-silhouette across frames secretly encodes Cai Xukun's basketball moves. See [WORKLOAD.md §0](WORKLOAD.md) for the full expected behaviour.

## Repository tour

```
project-root/
├── README.md            ← you are here
├── WORKLOAD.md          ← implementation plan, contracts, who-does-what
├── CLUSTER_WORKFLOW.md  ← end-to-end A100 cluster runbook
├── configs/             ← teacher / student / eval YAML configs
├── data/                ← references (committed), source videos & triplets (gitignored)
├── src/                 ← all source code (see Contracts below)
│   ├── contracts.py     ← THE three handoff contracts (read this first)
│   ├── mock.py          ← mock generators so each person can develop independently
│   ├── pipeline.py      ← top-level CLI: --teacher / --student
│   ├── structure/       ← Person A — S(x_t) extraction
│   ├── flow/            ← Person A — RAFT + softmax-splat warping
│   ├── teacher/         ← Person A — PTDiffusion + temporal pipeline + data factory
│   ├── student/         ← Person B — Hidden-Illusion Conditioner + training
│   └── eval/            ← Person C — metrics, baselines, ablation, human study
├── scripts/             ← weight/data download + SLURM launchers
└── outputs/             ← all generated artifacts (gitignored)
```

## Setup

We use [`uv`](https://docs.astral.sh/uv/) for environment management. All dependencies live in [`pyproject.toml`](pyproject.toml).

```bash
# 1. Install uv (one-time)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Sync dependencies (creates .venv automatically)
uv sync

# 3. Pull pretrained weights (~25 GB to ./weights)
bash scripts/download_weights.sh

# 4. Pull datasets (general subject videos + scene references — see WORKLOAD.md §2)
bash scripts/download_data.sh
#    Windows PowerShell alternative:
#    powershell -ExecutionPolicy Bypass -File scripts/download_data.ps1
```

Adding / removing dependencies:

```bash
uv add diffusers              # add a runtime dep to pyproject.toml + uv.lock
uv add --group dev ipython    # add to the dev group
uv remove streamlit           # remove
```

## Running

```bash
# Teacher (training-free; ~5 min/clip on one A100)
uv run python -m src.pipeline --teacher \
    --source data/source_videos/demo/cxk_basketball.mp4 \
    --reference data/references/dalmatian.jpg \
    --prompt "a black-and-white dotted dog playing, running, jumping outdoors" \
    --alpha 0.5 \
    --output outputs/teacher/cxk_dalmatian.mp4

# Student (after training; ~20 sec/clip on one A100)
uv run python -m src.pipeline --student \
    --source data/source_videos/demo/cxk_basketball.mp4 \
    --reference data/references/dalmatian.jpg \
    --prompt "a black-and-white dotted dog playing, running, jumping outdoors" \
    --alpha 0.5 \
    --output outputs/student/cxk_dalmatian.mp4 \
    --checkpoint outputs/student_ckpts/best.pt
```

## The three contracts (read [src/contracts.py](src/contracts.py))

All three teammates work concurrently because the handoffs are frozen as code types, not prose:

1. **Structure stack** `S(x_t)` — a `(T, 5, H, W)` tensor produced by Person A, consumed by Persons A's teacher and B's student.
2. **Training triplet** — a webdataset shard of `(structure, reference, alpha, target_video)` samples produced by Person A's data factory, consumed by Person B's training loop.
3. **Output video sidecar** — an `.mp4` + `.json` pair produced by Persons A / B / C and consumed by Person C's evaluation.

Each person can develop against `src/mock.py` until the upstream contract is real.

## Who owns what

See [WORKLOAD.md §3](WORKLOAD.md) for the full split. Quick summary:

| Person | Subtree | Ships |
|---|---|---|
| A | `src/structure/`, `src/flow/`, `src/teacher/` | Structure extraction, optical flow, teacher pipeline, training-data factory, teacher inference on the 30 eval pairs |
| B | `src/student/` | Adapter architecture, training loop + hyperparameter search, student inference on the 30 eval pairs |
| C | `src/eval/` | All metrics, all baselines, eval-pair freeze, ablation grid, human study, results writeup |
