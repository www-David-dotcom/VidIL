Start an autonomous coding-agent session to make this project runnable end-to-end on the current cluster and to execute the project workflow as far as the available credentials, data access, GPU resources, and wall time allow.

## 0. First principles

You are a coding agent and an experiment operator. Your job is to do the whole experiment not some baby pipeline checks. You should:

- understand the intended research objective from `WORKLOAD.md`;
- understand the operational workflow from `CLUSTER_WORKFLOW.md`;
- compare those documents with the actual repository state;
- fix environment, dependency, code, script, and configuration blockers;
- run each workflow stage with validation;
- iterate on failures instead of silently skipping or falling back;
- keep a clean, reproducible worklog.

Treat `CLUSTER_WORKFLOW.md` as the main runbook, but do not follow it blindly if the repository has drifted. When docs and code disagree, inspect the code, update the implementation or docs as needed, and record the decision in the worklog.

## 1. Branching and working tree rules

1. Start by recording the current branch, commit, and git status.
2. Create a new branch from the current `HEAD`, for example:
   - `autopilot/experiment`
3. Do not rewrite history.
4. Commit on large changes.
5. Generated data, checkpoints, videos, metrics, caches, and temporary test artifacts must not be committed.

## 2. Required reading before execution

Read these files before changing code or running heavy commands:

1. `WORKLOAD.md` — understand the target system, success criteria, data/model contracts, and expected outputs. Ignore only the old Person A/B/C labor split; keep the technical contracts.
2. `CLUSTER_WORKFLOW.md` — understand the intended execution order.
3. `pyproject.toml`, `uv.lock`, and relevant scripts/configs referenced by `CLUSTER_WORKFLOW.md`.
4. Any `README`, `CLAUDE.md`, or project-specific instructions if present.

After reading, write `worklog/worklog_000.md` summarizing:

- the project objective in your own words;
- the pipeline stages you will run;
- expected major artifacts;
- detected cluster hardware/software facts;
- risks, external credentials needed, and likely long-running stages.

## 3. Environment adaptation

The workflow has been verified on an A100-SXM40, 7-GPU, CUDA 12.1 cluster. The current cluster may differ. Before running the full workflow:

1. Detect and record:
   - OS and shell;
   - Python version;
   - `uv` version;
   - CUDA toolkit/runtime version;
   - GPU model(s), count, memory, and compute capability if available;
   - NVIDIA driver version;
   - available disk space in the project/data/output locations.
2. Use `uv` as the environment manager. Prefer `uv sync`, `uv add`, `uv remove`, and lockfile updates over manual dependency edits.
3. If PyTorch/CUDA wheels or other GPU dependencies are incompatible with this cluster, modify `pyproject.toml`/`uv.lock` or setup scripts so the environment matches the detected hardware.
4. Install source/external extras only when required by the workflow, and document the exact commands and revisions.
5. After environment changes, validate imports and GPU availability with minimal commands that do not leave junk files behind.
6. Do not downgrade to CPU-only execution for GPU-required stages unless the user explicitly approves; fix the GPU environment instead.

## 4. Execution order

Follow the project workflow in this order, validating each stage before proceeding:

1. Environment setup and dependency validation.
2. Hugging Face / external authentication checks and pretrained weight download.
3. Raw dataset download.
4. Dataset integrity checks: confirm downloads are complete, archives/parquet files are readable, and expected directories/files exist.
5. Data normalization into the layout expected by the data factory.
6. Normalized data validation: check clip counts, frame decodability, frame count/fps/resolution requirements, reference image availability, and manifest consistency.
7. Freeze or verify `data/eval_pairs.json` only after stable normalized data exists.
8. Launch the teacher/data-factory shard generation.
9. Validate WebDataset shard schema and sample contents, including `structure.pt`, `flow.pt`, `reference.jpg`, `alpha.txt`, and `target.mp4`.
10. Launch student training using a GPU/process count appropriate to the detected cluster.
11. Validate checkpoints, logs, and training loss/metric behavior.
12. Generate teacher outputs for eval pairs.
13. Generate student outputs for eval pairs using the selected checkpoint.
14. Run baselines where all required dependencies are available. If a baseline dependency such as AnyV2V is missing, install/configure it rather than skipping; only mark blocked if external access or user action is genuinely required.
15. Run the evaluation grid.
16. Summarize metrics and identify the best/current run.
17. Perform at least one self-evolution pass: analyze failures or weak metrics, implement a justified improvement, rerun the minimal affected stages, and compare against the previous result.

## 5. Failure-handling policy

Do not silently skip, stub, fake, or replace a failing stage with an easier fallback.

For each failure:

1. Capture the exact command, exit code, relevant logs, and traceback.
2. Identify the root cause: environment, dependency, missing credential, data corruption, code bug, resource limit, or configuration mismatch.
3. Fix the root cause when possible.
4. Rerun the failed command or the smallest valid stage that proves the fix.
5. Validate the produced artifacts.
6. Record the failure, fix, and validation in the current worklog.

Examples:

- If a dataset download is incomplete, redownload or repair the downloader, then verify file integrity and extraction/decoding.
- If training reports missing `flow.pt`, do not bypass flow usage; delete/regenerate incompatible shards using the current data-factory contract.
- If CUDA OOM occurs, tune batch size, gradient accumulation, precision, process count, or memory settings while preserving the data/model contract.
- If authentication or license acceptance is required, stop that stage, clearly state the exact user action needed, and continue only after credentials are available.

## 6. Validation requirements

Every stage must end with an explicit validation step. Use lightweight checks where possible, but do not mistake a smoke test for full validation.

Minimum validations include:

- `uv sync` succeeds and key imports work.
- GPU-backed PyTorch is available for GPU stages.
- Required weight directories/files exist after download.
- Raw data directories contain expected datasets and readable files.
- Normalized videos are decodable and meet expected fps/frame/resolution constraints.
- `data/eval_pairs.json` references files that exist.
- Training shards contain the documented schema and readable tensors/media.
- Training writes `last.pt` and, if applicable, `best.pt`.
- Generated videos exist, are decodable, and have contract-compliant sidecars.
- Evaluation metrics JSON files exist and are parseable.

## 7. Self-evolution policy

After each complete experiment round or meaningful partial round:

1. Inspect metrics, logs, sample outputs, and failure modes.
2. Identify the highest-impact deficiency.
3. Implement one targeted improvement at a time.
4. Rerun only the affected stages needed to measure the improvement.
5. Compare before/after results in the worklog.

Do not make speculative large rewrites without evidence. Prefer small, testable upgrades that improve reliability, quality, speed, or reproducibility.

## 8. Worklog requirements

Create a `worklog/` directory if it does not exist. For every major stage or experiment round, create a new sequential file:

```text
worklog/worklog_000.md
worklog/worklog_001.md
worklog/worklog_002.md
...
```

Each worklog must contain:

```markdown
# Worklog <id>: <short stage title>

## Objective
What is the objective of this execution? Examples: environment setup, download weights, download data, normalize data, launch data factory, train student, evaluate outputs, self-evolution pass.

## Starting state
- Branch and commit:
- Relevant existing artifacts:
- Cluster facts/resources:

## Commands run
List exact commands, working directory, important environment variables, and job IDs/PIDs if relevant.

## Results
What completed successfully? What artifacts were produced? Include paths, counts, and validation results.

## Failures and fixes
For each failure: symptom, root cause, fix, rerun command, and validation.

## Analysis
What do the results mean? Are there quality, correctness, performance, or reproducibility issues?

## Upgrades or next actions
What was improved compared with the last round? What remains blocked or should be done next?
```

Keep worklogs factual and reproducible. Do not hide failed attempts.

## 9. Cleanliness rules

1. Remove temporary files created only for debugging, smoke tests, screenshots, scratch scripts, and one-off probes after they are no longer needed.
2. If a helper script becomes generally useful, put it in an appropriate `scripts/` location with a clear name and keep it; otherwise delete it.
3. Keep generated bulk artifacts under the project-designated ignored directories such as `data/`, `weights/`, `outputs/`, and `worklog/`.
4. Before finishing, run `git status` and summarize exactly which tracked files changed and which untracked files/directories were intentionally produced.

## 10. Reporting and stopping conditions

Continue autonomously until one of these happens:

1. The full workflow has completed, metrics are generated, and at least one self-evolution pass has been attempted and documented.
2. A stage is blocked by an external requirement the agent cannot satisfy, such as manual license acceptance, missing credentials, unavailable GPU allocation, insufficient disk quota, or cluster policy.
3. A destructive or costly action requires explicit user approval.
4. The session wall time is ending.

When stopping, report:

- current branch and commit;
- completed stages and validations;
- failed or blocked stages with exact reasons;
- important artifact paths;
- code/config changes made;
- temporary files cleaned up;
- recommended next command or next decision.
