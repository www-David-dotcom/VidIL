"""Distributed data factory — produces ~60K training triplets.

Owned by: Person A.
See WORKLOAD.md §3.1 step 6.

Driven by `scripts/launch_data_factory.sh` as a SLURM array job across all
48 A100 GPUs. Each shard is self-contained, so Person B's training loop
can stream new shards as they land on shared NFS.

CLI:
    python -m src.teacher.data_factory \
        --shard-index $SLURM_ARRAY_TASK_ID \
        --total-shards 48 \
        --output-dir data/training_triplets
"""

from __future__ import annotations

import argparse
from pathlib import Path


def run_shard(
    shard_index: int,
    total_shards: int,
    output_dir: Path,
    config_path: Path | None = None,
) -> Path:
    """Generate this shard's slice of training triplets.

    Pseudocode:
        clips = enumerate_source_clips()         # CelebV-HQ + HDTF subset
        refs  = enumerate_references()           # data/references/
        alphas = [0.2, 0.4, 0.6, 0.8]
        jobs  = list(product(clips, refs, alphas))
        my_jobs = jobs[shard_index::total_shards]
        with webdataset.ShardWriter(...) as writer:
            for clip, ref, alpha in my_jobs:
                S = build_structure_stack(clip)
                target = run_teacher(clip, ref, default_prompt(ref), alpha, ...)
                if not passes_quality_gates(target, S, ref):
                    continue
                writer.write({'clip_id': ..., 'structure.pt': S, ...})

    Returns:
        Path to the produced shard file.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 6. "
        "Use webdataset.ShardWriter; gate quality with DINOv2 similarity and "
        "silhouette IoU thresholds."
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard-index", type=int, required=True)
    p.add_argument("--total-shards", type=int, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("data/training_triplets"))
    p.add_argument("--config", type=Path, default=Path("configs/teacher.yaml"))
    args = p.parse_args()
    run_shard(args.shard_index, args.total_shards, args.output_dir, args.config)


if __name__ == "__main__":
    main()
