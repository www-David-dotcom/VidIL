"""Teacher-only baseline (Person A's teacher invoked from the eval harness).

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

This is the same teacher pipeline that produces outputs/teacher/, but
re-invoked here with a frozen pinned config so it lives in the eval
namespace alongside the other baselines for fair side-by-side comparison.
"""

from __future__ import annotations

from pathlib import Path

from ...contracts import METHOD_BASELINE_TEACHER_ONLY, OutputSidecar


def run_teacher_only(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
) -> OutputSidecar:
    """Wraps src.teacher.run_teacher with a pinned config for eval."""
    raise NotImplementedError(
        "Person C: import src.teacher.pipeline.run_teacher and invoke "
        "it with the eval-pinned config in configs/eval.yaml."
    )
