"""Teacher-only baseline (Person A's teacher invoked from the eval harness).

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

This is the same teacher pipeline that produces outputs/teacher/, but
re-invoked here with the frozen teacher config so it lives in the eval
namespace alongside the other baselines for fair side-by-side comparison.
"""

from __future__ import annotations

from pathlib import Path

from ...contracts import OutputSidecar
from ._utils import BaselineRuntimeConfig, run_single_baseline_cli


def run_teacher_only(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    runtime: BaselineRuntimeConfig | None = None,
) -> OutputSidecar:
    """Invoke Person A's teacher pipeline with the frozen teacher config."""

    from ...teacher.pipeline import run_teacher

    return run_teacher(
        source_video=source_video,
        reference_image=reference_image,
        prompt=prompt,
        alpha=alpha,
        output_path=output_path,
        seed=seed,
        config_path=Path("configs/teacher.yaml"),
    )


def main(argv: list[str] | None = None) -> None:
    run_single_baseline_cli(run_teacher_only, __doc__ or "", argv=argv)


if __name__ == "__main__":
    main()
