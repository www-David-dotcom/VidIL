"""Temporal-coherence metric.

Owned by: Person C.
See WORKLOAD.md section 3.3 step 1.
"""

from __future__ import annotations

from pathlib import Path

from .structure import MetricResult


def warp_error(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """Mean ||y_{t+1} - W(y_t, F_{t->t+1})||_1 over t using Person A's RAFT.

    The flow backend is the canonical ``src.flow.estimate_flow`` module from
    Person A. Flow is estimated on the output video itself, then used to warp
    each output frame forward to its successor.
    """

    _ = source_video, reference_image
    import torch

    from ...flow import estimate_flow, softmax_splat_warp
    from ...io_util import read_video_frames

    frames = read_video_frames(output_video)
    if frames.shape[0] == 0:
        raise ValueError(f"No decodable frames found in output video: {output_video}")
    if frames.shape[0] == 1:
        return MetricResult(
            value=0.0,
            per_frame=[],
            sub_metric="warp_error",
            notes="backend=none; single-frame video has no temporal transitions",
        )

    flow = estimate_flow(frames)
    scores = []
    for t in range(frames.shape[0] - 1):
        warped = softmax_splat_warp(frames[t], flow[t])
        scores.append(float(torch.mean(torch.abs(frames[t + 1] - warped))))
    return MetricResult(
        value=float(sum(scores) / len(scores)),
        per_frame=scores,
        sub_metric="warp_error",
        notes=f"backend=src.flow.raft; n_transitions={len(scores)}",
    )
