"""Temporal-coherence metric.

Owned by: Person C.
See WORKLOAD.md §3.3 step 1.
"""

from __future__ import annotations

from pathlib import Path

from .structure import MetricResult


def warp_error(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """Mean ‖y_{t+1} − W(y_t, F_{t→t+1})‖₁ over t.

    Uses RAFT for flow (src.flow.raft.estimate_flow) and the same
    softmax-splat warp Person A uses. Lower is more temporally coherent.
    """
    raise NotImplementedError("Person C: WORKLOAD.md §3.3 step 1.")
