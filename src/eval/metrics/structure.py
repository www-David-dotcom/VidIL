"""Structure-fidelity metrics.

Owned by: Person C.
See WORKLOAD.md §3.3 step 1.

Returns dataclass MetricResult(value: float, per_frame: list[float], sub_metric: str)
so the caller knows which fallback fired (pose_mse).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class MetricResult:
    value: float                                  # per-clip aggregate
    per_frame: list[float] = field(default_factory=list)
    sub_metric: str = ""                          # which fallback fired
    notes: str = ""


def pose_mse(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """Whole-body pose MSE with fallbacks.

    Tier 1: RTMPose 133-keypoint, when a person is detected in BOTH videos.
    Tier 2: MediaPipe 68 face landmarks, when only a face is detected.
    Tier 3: silhouette centroid distance, otherwise (e.g., dog clips).

    The `sub_metric` field of the returned MetricResult indicates which
    tier fired so cross-clip aggregation can group apples-to-apples.
    """
    raise NotImplementedError("Person C: WORKLOAD.md §3.3 step 1.")


def silhouette_iou(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """SAM 2 mask IoU on output vs source, mean over frames.

    Content-agnostic. The primary structure metric for non-face clips.
    """
    raise NotImplementedError("Person C: WORKLOAD.md §3.3 step 1.")


def edge_ssim(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """SSIM between binarized Canny edge maps. Content-agnostic."""
    raise NotImplementedError("Person C: WORKLOAD.md §3.3 step 1.")
