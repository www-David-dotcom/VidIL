"""Metric package — Person C.

All six metrics in WORKLOAD.md §3.3 step 1. Each is a pure function
    (output_video, source_video, reference_image) -> MetricResult

Person B imports this package for intra-training validation.
"""

from .reference import clip_i_ref, dinov2_ref
from .structure import edge_ssim, pose_mse, silhouette_iou
from .temporal import warp_error

__all__ = [
    "clip_i_ref",
    "dinov2_ref",
    "edge_ssim",
    "pose_mse",
    "silhouette_iou",
    "warp_error",
]
