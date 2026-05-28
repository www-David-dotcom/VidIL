"""Optical flow + warping — Person A.

Public API:
    estimate_flow(frames) -> (T-1, 2, H, W) flow tensor
    softmax_splat_warp(frame, flow) -> warped frame

See WORKLOAD.md §3.1 step 3.
"""

from .raft import estimate_flow
from .warp import softmax_splat_warp

__all__ = ["estimate_flow", "softmax_splat_warp"]
