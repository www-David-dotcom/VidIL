"""Softmax-splat forward warping.

Owned by: Person A.
See WORKLOAD.md §3.1 step 3.

Forward warping (move source pixels to destination locations) is
fundamentally lossy because multiple source pixels can land on the same
destination. Softmax-splat (Niklaus & Liu, CVPR 2020) resolves collisions
by weighting splats with a softmax of a per-pixel score (typically depth
or feature similarity).
"""

from __future__ import annotations

import torch


def softmax_splat_warp(
    frame: torch.Tensor,
    flow: torch.Tensor,
    score: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward-warp `frame` by `flow` using softmax splatting.

    Args:
        frame: (3, H, W) or (B, 3, H, W) float32 image(s).
        flow: (2, H, W) or (B, 2, H, W) flow field with same spatial dims.
        score: optional (1, H, W) or (B, 1, H, W) per-pixel softmax score.
            If None, uses uniform weighting (equivalent to averaging splats).

    Returns:
        Warped frame, same shape as input frame.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 3. "
        "Vendor sniklaus/softmax-splatting (single .py file under src/flow/) "
        "and expose this thin wrapper around it."
    )
