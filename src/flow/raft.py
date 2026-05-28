"""RAFT optical-flow estimator.

Owned by: Person A.
See WORKLOAD.md §3.1 step 3.
"""

from __future__ import annotations

import torch


def estimate_flow(
    frames: torch.Tensor,
    model: str = "raft_large",
    device: str = "cuda",
) -> torch.Tensor:
    """Estimate forward optical flow between consecutive frames.

    Args:
        frames: (T, 3, H, W) float32 in [0, 1].
        model: "raft_large" or "raft_small" from torchvision.models.optical_flow.

    Returns:
        (T-1, 2, H, W) float32 flow tensor; channel 0 = dx, channel 1 = dy.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 3. "
        "Use torchvision.models.optical_flow.raft_large with pretrained weights."
    )
