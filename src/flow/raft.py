"""RAFT optical-flow estimator.

Owned by: Person A.
See WORKLOAD.md §3.1 step 3.

torchvision's RAFT (and its pretrained weights) are imported lazily, so this
module imports without torchvision present; the network is only built when
``estimate_flow`` is actually called.
"""

from __future__ import annotations

import torch

from .. import io_util


def _load_raft(model: str, device: torch.device):
    """Lazily build a pretrained torchvision RAFT network in eval mode."""
    from torchvision.models.optical_flow import (
        Raft_Large_Weights,
        Raft_Small_Weights,
        raft_large,
        raft_small,
    )

    if model == "raft_small":
        net = raft_small(weights=Raft_Small_Weights.DEFAULT)
    elif model == "raft_large":
        net = raft_large(weights=Raft_Large_Weights.DEFAULT)
    else:
        raise ValueError(f"unknown RAFT model {model!r}; use 'raft_large' or 'raft_small'")
    return net.to(device).eval()


def estimate_flow(
    frames: torch.Tensor,
    model: str = "raft_large",
    device: str = "cuda",
) -> torch.Tensor:
    """Estimate forward optical flow between consecutive frames.

    Args:
        frames: ``(T, 3, H, W)`` float32 in [0, 1].
        model: ``"raft_large"`` or ``"raft_small"``.

    Returns:
        ``(T-1, 2, H, W)`` float32 flow; channel 0 = dx, channel 1 = dy.
    """
    if frames.dim() != 4 or frames.shape[1] != 3:
        raise ValueError(f"frames must be (T, 3, H, W); got {tuple(frames.shape)}")
    if frames.shape[0] < 2:
        raise ValueError("estimate_flow needs at least 2 frames")

    dev = io_util.resolve_device(device)
    net = _load_raft(model, dev)

    # RAFT expects inputs in [-1, 1].
    image1 = (frames[:-1] * 2.0 - 1.0).to(dev)
    image2 = (frames[1:] * 2.0 - 1.0).to(dev)
    with torch.no_grad():
        predictions = net(image1, image2)
    flow = predictions[-1] if isinstance(predictions, (list, tuple)) else predictions
    return flow.to(torch.float32).cpu()
