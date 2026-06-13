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
    batch_size: int = 16,
) -> torch.Tensor:
    """Estimate forward optical flow between consecutive frames.

    Args:
        frames: ``(T, 3, H, W)`` float32 in [0, 1].
        model: ``"raft_large"`` or ``"raft_small"``.
        batch_size: number of adjacent frame pairs to process per RAFT forward pass.

    Returns:
        ``(T-1, 2, H, W)`` float32 flow; channel 0 = dx, channel 1 = dy.
    """
    if frames.dim() != 4 or frames.shape[1] != 3:
        raise ValueError(f"frames must be (T, 3, H, W); got {tuple(frames.shape)}")
    if frames.shape[0] < 2:
        raise ValueError("estimate_flow needs at least 2 frames")
    if batch_size <= 0:
        raise ValueError(f"RAFT batch_size must be positive; got {batch_size}")

    dev = io_util.resolve_device(device)
    net = _load_raft(model, dev)

    flows: list[torch.Tensor] = []
    for start in range(0, frames.shape[0] - 1, batch_size):
        end = min(start + batch_size, frames.shape[0] - 1)
        # RAFT expects inputs in [-1, 1]. Keep batches contiguous for cuDNN/grid_sample.
        image1 = (frames[start:end] * 2.0 - 1.0).contiguous().to(dev)
        image2 = (frames[start + 1 : end + 1] * 2.0 - 1.0).contiguous().to(dev)
        with torch.inference_mode():
            predictions = net(image1, image2)
        flow = predictions[-1] if isinstance(predictions, (list, tuple)) else predictions
        flows.append(flow.to(torch.float32).cpu())
    return torch.cat(flows, dim=0)
