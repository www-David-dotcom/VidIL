"""Softmax-splat forward warping (pure PyTorch).

Forward warping moves each source pixel ``p`` to its destination ``p + flow(p)``.
Because several source pixels can land on the same destination, collisions are
resolved by softmax splatting (Niklaus & Liu, CVPR 2020): each splat is weighted
by ``exp(score)`` and the destination value is the weighted average. With no
score, weighting is uniform (a plain averaging splat). Each source pixel is
distributed over its four neighbouring destination pixels (bilinear splatting).

This is a self-contained CPU/GPU implementation — no compiled CUDA extension.
"""

from __future__ import annotations

import torch


def softmax_splat_warp(
    frame: torch.Tensor,
    flow: torch.Tensor,
    score: torch.Tensor | None = None,
) -> torch.Tensor:
    """Forward-warp ``frame`` by ``flow`` using softmax splatting.

    Args:
        frame: ``(3, H, W)`` or ``(B, 3, H, W)`` float image(s).
        flow: ``(2, H, W)`` or ``(B, 2, H, W)``; channel 0 = dx, channel 1 = dy.
        score: optional ``(1, H, W)`` or ``(B, 1, H, W)`` per-pixel softmax score.
            If None, splats are weighted uniformly.

    Returns:
        Warped frame, same shape as ``frame``.
    """
    squeeze = frame.dim() == 3
    if squeeze:
        frame = frame.unsqueeze(0)
        flow = flow.unsqueeze(0)
        if score is not None:
            score = score.unsqueeze(0)

    B, C, H, W = frame.shape
    device, dtype = frame.device, frame.dtype

    ys, xs = torch.meshgrid(
        torch.arange(H, device=device, dtype=dtype),
        torch.arange(W, device=device, dtype=dtype),
        indexing="ij",
    )
    dst_x = xs.expand(B, -1, -1) + flow[:, 0]  # (B, H, W)
    dst_y = ys.expand(B, -1, -1) + flow[:, 1]

    if score is None:
        weight = torch.ones(B, 1, H, W, device=device, dtype=dtype)
    else:
        weight = torch.exp(score - score.amax())  # max-subtraction guards overflow
    value = frame * weight  # (B, C, H, W)

    x0 = torch.floor(dst_x)
    y0 = torch.floor(dst_y)
    x1 = x0 + 1.0
    y1 = y0 + 1.0
    wx1 = dst_x - x0
    wx0 = 1.0 - wx1
    wy1 = dst_y - y0
    wy0 = 1.0 - wy1

    num = torch.zeros(B, C, H * W, device=device, dtype=dtype)
    den = torch.zeros(B, 1, H * W, device=device, dtype=dtype)
    value_flat = value.reshape(B, C, H * W)
    weight_flat = weight.reshape(B, 1, H * W)

    corners = (
        (x0, y0, wx0 * wy0),
        (x1, y0, wx1 * wy0),
        (x0, y1, wx0 * wy1),
        (x1, y1, wx1 * wy1),
    )
    for cx, cy, cw in corners:
        valid = (cx >= 0) & (cx <= W - 1) & (cy >= 0) & (cy <= H - 1)
        idx = (cy.clamp(0, H - 1) * W + cx.clamp(0, W - 1)).long().reshape(B, 1, H * W)
        splat = (cw * valid).reshape(B, 1, H * W)
        num.scatter_add_(2, idx.expand(B, C, H * W), splat * value_flat)
        den.scatter_add_(2, idx, splat * weight_flat)

    out = torch.where(den > 0, num / den.clamp_min(1e-12), torch.zeros_like(num))
    out = out.reshape(B, C, H, W)
    if squeeze:
        out = out.squeeze(0)
    return out.float()
