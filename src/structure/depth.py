"""Depth maps — channel 2 of S(x_t).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

DPT (MiDaS-family) predicts an inverse-depth-like map where nearer surfaces
already have larger values, so normalization is a plain per-frame min-max to
[0, 1] with no inversion (closer = higher). The model is imported lazily.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from ..io_util import read_video_frames, resolve_device


def _normalize_depth_maps(raw: torch.Tensor) -> torch.Tensor:
    """Per-frame min-max normalize ``(T, H, W)`` depth to [0, 1] (closer = higher).

    A constant frame (zero range) maps to all-zeros.
    """
    raw = raw.to(torch.float32)
    flat = raw.reshape(raw.shape[0], -1)
    mn = flat.min(dim=1).values.view(-1, 1, 1)
    mx = flat.max(dim=1).values.view(-1, 1, 1)
    out = (raw - mn) / (mx - mn).clamp_min(1e-8)
    return out.clamp_(0.0, 1.0)


def _run_dpt(frames: torch.Tensor, model: str, device: str, log: Callable[[str], None] | None = None) -> torch.Tensor:
    """Lazily run DPT on ``(T,3,H,W)`` frames -> raw ``(T, H, W)`` depth."""
    if log:
        log("depth: importing/loading DPT processor/model")
    from transformers import AutoImageProcessor, DPTForDepthEstimation

    from ..contracts import WEIGHTS_ROOT

    dev = resolve_device(device)
    local = WEIGHTS_ROOT / "dpt-midas"
    source = str(local) if local.exists() else model
    if log:
        log(f"depth: DPT source={source}; device={dev}")
    processor = AutoImageProcessor.from_pretrained(source)
    net = DPTForDepthEstimation.from_pretrained(source).to(dev).eval()

    _, _, H, W = frames.shape
    if log:
        log(f"depth: preparing {frames.shape[0]} frame(s) for DPT")
    images = list(
        (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    )
    inputs = processor(images=images, return_tensors="pt").to(dev)
    if log:
        log("depth: running DPT forward pass")
    with torch.no_grad():
        predicted = net(**inputs).predicted_depth  # (T, h, w)
    if log:
        log(f"depth: raw DPT output shape={tuple(predicted.shape)}; resizing to {(H, W)}")
    predicted = torch.nn.functional.interpolate(
        predicted.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
    ).squeeze(1)
    return predicted.float().cpu()


def depth_from_frames(
    frames: torch.Tensor,
    model: str = "intel/dpt-hybrid-midas",
    device: str = "cuda",
    log: Callable[[str], None] | None = None,
) -> torch.Tensor:
    """Monocular depth for ``(T,3,H,W)`` frames -> ``(T, H, W)`` float32 in [0, 1]."""
    if log:
        log("depth: normalizing DPT depth maps")
    return _normalize_depth_maps(_run_dpt(frames, model, device, log))


def extract_depth(
    video_path: Path,
    resolution: int = 512,
    model: str = "intel/dpt-hybrid-midas",
    device: str = "cuda",
) -> torch.Tensor:
    """Monocular depth per frame, normalized to [0, 1] (closer = higher)."""
    return depth_from_frames(read_video_frames(video_path, resolution), model, device)
