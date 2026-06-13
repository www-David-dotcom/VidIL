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


def _run_dpt(
    frames: torch.Tensor,
    model: str,
    device: str,
    log: Callable[[str], None] | None = None,
    batch_size: int = 8,
) -> torch.Tensor:
    """Lazily run DPT on ``(T,3,H,W)`` frames -> raw ``(T, H, W)`` depth."""
    if batch_size <= 0:
        raise ValueError(f"DPT batch_size must be positive; got {batch_size}")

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

    n_frames, _, H, W = frames.shape
    n_batches = (n_frames + batch_size - 1) // batch_size
    if log:
        log(f"depth: running DPT in batches batch_size={batch_size} total_frames={n_frames} on {dev}")

    outputs: list[torch.Tensor] = []
    for batch_idx, start in enumerate(range(0, n_frames, batch_size), start=1):
        end = min(start + batch_size, n_frames)
        if log:
            log(f"depth: DPT batch {batch_idx}/{n_batches} frames={start}:{end}")
        images = list(
            (frames[start:end].clamp(0.0, 1.0) * 255.0)
            .round()
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        inputs = processor(images=images, return_tensors="pt").to(dev)
        if log:
            log(f"depth: running DPT forward pass on {dev}")
        with torch.inference_mode():
            predicted = net(**inputs).predicted_depth  # (B, h, w)
        if log:
            log(f"depth: raw DPT batch output shape={tuple(predicted.shape)}; resizing to {(H, W)}")
        predicted = torch.nn.functional.interpolate(
            predicted.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False
        ).squeeze(1)
        outputs.append(predicted.to(torch.float32).cpu())

    return torch.cat(outputs, dim=0)


def depth_from_frames(
    frames: torch.Tensor,
    model: str = "intel/dpt-hybrid-midas",
    device: str = "cuda",
    log: Callable[[str], None] | None = None,
    batch_size: int = 8,
) -> torch.Tensor:
    """Monocular depth for ``(T,3,H,W)`` frames -> ``(T, H, W)`` float32 in [0, 1]."""
    if log:
        log("depth: normalizing DPT depth maps")
    return _normalize_depth_maps(_run_dpt(frames, model, device, log, batch_size=batch_size))


def extract_depth(
    video_path: Path,
    resolution: int = 512,
    model: str = "intel/dpt-hybrid-midas",
    device: str = "cuda",
    batch_size: int = 8,
) -> torch.Tensor:
    """Monocular depth per frame, normalized to [0, 1] (closer = higher)."""
    return depth_from_frames(read_video_frames(video_path, resolution), model, device, batch_size=batch_size)
