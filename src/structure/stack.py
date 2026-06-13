"""Build the canonical 5-channel S(x_t) tensor (Contract 1).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

This module is the SINGLE producer of structure tensors. Persons B and C
consume from `data/structures/{clip_id}.pt`; they do not call the
underlying extractors directly.

The clip is decoded once and the shared frames are fed to every channel
extractor, so all five maps are perfectly aligned.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from ..contracts import (
    N_STRUCTURE_CHANNELS,
    STRUCTURE_CHANNELS,
    assert_structure_tensor,
    structure_path,
)
from ..io_util import read_video_frames, resolve_device
from .depth import depth_from_frames
from .edges import edges_from_frames, low_freq_from_frames
from .landmarks import landmark_heatmap_from_frames
from .silhouette import subject_mask_from_frames


def build_structure_stack(
    video_path: Path,
    resolution: int = 512,
    device: str = "cuda",
    log: Callable[[str], None] | None = None,
    max_frames: int | None = None,
    depth_batch_size: int = 8,
) -> torch.Tensor:
    """Build the canonical structure tensor for a clip.

    Composes (channel order fixed by ``contracts.STRUCTURE_CHANNELS``):
        ch 0 = subject_mask          (silhouette.subject_mask_from_frames)
        ch 1 = edges                 (edges.edges_from_frames)
        ch 2 = depth                 (depth.depth_from_frames)
        ch 3 = low_freq_luminance    (edges.low_freq_from_frames)
        ch 4 = landmark_heatmap      (landmarks.landmark_heatmap_from_frames; optional, face-conditional)

    Returns:
        ``(T, 5, H, W)`` float32 tensor in [0, 1]. Validated against Contract 1.
    """
    dev = str(resolve_device(device))
    if log:
        log(f"structure: resolved device={dev}; decoding video at {resolution}x{resolution}")
    frames = read_video_frames(video_path, resolution)  # (T, 3, H, W)
    if max_frames is not None:
        if max_frames <= 0:
            raise ValueError(f"max_frames must be positive; got {max_frames}")
        if log:
            log(f"structure: limiting decoded frames to first {max_frames}; before={frames.shape[0]}")
        frames = frames[:max_frames].contiguous()
    if log:
        log(f"structure: decoded frames shape={tuple(frames.shape)} dtype={frames.dtype}")

    if log:
        log("structure: channel 0 subject mask start (Grounding DINO + SAM2)")
    subject_mask = subject_mask_from_frames(frames, device=dev, log=log)
    if log:
        log(f"structure: channel 0 subject mask done shape={tuple(subject_mask.shape)}")

    if log:
        log("structure: channel 1 edges start (Canny)")
    edges = edges_from_frames(frames)
    if log:
        log(f"structure: channel 1 edges done shape={tuple(edges.shape)}")

    if log:
        log("structure: channel 2 depth start (DPT/MiDaS)")
    depth = depth_from_frames(frames, device=dev, log=log, batch_size=depth_batch_size)
    if log:
        log(f"structure: channel 2 depth done shape={tuple(depth.shape)}")

    if log:
        log("structure: channel 3 low-frequency luminance start")
    low_freq = low_freq_from_frames(frames)
    if log:
        log(f"structure: channel 3 low-frequency luminance done shape={tuple(low_freq.shape)}")

    if log:
        log("structure: channel 4 face landmarks start (MediaPipe)")
    landmarks = landmark_heatmap_from_frames(frames, device=dev, log=log)
    if log:
        log(f"structure: channel 4 face landmarks done shape={tuple(landmarks.shape)}")

    stack = torch.stack([subject_mask, edges, depth, low_freq, landmarks], dim=1).clamp(0.0, 1.0).to(torch.float32)
    if log:
        log(f"structure: stacked tensor shape={tuple(stack.shape)}; validating contract")
    assert_structure_tensor(stack)
    if log:
        log("structure: contract validation done")
    return stack


def save_structure(clip_id: str, tensor: torch.Tensor, root: Path | None = None) -> Path:
    """Persist a structure tensor to its canonical path.

    Raises if the tensor does not satisfy Contract 1.
    """
    assert_structure_tensor(tensor)
    path = structure_path(clip_id) if root is None else structure_path(clip_id, root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor, path)
    return path


def load_structure(clip_id: str, root: Path | None = None) -> torch.Tensor:
    """Load a structure tensor from its canonical path. Validates Contract 1."""
    path = structure_path(clip_id) if root is None else structure_path(clip_id, root=root)
    t = torch.load(path, map_location="cpu")
    assert_structure_tensor(t)
    return t


__all__ = [
    "N_STRUCTURE_CHANNELS",
    "STRUCTURE_CHANNELS",
    "build_structure_stack",
    "load_structure",
    "save_structure",
]
