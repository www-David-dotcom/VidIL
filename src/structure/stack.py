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
) -> torch.Tensor:
    """Build the canonical structure tensor for a clip.

    Composes (channel order fixed by ``contracts.STRUCTURE_CHANNELS``):
        ch 0 = subject_mask          (silhouette.subject_mask_from_frames)
        ch 1 = edges                 (edges.edges_from_frames)
        ch 2 = depth                 (depth.depth_from_frames)
        ch 3 = low_freq_luminance    (edges.low_freq_from_frames)
        ch 4 = face_landmark_heatmap (landmarks.landmark_heatmap_from_frames)

    Returns:
        ``(T, 5, H, W)`` float32 tensor in [0, 1]. Validated against Contract 1.
    """
    dev = str(resolve_device(device))
    frames = read_video_frames(video_path, resolution)  # (T, 3, H, W)

    channels = [
        subject_mask_from_frames(frames, device=dev),
        edges_from_frames(frames),
        depth_from_frames(frames, device=dev),
        low_freq_from_frames(frames),
        landmark_heatmap_from_frames(frames, device=dev),
    ]
    stack = torch.stack(channels, dim=1).clamp(0.0, 1.0).to(torch.float32)
    assert_structure_tensor(stack)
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
