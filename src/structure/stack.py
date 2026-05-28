"""Build the canonical 5-channel S(x_t) tensor (Contract 1).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

This module is the SINGLE producer of structure tensors. Persons B and C
consume from `data/structures/{clip_id}.pt`; they do not call the
underlying extractors directly.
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


def build_structure_stack(
    video_path: Path,
    resolution: int = 512,
    device: str = "cuda",
) -> torch.Tensor:
    """Build the canonical structure tensor for a clip.

    Composes:
        ch 0 = subject_mask          (silhouette.extract_subject_mask)
        ch 1 = edges                  (edges.extract_edges)
        ch 2 = depth                  (depth.extract_depth)
        ch 3 = low_freq_luminance     (edges.extract_low_freq_luminance)
        ch 4 = face_landmark_heatmap  (landmarks.extract_face_landmark_heatmap)

    Returns:
        (T, 5, H, W) float32 tensor in [0, 1]. Validates against Contract 1.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 2. "
        "Stack the five per-frame maps along dim=1 and validate via "
        "src.contracts.assert_structure_tensor."
    )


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
    "build_structure_stack",
    "save_structure",
    "load_structure",
    "STRUCTURE_CHANNELS",
    "N_STRUCTURE_CHANNELS",
]
