"""Depth maps — channel 2 of S(x_t).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.
"""

from __future__ import annotations

from pathlib import Path

import torch


def extract_depth(
    video_path: Path,
    resolution: int = 512,
    model: str = "intel/dpt-hybrid-midas",
    device: str = "cuda",
) -> torch.Tensor:
    """Monocular depth per frame, normalized to [0, 1].

    Returns:
        Tensor of shape (T, H, W), float32 in [0, 1]. Closer = higher value.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 2. "
        "Use DPT (intel/dpt-hybrid-midas) via transformers AutoImageProcessor."
    )
