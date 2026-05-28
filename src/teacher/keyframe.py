"""Keyframe scheduling for the teacher pipeline.

Owned by: Person A.
See WORKLOAD.md §3.1 step 5.
"""

from __future__ import annotations

import torch


def select_keyframe_indices(
    flow: torch.Tensor,
    base_interval: int = 8,
    scene_change_threshold: float = 4.0,
) -> list[int]:
    """Pick keyframe indices, biased by scene-change detection.

    Strategy:
        1. Start with regular keyframes every `base_interval` frames.
        2. Additionally insert a keyframe whenever the mean flow magnitude
           between t and t+1 exceeds `scene_change_threshold` (px).

    Args:
        flow: (T-1, 2, H, W) flow tensor from src.flow.estimate_flow.
        base_interval: regular keyframe period.
        scene_change_threshold: extra keyframe trigger.

    Returns:
        Sorted list of keyframe indices into the source video.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 5."
    )
