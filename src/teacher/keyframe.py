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
        1. Regular keyframes every ``base_interval`` frames (always includes 0).
        2. An extra keyframe at ``t+1`` whenever the mean flow magnitude between
           frames ``t`` and ``t+1`` exceeds ``scene_change_threshold`` (in px).

    Args:
        flow: ``(T-1, 2, H, W)`` flow tensor from ``src.flow.estimate_flow``.
        base_interval: regular keyframe period.
        scene_change_threshold: extra-keyframe trigger, in pixels.

    Returns:
        Sorted, de-duplicated list of keyframe indices into the source video.
    """
    if flow.dim() != 4 or flow.shape[1] != 2:
        raise ValueError(f"flow must be (T-1, 2, H, W); got {tuple(flow.shape)}")
    if base_interval < 1:
        raise ValueError(f"base_interval must be >= 1; got {base_interval}")

    n_pairs = flow.shape[0]
    n_frames = n_pairs + 1

    keyframes = set(range(0, n_frames, base_interval))

    magnitude = torch.sqrt(flow[:, 0] ** 2 + flow[:, 1] ** 2)  # (T-1, H, W)
    mean_magnitude = magnitude.flatten(1).mean(dim=1)          # (T-1,)
    for t in range(n_pairs):
        if float(mean_magnitude[t]) > scene_change_threshold:
            keyframes.add(t + 1)

    return sorted(keyframes)
