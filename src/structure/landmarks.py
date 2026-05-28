"""MediaPipe Face Landmarker — channel 4 of S(x_t).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

Returns zeros for frames where no face is detected at confidence >= 0.7.
This means the channel is well-defined on non-face videos (a dog clip,
a landscape) — it is simply all-zeros.
"""

from __future__ import annotations

from pathlib import Path

import torch


def extract_face_landmark_heatmap(
    video_path: Path,
    resolution: int = 512,
    confidence_threshold: float = 0.7,
    device: str = "cuda",
) -> torch.Tensor:
    """Extract per-frame face-landmark heatmaps.

    Args:
        video_path: source video.
        resolution: output H = W.
        confidence_threshold: below this, the frame's heatmap is zeros.

    Returns:
        Tensor of shape (T, H, W), float32 in [0, 1].
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 2. "
        "Use MediaPipe Face Landmarker (face_landmarker_v2_with_blendshapes.task). "
        "Rasterize the 478 landmarks as Gaussian splats."
    )
