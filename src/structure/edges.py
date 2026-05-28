"""Edge maps — channel 1 of S(x_t). Also produces the low-frequency luminance
channel (channel 3).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.
"""

from __future__ import annotations

from pathlib import Path

import torch


def extract_edges(
    video_path: Path,
    resolution: int = 512,
    canny_low: int = 100,
    canny_high: int = 200,
) -> torch.Tensor:
    """Combined Canny + HED edges per frame.

    Returns:
        Tensor of shape (T, H, W), float32 in [0, 1].
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 2. "
        "Combine OpenCV Canny with HED (controlnet_aux.HEDdetector) for "
        "best structure preservation."
    )


def extract_low_freq_luminance(
    video_path: Path,
    resolution: int = 512,
    blur_sigma: float = 16.0,
) -> torch.Tensor:
    """Gaussian-blurred grayscale, the channel that drives the squint-test reveal.

    Returns:
        Tensor of shape (T, H, W), float32 in [0, 1].
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 2. "
        "Convert each frame to grayscale, then Gaussian-blur with sigma=16 "
        "(at 512 px this leaves ~32-px-scale structure visible)."
    )
