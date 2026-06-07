"""Edge map (channel 1) and low-frequency luminance (channel 3) of S(x_t).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

Each public ``extract_*`` reads the video then delegates to a pure
``*_from_frames`` core (so the core is reusable by ``build_structure_stack``,
which decodes the clip only once).

Note: WORKLOAD mentions blending Canny with HED (``controlnet_aux``), but that
package is not a project dependency, so edges are Canny-only.
"""

from __future__ import annotations

from pathlib import Path

import torch

from ..io_util import read_video_frames


def _to_uint8_rgb(frames: torch.Tensor):
    """(T, 3, H, W) float [0,1] -> (T, H, W, 3) uint8 numpy."""
    return (
        (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    )


def edges_from_frames(
    frames: torch.Tensor, canny_low: int = 100, canny_high: int = 200
) -> torch.Tensor:
    """Per-frame Canny edges. ``frames`` (T,3,H,W) -> ``(T, H, W)`` float in [0,1]."""
    import cv2

    arr = _to_uint8_rgb(frames)
    T, H, W = arr.shape[0], arr.shape[1], arr.shape[2]
    out = torch.empty(T, H, W, dtype=torch.float32)
    for t in range(T):
        gray = cv2.cvtColor(arr[t], cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, canny_low, canny_high)
        out[t] = torch.from_numpy(edges).float().div_(255.0)
    return out


def low_freq_from_frames(frames: torch.Tensor, blur_sigma: float = 16.0) -> torch.Tensor:
    """Per-frame Gaussian-blurred grayscale. ``(T,3,H,W)`` -> ``(T, H, W)`` in [0,1]."""
    import cv2

    arr = _to_uint8_rgb(frames)
    T, H, W = arr.shape[0], arr.shape[1], arr.shape[2]
    ksize = int(2 * round(3 * blur_sigma) + 1)  # ~6 sigma, forced odd
    out = torch.empty(T, H, W, dtype=torch.float32)
    for t in range(T):
        gray = cv2.cvtColor(arr[t], cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (ksize, ksize), blur_sigma)
        out[t] = torch.from_numpy(blurred).float().div_(255.0)
    return out


def extract_edges(
    video_path: Path, resolution: int = 512, canny_low: int = 100, canny_high: int = 200
) -> torch.Tensor:
    """Combined edges per frame. Returns ``(T, H, W)`` float32 in [0, 1]."""
    return edges_from_frames(read_video_frames(video_path, resolution), canny_low, canny_high)


def extract_low_freq_luminance(
    video_path: Path, resolution: int = 512, blur_sigma: float = 16.0
) -> torch.Tensor:
    """Gaussian-blurred grayscale, the channel that drives the squint-test reveal.

    Returns ``(T, H, W)`` float32 in [0, 1].
    """
    return low_freq_from_frames(read_video_frames(video_path, resolution), blur_sigma)
