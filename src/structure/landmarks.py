"""MediaPipe Face Landmarker — channel 4 of S(x_t).

Owned by: Person A.
See WORKLOAD.md §3.1 step 2.

The heatmap is all-zeros for frames where no face is detected at confidence
>= ``confidence_threshold``. So the channel is well-defined on non-face videos
(a dog clip, a landscape) — it is simply zeros.

MediaPipe is imported lazily; the rasterizer is pure and runs anywhere.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from ..io_util import read_video_frames


def _rasterize_landmark_heatmap(
    points_px: list[tuple[float, float]] | None, H: int, W: int, sigma: float = 4.0
) -> torch.Tensor:
    """Rasterize landmark pixel coords as max-combined Gaussian splats.

    Returns ``(H, W)`` float32 in [0, 1]; all-zeros when ``points_px`` is empty.
    """
    heat = torch.zeros(H, W, dtype=torch.float32)
    if not points_px:
        return heat
    ys = torch.arange(H, dtype=torch.float32).view(H, 1)
    xs = torch.arange(W, dtype=torch.float32).view(1, W)
    two_sigma_sq = 2.0 * sigma * sigma
    for px, py in points_px:
        g = torch.exp(-(((xs - px) ** 2 + (ys - py) ** 2) / two_sigma_sq))
        heat = torch.maximum(heat, g)
    return heat.clamp_(0.0, 1.0)


def _load_landmarker(confidence_threshold: float, log: Callable[[str], None] | None = None):
    """Lazily build a MediaPipe FaceLandmarker."""
    if log:
        log("landmarks: importing/loading MediaPipe FaceLandmarker")
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    from ..contracts import WEIGHTS_ROOT

    model_path = WEIGHTS_ROOT / "face_landmarker_v2_with_blendshapes.task"
    if log:
        log(f"landmarks: MediaPipe model path={model_path}")
    if not model_path.exists():
        raise FileNotFoundError(
            f"MediaPipe model not found at {model_path}. Download "
            "face_landmarker_v2_with_blendshapes.task (see WORKLOAD.md §3 weights)."
        )
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        num_faces=1,
        min_face_detection_confidence=confidence_threshold,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def _detect_landmark_points(landmarker, frame_rgb_uint8, H: int, W: int):
    """Run the landmarker on one RGB uint8 frame -> list of (x_px, y_px) or None."""
    import mediapipe as mp

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb_uint8)
    result = landmarker.detect(mp_image)
    if not result.face_landmarks:
        return None
    return [(lm.x * W, lm.y * H) for lm in result.face_landmarks[0]]


def landmark_heatmap_from_frames(
    frames: torch.Tensor,
    confidence_threshold: float = 0.7,
    sigma: float = 4.0,
    device: str = "cuda",
    log: Callable[[str], None] | None = None,
) -> torch.Tensor:
    """Per-frame face-landmark heatmaps for ``(T,3,H,W)`` frames -> ``(T, H, W)``."""
    T, _, H, W = frames.shape
    if log:
        log(f"landmarks: preparing {T} frame(s) for MediaPipe")
    arr = (frames.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
    landmarker = _load_landmarker(confidence_threshold, log)
    out = torch.zeros(T, H, W, dtype=torch.float32)
    detected = 0
    for t in range(T):
        points = _detect_landmark_points(landmarker, arr[t], H, W)
        if points:
            detected += 1
        out[t] = _rasterize_landmark_heatmap(points, H, W, sigma)
        if log and (t == 0 or t == T - 1 or (t + 1) % 16 == 0):
            log(f"landmarks: processed frame {t + 1}/{T}, detected_faces_so_far={detected}")
    if log:
        log(f"landmarks: completed {T} frame(s), face detections={detected}")
    return out


def extract_face_landmark_heatmap(
    video_path: Path,
    resolution: int = 512,
    confidence_threshold: float = 0.7,
    device: str = "cuda",
) -> torch.Tensor:
    """Extract per-frame face-landmark heatmaps. Returns ``(T, H, W)`` in [0, 1]."""
    frames = read_video_frames(video_path, resolution)
    return landmark_heatmap_from_frames(frames, confidence_threshold, device=device)
