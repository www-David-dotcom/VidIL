"""Temporal-coherence metric.

Owned by: Person C.
See WORKLOAD.md section 3.3 step 1.
"""

from __future__ import annotations

from itertools import pairwise
from pathlib import Path

from .structure import MetricResult


def warp_error(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """Mean ||y_{t+1} - W(y_t, F_{t->t+1})||_1 over t.

    The intended production backend is RAFT. In this repo snapshot the shared
    src.flow RAFT wrapper is still owned by Person A, so the eval metric uses a
    deterministic OpenCV dense-flow fallback that keeps the metric runnable.
    """
    _ = source_video, reference_image
    frames = list(_iter_float_frames(output_video))
    if not frames:
        raise ValueError(f"No decodable frames found in output video: {output_video}")
    if len(frames) == 1:
        return MetricResult(
            value=0.0,
            per_frame=[],
            sub_metric="warp_error",
            notes="backend=none; single-frame video has no temporal transitions",
        )

    scores = _opencv_farneback_warp_errors(frames)
    return MetricResult(
        value=float(sum(scores) / len(scores)),
        per_frame=scores,
        sub_metric="warp_error",
        notes=f"backend=opencv_farneback_backward_remap; n_transitions={len(scores)}",
    )


def _iter_float_frames(video_path: Path):
    if not video_path.exists():
        raise FileNotFoundError(f"Output video not found: {video_path}")
    try:
        import imageio.v2 as imageio
    except ImportError as exc:  # pragma: no cover - depends on local env setup
        raise ImportError("warp_error requires imageio[ffmpeg]. Run `uv sync`.") from exc

    reader = imageio.get_reader(str(video_path))
    try:
        for frame in reader:
            yield _as_rgb_float(frame)
    finally:
        reader.close()


def _as_rgb_float(frame):
    import numpy as np

    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA video frame, got shape {arr.shape}")
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.float32:
        arr = arr.astype("float32")
    if arr.max(initial=0.0) > 1.0:
        arr = arr / 255.0
    return arr


def _opencv_farneback_warp_errors(frames) -> list[float]:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - project dependency
        raise ImportError("warp_error requires opencv-python. Run `uv sync`.") from exc

    scores: list[float] = []
    for prev_frame, next_frame in pairwise(frames):
        prev_gray = _to_gray_uint8(prev_frame, cv2)
        next_gray = _to_gray_uint8(next_frame, cv2)
        backward_flow = cv2.calcOpticalFlowFarneback(
            next_gray,
            prev_gray,
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )
        warped_prev, valid = _backward_remap(prev_frame, backward_flow, cv2)
        scores.append(_masked_l1(next_frame, warped_prev, valid))
    return scores


def _to_gray_uint8(frame, cv2):
    import numpy as np

    rgb_u8 = np.clip(frame * 255.0, 0, 255).astype("uint8")
    return cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)


def _backward_remap(prev_frame, backward_flow, cv2):
    import numpy as np

    h, w = prev_frame.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w, dtype="float32"), np.arange(h, dtype="float32"))
    map_x = grid_x + backward_flow[:, :, 0].astype("float32")
    map_y = grid_y + backward_flow[:, :, 1].astype("float32")
    valid = (map_x >= 0.0) & (map_x <= w - 1) & (map_y >= 0.0) & (map_y <= h - 1)
    warped = cv2.remap(
        prev_frame,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped, valid


def _masked_l1(frame_a, frame_b, valid_mask) -> float:
    import numpy as np

    if not bool(valid_mask.any()):
        return float(np.mean(np.abs(frame_a - frame_b)))
    return float(np.mean(np.abs(frame_a[valid_mask] - frame_b[valid_mask])))
