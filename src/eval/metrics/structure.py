"""Structure-fidelity metrics.

Owned by: Person C.
See WORKLOAD.md section 3.3 step 1.

Returns dataclass MetricResult(value: float, per_frame: list[float], sub_metric: str)
so the caller knows which fallback fired (pose_mse).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class MetricResult:
    value: float                                  # per-clip aggregate
    per_frame: list[float] = field(default_factory=list)
    sub_metric: str = ""                          # which fallback fired
    notes: str = ""


def pose_mse(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """Whole-body pose MSE with fallbacks.

    Tier 1: whole-body pose, when a person is detected in both videos.
    Tier 2: MediaPipe face landmarks, when only a face is detected.
    Tier 3: silhouette centroid distance, otherwise (e.g., dog clips).
    """
    _ = reference_image
    paired_frames = _paired_rgb_frames(output_video, source_video)

    pose_notes: list[str] = []
    pose_scores = _try_mediapipe_pose_mse(paired_frames, pose_notes)
    if pose_scores:
        return MetricResult(
            value=_mean(pose_scores),
            per_frame=pose_scores,
            sub_metric="pose_mse",
            notes=(
                "backend=mediapipe_pose; RTMPose/MMPose is not a project dependency, "
                "so MediaPipe Pose provides the whole-body tier; "
                f"valid_frames={len(pose_scores)}/{len(paired_frames)}; "
                f"{'; '.join(pose_notes)}"
            ).strip("; "),
        )

    face_notes: list[str] = []
    face_scores = _try_mediapipe_face_mse(paired_frames, face_notes)
    if face_scores:
        return MetricResult(
            value=_mean(face_scores),
            per_frame=face_scores,
            sub_metric="landmark_mse",
            notes=(
                "backend=mediapipe_face_mesh; "
                f"valid_frames={len(face_scores)}/{len(paired_frames)}; "
                f"{'; '.join(face_notes)}"
            ).strip("; "),
        )

    centroid_scores = _silhouette_centroid_mse(paired_frames)
    return MetricResult(
        value=_mean(centroid_scores),
        per_frame=centroid_scores,
        sub_metric="silhouette_centroid_mse",
        notes=(
            "backend=opencv_saliency_mask; pose and face detections were unavailable "
            f"or absent; n_frames={len(centroid_scores)}"
        ),
    )


def silhouette_iou(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """Mask IoU on output vs source, mean over frames.

    Content-agnostic. The primary structure metric for non-face clips.
    """
    _ = reference_image
    paired_frames = _paired_rgb_frames(output_video, source_video)
    scores = [_mask_iou(_foreground_mask(out), _foreground_mask(src)) for out, src in paired_frames]
    return MetricResult(
        value=_mean(scores),
        per_frame=scores,
        sub_metric="silhouette_iou",
        notes=(
            "backend=opencv_saliency_mask; SAM2 is not a project dependency in "
            f"pyproject.toml; n_frames={len(scores)}"
        ),
    )


def edge_ssim(
    output_video: Path,
    source_video: Path,
    reference_image: Path | None = None,
) -> MetricResult:
    """SSIM between binarized Canny edge maps. Content-agnostic."""
    _ = reference_image
    paired_frames = _paired_rgb_frames(output_video, source_video)
    scores = [_edge_similarity(_canny_edges(out), _canny_edges(src)) for out, src in paired_frames]
    return MetricResult(
        value=_mean(scores),
        per_frame=scores,
        sub_metric="edge_ssim",
        notes=f"backend=opencv_canny+skimage_ssim; n_frames={len(scores)}",
    )


def _mean(values: list[float]) -> float:
    if not values:
        raise ValueError("Cannot aggregate an empty metric sequence.")
    return float(sum(values) / len(values))


def _paired_rgb_frames(output_video: Path, source_video: Path) -> list[tuple[Any, Any]]:
    output_frames = list(_iter_rgb_frames(output_video))
    source_frames = list(_iter_rgb_frames(source_video))
    n_frames = min(len(output_frames), len(source_frames))
    if n_frames == 0:
        raise ValueError(
            f"No overlapping decodable frames: output={output_video}, source={source_video}"
        )

    target_h, target_w = source_frames[0].shape[:2]
    paired = []
    for out_frame, src_frame in zip(output_frames[:n_frames], source_frames[:n_frames], strict=False):
        if out_frame.shape[:2] != (target_h, target_w):
            out_frame = _resize_rgb(out_frame, width=target_w, height=target_h)
        if src_frame.shape[:2] != (target_h, target_w):
            src_frame = _resize_rgb(src_frame, width=target_w, height=target_h)
        paired.append((out_frame, src_frame))
    return paired


def _iter_rgb_frames(video_path: Path):
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    try:
        import imageio.v2 as imageio
    except ImportError as exc:  # pragma: no cover - depends on local env setup
        raise ImportError("Evaluation metrics require imageio[ffmpeg]. Run `uv sync`.") from exc

    reader = imageio.get_reader(str(video_path))
    try:
        for frame in reader:
            yield _as_rgb_uint8(frame)
    finally:
        reader.close()


def _as_rgb_uint8(frame):
    import numpy as np

    frame = np.asarray(frame)
    if frame.ndim == 2:
        frame = np.repeat(frame[:, :, None], 3, axis=2)
    if frame.ndim != 3 or frame.shape[2] not in (3, 4):
        raise ValueError(f"Expected RGB/RGBA frame, got shape {frame.shape}")
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype("uint8")
    return frame


def _resize_rgb(frame, width: int, height: int):
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - project dependency
        raise ImportError("Evaluation metrics require opencv-python. Run `uv sync`.") from exc

    return cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)


def _try_mediapipe_pose_mse(
    paired_frames: list[tuple[Any, Any]],
    notes: list[str],
) -> list[float]:
    try:
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover - project dependency
        notes.append(f"mediapipe import failed: {exc}")
        return []
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "pose"):
        notes.append("mediapipe solutions.pose unavailable")
        return []

    scores: list[float] = []
    with mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as output_pose:
        with mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as source_pose:
            for out_frame, src_frame in paired_frames:
                out_result = output_pose.process(out_frame)
                src_result = source_pose.process(src_frame)
                if out_result.pose_landmarks is None or src_result.pose_landmarks is None:
                    continue
                score = _landmark_mse(
                    out_result.pose_landmarks.landmark,
                    src_result.pose_landmarks.landmark,
                    require_visibility=True,
                )
                if score is not None:
                    scores.append(score)
    return scores


def _try_mediapipe_face_mse(
    paired_frames: list[tuple[Any, Any]],
    notes: list[str],
) -> list[float]:
    try:
        import mediapipe as mp
    except ImportError as exc:  # pragma: no cover - project dependency
        notes.append(f"mediapipe import failed: {exc}")
        return []
    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
        notes.append("mediapipe solutions.face_mesh unavailable")
        return []

    scores: list[float] = []
    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as output_face:
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as source_face:
            for out_frame, src_frame in paired_frames:
                out_result = output_face.process(out_frame)
                src_result = source_face.process(src_frame)
                out_landmarks = _first_face_landmarks(out_result)
                src_landmarks = _first_face_landmarks(src_result)
                if out_landmarks is None or src_landmarks is None:
                    continue
                score = _landmark_mse(out_landmarks, src_landmarks, require_visibility=False)
                if score is not None:
                    scores.append(score)
    return scores


def _first_face_landmarks(result):
    if not getattr(result, "multi_face_landmarks", None):
        return None
    return result.multi_face_landmarks[0].landmark


def _landmark_mse(
    output_landmarks,
    source_landmarks,
    require_visibility: bool,
) -> float | None:
    import numpy as np

    output_points = []
    source_points = []
    for out_lm, src_lm in zip(output_landmarks, source_landmarks, strict=False):
        if require_visibility:
            out_vis = getattr(out_lm, "visibility", 1.0)
            src_vis = getattr(src_lm, "visibility", 1.0)
            if out_vis < 0.5 or src_vis < 0.5:
                continue
        output_points.append((float(out_lm.x), float(out_lm.y)))
        source_points.append((float(src_lm.x), float(src_lm.y)))

    if not output_points:
        return None
    out_arr = np.asarray(output_points, dtype="float32")
    src_arr = np.asarray(source_points, dtype="float32")
    return float(np.mean((out_arr - src_arr) ** 2))


def _silhouette_centroid_mse(paired_frames: list[tuple[Any, Any]]) -> list[float]:
    scores: list[float] = []
    for out_frame, src_frame in paired_frames:
        out_mask = _foreground_mask(out_frame)
        src_mask = _foreground_mask(src_frame)
        scores.append(_centroid_mse(out_mask, src_mask))
    return scores


def _foreground_mask(frame):
    import numpy as np

    try:
        import cv2
    except ImportError:  # pragma: no cover - project dependency
        gray = frame.astype("float32").mean(axis=2)
        threshold = float(gray.mean())
        return gray > threshold

    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    candidates = [
        otsu > 0,
        otsu == 0,
    ]
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1]
    if int(saturation.max()) > 0:
        sat_threshold = max(32, int(np.percentile(saturation, 70)))
        candidates.append(saturation >= sat_threshold)

    cleaned = [_clean_mask(candidate) for candidate in candidates]
    return min(cleaned, key=_mask_selection_cost)


def _clean_mask(mask):
    import numpy as np

    try:
        import cv2
    except ImportError:  # pragma: no cover - project dependency
        return mask.astype(bool)

    mask_u8 = mask.astype("uint8")
    kernel = np.ones((5, 5), np.uint8)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=2)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if n_labels <= 1:
        return mask_u8.astype(bool)

    areas = stats[1:, cv2.CC_STAT_AREA]
    total = mask_u8.shape[0] * mask_u8.shape[1]
    max_area = int(areas.max()) if len(areas) else 0
    min_area = max(int(total * 0.0025), int(max_area * 0.10), 16)
    keep = np.zeros_like(mask_u8, dtype=bool)
    for label, area in enumerate(areas, start=1):
        if area >= min_area:
            keep |= labels == label
    return keep


def _mask_selection_cost(mask) -> float:
    import numpy as np

    area = float(mask.mean())
    if area <= 0.0:
        return 10.0
    coords = np.argwhere(mask)
    centroid_yx = coords.mean(axis=0)
    h, w = mask.shape
    center_yx = np.asarray([h / 2.0, w / 2.0], dtype="float32")
    center_dist = float(np.linalg.norm(centroid_yx - center_yx) / max((h * h + w * w) ** 0.5, 1.0))
    return abs(area - 0.35) + 0.25 * center_dist


def _mask_iou(mask_a, mask_b) -> float:
    import numpy as np

    mask_a = np.asarray(mask_a, dtype=bool)
    mask_b = np.asarray(mask_b, dtype=bool)
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 1.0
    intersection = np.logical_and(mask_a, mask_b).sum()
    return float(intersection / union)


def _centroid_mse(mask_a, mask_b) -> float:
    import numpy as np

    coords_a = np.argwhere(mask_a)
    coords_b = np.argwhere(mask_b)
    if len(coords_a) == 0 and len(coords_b) == 0:
        return 0.0
    if len(coords_a) == 0 or len(coords_b) == 0:
        return 1.0
    centroid_a = coords_a.mean(axis=0)
    centroid_b = coords_b.mean(axis=0)
    h, w = mask_a.shape
    diagonal_sq = float(h * h + w * w) or 1.0
    return float(np.sum((centroid_a - centroid_b) ** 2) / diagonal_sq)


def _canny_edges(frame):
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - project dependency
        raise ImportError("edge_ssim requires opencv-python. Run `uv sync`.") from exc

    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    return (cv2.Canny(gray, 100, 200) > 0).astype("float32")


def _edge_similarity(edges_a, edges_b) -> float:
    try:
        from skimage.metrics import structural_similarity

        min_dim = min(edges_a.shape[:2])
        if min_dim < 7:
            import numpy as np

            return float(1.0 - np.mean(np.abs(edges_a - edges_b)))

        return float(structural_similarity(edges_a, edges_b, data_range=1.0))
    except ImportError:  # pragma: no cover - project dependency
        import numpy as np

        return float(1.0 - np.mean(np.abs(edges_a - edges_b)))
