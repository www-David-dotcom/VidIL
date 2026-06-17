"""S: key-silhouette extraction.

SAM 2 promptable *video* segmentation propagates a single seed on frame 0 to a
temporally-coherent mask on every frame (memory bank -> no per-frame flicker).
Each mask is rendered as a light subject on a dark field and Gaussian low-passed,
yielding the from-afar control band the illusion needs.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2_video_predictor

SAM2_CONFIG = "configs/sam2/sam2_hiera_b+.yaml"
SAM2_CKPT = "weights/sam2/sam2_hiera_base_plus.pt"


@dataclass
class SilhouetteParams:
    sigma: float = 9.0  # Gaussian low-pass width (px); set by temperature
    keep_luminance: bool = False  # keep source luminance inside the mask
    seed_point: tuple[int, int] | None = None  # (x, y) positive click on frame 0
    box_frac: tuple[float, float, float, float] = field(
        default_factory=lambda: (0.2, 0.05, 0.8, 0.98)
    )  # central seed box (x0,y0,x1,y1) as fractions of frame, used when no point given


def _seed_box(w: int, h: int, frac: tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, x1, y1 = frac
    return np.array([x0 * w, y0 * h, x1 * w, y1 * h], dtype=np.float32)


def _render_control(
    frame: np.ndarray, mask: np.ndarray, sigma: float, keep_luminance: bool
) -> np.ndarray:
    """White subject on black field, optionally textured by source luminance, then low-passed."""
    h, w = mask.shape
    canvas = np.zeros((h, w), dtype=np.float32)
    if keep_luminance:
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
        canvas[mask] = np.clip(gray[mask] * 0.5 + 128.0, 0, 255)
    else:
        canvas[mask] = 255.0
    if sigma > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=sigma, sigmaY=sigma)
    rgb = np.repeat(canvas[..., None], 3, axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)


@torch.inference_mode()
def extract_silhouettes(
    frames: list[np.ndarray],
    params: SilhouetteParams,
    device: str = "cuda",
) -> list[np.ndarray]:
    """Return one blurred-silhouette control frame (RGB uint8) per input frame."""
    h, w = frames[0].shape[:2]
    predictor = build_sam2_video_predictor(SAM2_CONFIG, SAM2_CKPT, device=device)

    with tempfile.TemporaryDirectory() as tmp:
        for i, f in enumerate(frames):
            Image.fromarray(f).save(os.path.join(tmp, f"{i:05d}.jpg"), quality=95)

        autocast = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.startswith("cuda")
            else torch.autocast("cpu", enabled=False)
        )
        with autocast:
            state = predictor.init_state(video_path=tmp)
            if params.seed_point is not None:
                pts = np.array([params.seed_point], dtype=np.float32)
                labels = np.array([1], dtype=np.int32)
                predictor.add_new_points_or_box(
                    state, frame_idx=0, obj_id=1, points=pts, labels=labels
                )
            else:
                predictor.add_new_points_or_box(
                    state, frame_idx=0, obj_id=1, box=_seed_box(w, h, params.box_frac)
                )

            masks: dict[int, np.ndarray] = {}
            for frame_idx, _obj_ids, mask_logits in predictor.propagate_in_video(state):
                m = (mask_logits[0, 0] > 0).cpu().numpy()
                masks[frame_idx] = m

    # Render in order, carrying forward the last non-empty mask to avoid blank frames.
    control: list[np.ndarray] = []
    last_mask = np.zeros((h, w), dtype=bool)
    for i in range(len(frames)):
        m = masks.get(i, last_mask)
        if m.any():
            last_mask = m
        else:
            m = last_mask
        control.append(_render_control(frames[i], m, params.sigma, params.keep_luminance))
    return control
