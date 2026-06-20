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
    sigma: float = 5.0  # Gaussian low-pass width (px); set by temperature
    amplitude: float = 105.0  # peak deviation from mid-gray (0..127); controls imprint contrast
    value_strength: float = 0.9  # 0 = soft bright blob; 1 = carry source luminance structure
    feather: float = 4.0  # mask-edge feather sigma (px); soft alpha, not a hard outline
    global_strength: float = 0.0  # >0: ALSO imprint the whole-frame source luminance OUTSIDE the
    # subject (the surround), so the WHOLE frame collaborates on the from-afar percept (the user's
    # holistic requirement). 0 = legacy subject-only field. ~0.4-0.6 makes the background carry the
    # source's coarse dark/light without overpowering the prompt's scene.
    global_gamma: float = 1.0  # contrast shaping of the global term (>1 softens mid-tones)
    temporal_smooth: float = 0.0  # >0: Gaussian smooth the control field ACROSS TIME (sigma in
    # frames). The subject must trace the source's pose to form the illusion, but at full strength
    # it snaps mechanically to every source pose (e.g. a dog rigidly copying a dance). Smoothing the
    # control over time lets the subject FLOW through the coarse motion instead of mechanically
    # matching each frame — more natural, at a small cost to per-frame illusion sharpness. ~1-2.
    seed_point: tuple[int, int] | None = None  # (x, y) positive click on frame 0
    box_frac: tuple[float, float, float, float] = field(
        default_factory=lambda: (0.2, 0.05, 0.8, 0.98)
    )  # central seed box (x0,y0,x1,y1) as fractions of frame, used when no point given


# QR-Monster reads mid-gray (128) as "unconstrained" and pulls toward dark/light by a pixel's
# distance from gray. A hard white-on-black fill is therefore maximal constraint everywhere and
# stamps the source pose rigidly. We instead build a *soft, gray-based, low-frequency value field*:
# a feathered alpha selects the subject, inside which we lerp between a gentle bright blob and the
# source's contrast-stretched luminance (the Dalmatian "black/white-outfit" effect). The hidden
# subject becomes a transparent ghost biasing coarse structure, not a stencil dictating shape.
BASE_GRAY = 128.0


def _seed_box(w: int, h: int, frac: tuple[float, float, float, float]) -> np.ndarray:
    x0, y0, x1, y1 = frac
    return np.array([x0 * w, y0 * h, x1 * w, y1 * h], dtype=np.float32)


def _signed_luminance(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Source luminance inside the mask, *median-centered* and contrast-scaled to ~[-1, 1].

    Centering on the subject median makes the field average to gray (zero DC), so it imprints
    relative dark/light *structure* (dark outfit -> dark, highlights -> light) rather than a net
    bright blob that QR-Monster would render as a glowing object. This is the hybrid-image
    principle: the far percept reads relative coarse contrast, not absolute brightness.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    vals = gray[mask]
    if vals.size == 0:
        return np.zeros_like(gray)
    med = np.median(vals)
    half_spread = max((np.percentile(vals, 98) - np.percentile(vals, 2)) / 2.0, 1e-3)
    return np.clip((gray - med) / half_spread, -1.0, 1.0)


def _signed_luminance_global(frame: np.ndarray) -> np.ndarray:
    """Whole-frame median-centered, contrast-scaled luminance in ~[-1,1].

    Same zero-DC structure idea as :func:`_signed_luminance` but over the ENTIRE source frame,
    so the generated surround (sky/ground/objects) is nudged dark where the source is dark and
    light where it is light — i.e. the background *collaborates* on the from-afar illusion
    rather than fighting it (the holistic requirement; UNIFIED failed exactly here)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY).astype(np.float32)
    med = float(np.median(gray))
    half_spread = max((np.percentile(gray, 98) - np.percentile(gray, 2)) / 2.0, 1e-3)
    return np.clip((gray - med) / half_spread, -1.0, 1.0)


def _render_control(
    frame: np.ndarray, mask: np.ndarray, params: SilhouetteParams
) -> np.ndarray:
    """Soft gray-based value field: 128 + amplitude * alpha * v, then low-passed.

    alpha = feathered mask in [0,1]; v in [-1,1] lerps a bright blob (+1) with the source's
    signed luminance by ``value_strength``. Output stays a band-limited deviation from mid-gray.
    """
    h, w = mask.shape
    alpha = mask.astype(np.float32)
    if params.feather > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigmaX=params.feather, sigmaY=params.feather)
    alpha = np.clip(alpha, 0.0, 1.0)

    blob = np.ones((h, w), dtype=np.float32)  # +1: a gentle bright coarse mass
    lum = _signed_luminance(frame, mask)
    v = (1.0 - params.value_strength) * blob + params.value_strength * lum

    # Subject region carries the strong Dalmatian structure; with global_strength>0 the SURROUND
    # (1-alpha) carries the gentler whole-frame source luminance so the whole frame collaborates.
    field = alpha * v
    if params.global_strength > 0:
        g = _signed_luminance_global(frame)
        if params.global_gamma != 1.0:
            g = np.sign(g) * np.abs(g) ** params.global_gamma
        field = field + (1.0 - alpha) * params.global_strength * g

    canvas = BASE_GRAY + params.amplitude * field
    if params.sigma > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sigmaX=params.sigma, sigmaY=params.sigma)
    rgb = np.repeat(canvas[..., None], 3, axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)


@torch.inference_mode()
def propagate_masks(
    frames: list[np.ndarray],
    params: SilhouetteParams,
    device: str = "cuda",
) -> list[np.ndarray]:
    """SAM 2 video propagation → one boolean subject mask per frame.

    Exposed separately so evaluation can recover the source subject region (the hidden
    figure) without re-implementing the seed/propagate logic.
    """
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

            raw: dict[int, np.ndarray] = {}
            for frame_idx, _obj_ids, mask_logits in predictor.propagate_in_video(state):
                raw[frame_idx] = (mask_logits[0, 0] > 0).cpu().numpy()

    # Carry forward the last non-empty mask to avoid blank frames.
    out: list[np.ndarray] = []
    last_mask = np.zeros((h, w), dtype=bool)
    for i in range(len(frames)):
        m = raw.get(i, last_mask)
        if m.any():
            last_mask = m
        else:
            m = last_mask
        out.append(m)
    return out


def geometry_hint(masks: list[np.ndarray]) -> str:
    """A reliable, measured description of the SOURCE subject's geometry for the VLM reinforcer.

    The VLM watches only a few keyframes and tends to mis-read the subject's aspect and motion
    direction (e.g. calling a tall, vertically-leaping figure "wide / horizontal"). Since the
    QR-Monster control forces the generated subject into the source's actual silhouette, a prompt
    whose pose/aspect disagrees with that silhouette renders as a blob. This function measures the
    aspect ratio and dominant motion axis straight from the SAM 2 masks and returns one factual
    sentence to hand the VLM (which we instruct to trust over its own visual guess). Subject- and
    domain-agnostic: it only reports geometry, never a species or scene.
    """
    aspects, cxs, cys = [], [], []
    for m in masks:
        ys, xs = np.where(m)
        if xs.size < 8:
            continue
        aspects.append((ys.max() - ys.min() + 1) / max(xs.max() - xs.min() + 1, 1))
        cxs.append(float(xs.mean()))
        cys.append(float(ys.mean()))
    if not aspects:
        return "the source subject geometry is indeterminate; assume a dynamic full-body pose"
    aspect = float(np.median(aspects))
    sx = float(np.std(cxs)) if len(cxs) > 1 else 0.0
    sy = float(np.std(cys)) if len(cys) > 1 else 0.0
    if aspect > 1.15:
        shape, pose = "TALL and UPRIGHT", "a tall, upright full-body action"
    elif aspect < 0.85:
        shape, pose = "WIDE and LOW", "a low, elongated full-body action"
    else:
        shape, pose = "roughly SQUARE in proportion", "a balanced full-body action"
    if (sx + sy) > 6.0:
        axis = "VERTICAL (up and down)" if sy >= sx else "HORIZONTAL (side to side)"
        motion = f"moves DYNAMICALLY with the dominant motion axis {axis}"
    else:
        motion = "is fairly STATIC"
    return (f"the source subject is {shape} (height/width aspect ~{aspect:.2f}) and {motion}; "
            f"pick a subject variety and a natural full-body action consistent with {pose} — "
            f"do not force an extreme or contorted pose")


def render_control(frame: np.ndarray, mask: np.ndarray, params: SilhouetteParams) -> np.ndarray:
    """Public: render the soft gray-based value-field control image for one frame."""
    return _render_control(frame, mask, params)


def temporal_smooth_control(control: list[np.ndarray], sigma: float) -> list[np.ndarray]:
    """Gaussian-smooth a stack of control frames ALONG TIME (``sigma`` in frames, edge-padded).

    Softens how fast the imposed value field changes frame-to-frame, so the generated subject
    flows through the source's coarse motion rather than mechanically snapping to each source pose.
    ``sigma <= 0`` (or fewer than 3 frames) returns the input unchanged.
    """
    if sigma <= 0 or len(control) < 3:
        return control
    stack = np.stack(control).astype(np.float32)  # (T, H, W, C)
    t = stack.shape[0]
    radius = max(1, round(3 * sigma))
    xs = np.arange(-radius, radius + 1)
    kernel = np.exp(-(xs ** 2) / (2 * sigma * sigma))
    kernel /= kernel.sum()
    padded = np.pad(stack, ((radius, radius), (0, 0), (0, 0), (0, 0)), mode="edge")
    out = np.zeros_like(stack)
    for k, w in enumerate(kernel):
        out += w * padded[k:k + t]
    return [np.clip(out[i], 0, 255).astype(np.uint8) for i in range(t)]


def extract_silhouettes(
    frames: list[np.ndarray],
    params: SilhouetteParams,
    device: str = "cuda",
) -> list[np.ndarray]:
    """Return one soft gray-based value-field control frame (RGB uint8) per input frame."""
    masks = propagate_masks(frames, params, device=device)
    return [_render_control(frames[i], masks[i], params) for i in range(len(frames))]
