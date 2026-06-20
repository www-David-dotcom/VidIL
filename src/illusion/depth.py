"""Second control signal: blurred subject depth.

QR-Monster imprints *luminance* (the source subject's light/dark), but on its own it does
not reliably make the generated subject take the source's *pose*. A depth ControlNet driven
by the source subject's depth map (masked to the subject, background pushed far/black, then
low-passed) imposes the source's coarse 3-D shape — so the generated subject's silhouette
matches the hidden figure — while staying low-frequency enough not to carve a hard outline
into the up-close percept.

Runs as the *input* to a second ControlNet inside the same single sampling pass; it does
not stack a model on another model's output.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

DPT = "weights/dpt-midas"


@torch.inference_mode()
def extract_depth_control(
    frames: list[np.ndarray],
    masks: list[np.ndarray],
    sigma: float,
    device: str = "cuda",
    batch: int = 8,
) -> list[np.ndarray]:
    """Per-frame blurred subject-depth control image (RGB uint8, near=light)."""
    from transformers import DPTForDepthEstimation, DPTImageProcessor

    proc = DPTImageProcessor.from_pretrained(DPT)
    model = DPTForDepthEstimation.from_pretrained(DPT).to(device).eval()

    out: list[np.ndarray] = []
    for s in range(0, len(frames), batch):
        chunk = frames[s:s + batch]
        inp = proc(images=[f for f in chunk], return_tensors="pt").to(device)
        pred = model(**inp).predicted_depth  # [B, h, w], higher = nearer
        for j, f in enumerate(chunk):
            h, w = f.shape[:2]
            d = pred[j].float().cpu().numpy()
            d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
            m = masks[s + j]
            vals = d[m] if m.any() else d
            lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
            d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
            d = d * m.astype(np.float32)          # background -> 0 (far/black) = unconstrained shape
            d = (d * 255.0).astype(np.float32)
            if sigma > 0:
                d = cv2.GaussianBlur(d, (0, 0), sigmaX=sigma, sigmaY=sigma)
            out.append(np.repeat(np.clip(d, 0, 255).astype(np.uint8)[..., None], 3, axis=2))
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return out
