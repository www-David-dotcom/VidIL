"""Prompt preprocessing — align the user's text with the illusion objective.

A bare prompt like "a dog playing" under-specifies what the illusion needs. For the
hidden figure to read from afar while the near percept stays natural, the prompt should
ask for: a **full-body, centered subject**, **motion that matches the source** (so the
dog's natural pose fills the source figure's pose), a **rich, coherent natural background**
(detailed and atmospheric, NOT "simple/empty/static" — "no drift" means no cuts/flips, not a
frozen scene), and **photoreal, high-quality** rendering (so it doesn't drift "crayon"). We
also derive a matched negative prompt that forbids cuts/flips but not background richness.

This is a deterministic, dependency-free rewrite (no LLM call): it parses the raw prompt,
keeps the user's subject, and adds only the missing pieces, so it never fights an explicit
choice the user already made. ``motion_hint`` (optionally derived from the source subject's
silhouette via :func:`motion_from_masks`) tunes the motion verbs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

QUALITY = "highly detailed, sharp focus, high quality, 8k"
PHOTOREAL = "photorealistic, natural lighting, realistic"
FULLBODY = "full body, entire body visible, centered composition"
# A RICH, coherent natural environment — NOT a "simple/empty/static" backdrop. "No drift"
# means no cuts/identity-flips, not a frozen scene; a detailed background helps the whole
# frame collaborate on the from-afar illusion (user feedback 2026-06-19).
DEFAULT_BACKGROUND = "in a richly detailed natural environment with depth and atmosphere, consistent coherent scene"
DEFAULT_MOTION = "in dynamic full-body motion, mid-action"

# Words that indicate the user already specified a background / scene.
_BG_HINTS = ("background", "scene", "park", "field", "lawn", "forest", "street", "room",
             "indoor", "outdoor", "sky", "beach", "mountain", "city", "studio", "stage",
             "garden", "snow", "desert", "water", "floor", "wall", "pavilion", "pavillion")
_MOTION_HINTS = ("jump", "leap", "run", "walk", "play", "danc", "motion", "action",
                 "mid-air", "flying", "moving", "spin", "pose")

# Anti-DRIFT (cuts/identity-flips/flicker), NOT anti-richness — a detailed moving scene is fine.
NEGATIVE = (
    "low quality, worst quality, blurry, deformed, distorted, disfigured, mutated, "
    "extra limbs, bad anatomy, watermark, text, signature, crayon drawing, sketch, "
    "cartoon, painting, flickering, jitter, morphing, identity change, scene cut, "
    "montage, collage, multiple scenes, teleporting, cropped, out of frame, duplicate"
)


@dataclass
class EnhanceConfig:
    quality: str = QUALITY
    photoreal: str = PHOTOREAL
    fullbody: str = FULLBODY
    default_background: str = DEFAULT_BACKGROUND
    default_motion: str = DEFAULT_MOTION
    negative: str = NEGATIVE
    extra_terms: list[str] = field(default_factory=list)


def _has(text: str, hints) -> bool:
    t = text.lower()
    return any(h in t for h in hints)


def motion_from_masks(masks: list[np.ndarray]) -> str:
    """Derive a motion phrase from the source subject silhouette.

    Uses the subject bounding-box aspect ratio (tall vs wide) and how much its centroid
    travels to pick verbs, so the generated subject's natural pose aligns with the source.
    """
    aspects, cxs, cys = [], [], []
    for m in masks:
        ys, xs = np.where(m)
        if xs.size < 8:
            continue
        h = ys.max() - ys.min() + 1
        w = xs.max() - xs.min() + 1
        aspects.append(h / max(w, 1))
        cxs.append(xs.mean())
        cys.append(ys.mean())
    if not aspects:
        return DEFAULT_MOTION
    aspect = float(np.median(aspects))
    travel = (np.std(cxs) + np.std(cys)) if len(cxs) > 1 else 0.0
    upright = aspect > 1.15
    dynamic = travel > 6.0
    if upright and dynamic:
        return "leaping and jumping in mid-air, standing on hind legs, full body, dynamic motion"
    if upright:
        return "standing tall and alert, rearing up on hind legs, full body"
    if dynamic:
        return "running and bounding energetically, full body, dynamic motion"
    return "in a natural full-body pose, mid-action"


def enhance_prompt(raw: str, motion_hint: str | None = None,
                   cfg: EnhanceConfig | None = None) -> tuple[str, str]:
    """Return (enhanced_positive_prompt, negative_prompt)."""
    cfg = cfg or EnhanceConfig()
    raw = re.sub(r"\s+", " ", raw).strip().rstrip(".,")
    parts = [raw]

    if not _has(raw, _MOTION_HINTS):
        parts.append(motion_hint or cfg.default_motion)
    if "full body" not in raw.lower():
        parts.append(cfg.fullbody)
    if not _has(raw, _BG_HINTS):
        parts.append(cfg.default_background)
    parts.append(cfg.photoreal)
    parts.append(cfg.quality)
    parts.extend(cfg.extra_terms)

    # De-duplicate clauses while preserving order.
    seen, clauses = set(), []
    for clause in ", ".join(parts).split(", "):
        key = clause.strip().lower()
        if key and key not in seen:
            seen.add(key)
            clauses.append(clause.strip())
    return ", ".join(clauses), cfg.negative


if __name__ == "__main__":
    import sys
    raw = sys.argv[1] if len(sys.argv) > 1 else "a dog playing"
    pos, neg = enhance_prompt(raw)
    print("RAW:     ", raw)
    print("ENHANCED:", pos)
    print("NEGATIVE:", neg)
