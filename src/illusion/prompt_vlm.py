"""VLM prompt builder — the prompt stage of the pipeline (wired into cli.py).

Two halves, by design:

* **VLM rewriter** (heavy; runs in the isolated ``.venv-vlm`` as a subprocess, since Qwen2.5-VL
  needs transformers>=4.49 which conflicts with the generator's pinned 4.46.3). It watches the
  SOURCE video as ORDERED TIME-WINDOWS — not as one unified blob, so long clips whose motion
  changes over time are perceived window-by-window — and writes a RICH, specific prompt for the
  user's subject: a specific recognizable VARIETY, detailed coloring (high-contrast when the
  source is), surface texture, a layered bright background, and source-matched motion. It KEEPS
  the user's subject category; it never swaps it for something unrelated.

* **Deterministic assembler** (light; runs in the generator venv via :func:`assemble_prompt`).
  It wraps the VLM's fields in a fixed, subject-agnostic scaffold — full-body framing,
  photoreal/quality tags, de-duplication, a matched anti-drift negative, and a high-contrast
  fallback — so the illusion scaffolding is guaranteed regardless of how the VLM phrases things.

This generalizes an earlier hand-written rule-based rewriter: its subject-agnostic scaffold
(QUALITY/PHOTOREAL/FULLBODY/ATMOSPHERE/NEGATIVE, clause de-dup) is kept here, but the demo-specific
pieces — hardcoded background/motion keyword lists and quadruped motion verbs — are replaced by what
the VLM extracts from *this* video. The target is a prompt as rich and specific as a careful
artist's prompt (the baseline example below), produced automatically for any source.

  .venv-vlm/bin/python -m src.illusion.prompt_vlm --source demo/cxk_basketball.mp4 \
      --prompt "a dog" --out outputs/scene.json --gpu N
"""
from __future__ import annotations

import argparse
import json
import os
import re

# --- Subject-agnostic scaffold (the reusable part of the old prompt_engineering.py) -------------
PHOTOREAL = "photorealistic, natural lighting, realistic"
QUALITY = "highly detailed, sharp focus, high quality, 8k"
FULLBODY = "full body, entire body visible, centered composition"
# Always-appended atmospheric depth (matches the baseline's richer, layered scene).
ATMOSPHERE = "in a richly detailed natural environment with depth and atmosphere, consistent coherent scene"
# Fallbacks so the assembled prompt is always rich even if the VLM leaves a field empty.
DEFAULT_BACKGROUND = "in a richly detailed natural environment with depth and atmosphere, consistent coherent scene"
DEFAULT_MOTION = "in dynamic full-body motion, mid-action"
# A hidden-figure illusion is luminance-based, so a strong bi-colored subject (the "Dalmatian
# effect") reproduces the source's coarse dark/light far better than a uniform one. If the user
# gave no colour and the VLM omitted one, inject this so the subject is never a washed-out blob.
HIGH_CONTRAST_DEFAULT = "high-contrast black and white"
_COLOR_WORDS = (
    "black", "white", "brown", "tan", "golden", "gold", "red", "blue", "green", "yellow",
    "orange", "purple", "pink", "gray", "grey", "silver", "cream", "ginger", "spotted",
    "striped", "bicolor", "bi-color", "colorful", "colourful", "high-contrast", "high contrast",
    "dalmatian", "piebald", "tuxedo",
)

SYSTEM = (
    "You rewrite a user's prompt for a hybrid-image video illusion: up close the video looks like "
    "the USER's subject; from afar (blurred) its coarse BRIGHT/DARK layout must reproduce the "
    "SOURCE shown as ordered time-windows. CRITICAL: the source shows a DIFFERENT subject, used "
    "ONLY for its light/dark layout — NEVER describe, name, or reproduce the source's subject (if "
    "the source shows a person, you do NOT output a person). You always describe the USER's "
    "subject. Produce RICH, but SHORT, field values. Rules:\n"
    "1. Keep the user's subject; add no other subjects.\n"
    "2. The subject must read as a CRISP, recognizable real instance — never a fuzzy blob: give a "
    "SHORT, DETAILED coloring/markings phrase (e.g. 'black and white'). AVOID fluffy/soft/furry "
    "wording, which smears into an unrecognizable blob.\n"
    "3. CONTRAST: if the source is high-contrast (dark subject vs bright surround, or vice versa), "
    "use the MAXIMUM light/dark bi-coloring — near-BLACK and near-WHITE (e.g. 'black and white') — "
    "so the subject's dark parts fall as dark as the source's and its light parts as light. Avoid "
    "washed mid-tones (plain brown/tan/grey). (Skip only if the user already named a colour.)\n"
    "4. BACKGROUND: match the source background's BRIGHTNESS; ONE coherent, bright natural scene "
    "with (a) a TEXTURED FOREGROUND GROUND COVER the subject moves THROUGH (e.g. tall meadow grass, "
    "a grassy field) — this grounds the subject and gives a sharp, clean foreground instead of "
    "empty haze — and (b) LAYERED DISTANT features for depth (distant trees, rolling hills, "
    "dramatic clouds) with natural atmosphere. Rich but calm: keep busy elements DISTANT and still. "
    "AVOID close ANIMATED clutter (crashing waves, swaying foreground trees, crowds) and do NOT "
    "copy the literal source location.\n"
    "5. MOTION: output ONLY how the USER's subject NATURALLY moves at speed — its OWN locomotion "
    "verbs (an animal: running, galloping, bounding, leaping; a vehicle: speeding) in the DIRECTION "
    "from the geometric facts (horizontal -> running/galloping forward; vertical -> leaping/jumping "
    "up), moving THROUGH the foreground ground cover. Describe the SUBJECT's locomotion ONLY. NEVER "
    "describe or copy the SOURCE's pose or action — do NOT write 'dancing', 'bent knees', 'waving', "
    "'arms', 'standing', or anything the source's subject does. Keep the subject in its natural "
    "stance; no static adjectives ('energetic', 'dynamic') alone."
)
USER = (
    'The user\'s subject is: "{user_prompt}". You must describe THIS, never the source\'s subject.\n'
    "MEASURED geometric facts about the source (from segmentation — TRUST THESE over your own "
    "visual reading): {hint}\n"
    "You are shown {n} ordered source windows above (for the source's overall ENERGY and DIRECTION "
    "only — do NOT catalog or copy what the source's subject does). Reply with ONLY a JSON object:\n"
    "{{\n"
    '  "subject_appearance": "<SHORT coloring/markings for the user\'s subject (e.g. \'black and '
    "white'); strongly high-contrast / bi-colored if the source is high-contrast; EMPTY only if "
    'the user already named a colour>",\n'
    '  "motion": "<the USER subject\'s OWN natural locomotion at speed (running/galloping/leaping '
    "per the geometry direction) moving THROUGH the foreground; action verbs only; NEVER copy the "
    'source\'s pose/action (no \'dancing\', \'bent knees\', \'standing\')>",\n'
    '  "background": "<ONE coherent, bright natural scene with a TEXTURED FOREGROUND ground cover '
    "the subject moves through (e.g. tall meadow grass) PLUS layered DISTANT features (distant "
    "trees, hills, dramatic clouds) and natural atmosphere; rich but calm, no close/animated "
    'clutter; no cuts; do NOT copy the source location>",\n'
    '  "negative": ["<terms to avoid: changing background, scene cut, multiple subjects, deformed, '
    'fuzzy blob>"]\n'
    "}}\n"
    "Example field values for a DIFFERENT subject + a dark, dynamic source on a bright background "
    "(adapt, do NOT copy): subject_appearance 'black and white', motion 'running, leaping and "
    "bounding through tall grass', background 'tall sunlit meadow grass with distant trees and "
    "dramatic clouds'."
)
_KEYS = ("subject_appearance", "motion", "background", "negative")


def _has_color(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in _COLOR_WORDS)


def _parse_json(raw: str, required: tuple = _KEYS) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        raise ValueError(f"VLM returned no JSON object:\n{raw[:500]}")
    obj = json.loads(m.group(0))
    missing = [k for k in required if k not in obj]
    if missing:
        raise ValueError(f"VLM JSON missing keys {missing}: {obj}")
    return obj


def assemble_prompt(user_subject: str, scene: dict, base_negative: str,
                    inject_contrast_default: bool = True) -> tuple[str, str]:
    """Deterministically assemble (positive, negative) from the user's subject + the VLM fields.

    Uses the VLM's rich ``subject_phrase`` (a specific, detailed rendering of the user's subject)
    plus its motion/background, wrapped in the fixed scaffold (full-body, photoreal, quality) with
    order-preserving de-duplication and ``base_negative`` + the VLM's extra negatives. A
    high-contrast fallback guarantees a legible figure if no colour was supplied anywhere.
    """
    user_subject = re.sub(r"\s+", " ", user_subject).strip().rstrip(".,")
    # Build the subject from the USER's noun (always preserved, so the source's subject can never
    # leak in): insert a SHORT appearance after the article, then append a SHORT texture.
    appearance = str(scene.get("subject_appearance", "")).strip().rstrip(".,")
    if not appearance and inject_contrast_default and not _has_color(user_subject):
        appearance = HIGH_CONTRAST_DEFAULT
    if appearance:
        m = re.match(r"^(a|an|the)\s+(.*)", user_subject, flags=re.IGNORECASE)
        subject = f"{m.group(1)} {appearance} {m.group(2)}" if m else f"{appearance} {user_subject}"
    else:
        subject = user_subject

    motion = str(scene.get("motion", "")).strip().rstrip(".,") or DEFAULT_MOTION
    background = str(scene.get("background", "")).strip().rstrip(".,") or DEFAULT_BACKGROUND
    parts = [subject, FULLBODY, motion, background, ATMOSPHERE, PHOTOREAL, QUALITY]

    seen, clauses = set(), []
    for clause in ", ".join(parts).split(", "):
        key = clause.strip().lower()
        if key and key not in seen:
            seen.add(key)
            clauses.append(clause.strip())
    positive = ", ".join(clauses)

    extra = ", ".join(str(a).strip() for a in (scene.get("negative") or []) if str(a).strip())
    negative = f"{base_negative}, {extra}" if extra else base_negative
    return positive, negative


def _window_keyframes(source: str, n_windows: int, per_window: int, max_side: int = 420):
    """Split the source into ``n_windows`` consecutive time-windows and sample ``per_window``
    downsized frames from each. Returns a list (one entry per window) of PIL image lists, so the
    VLM perceives each segment of a long, time-varying clip rather than one global snapshot."""
    import decord
    import numpy as np
    from PIL import Image
    vr = decord.VideoReader(source)
    n = len(vr)
    n_windows = max(1, min(n_windows, n))
    bounds = np.linspace(0, n, n_windows + 1).astype(int)
    windows = []
    for wi in range(n_windows):
        lo, hi = int(bounds[wi]), max(int(bounds[wi]) + 1, int(bounds[wi + 1]))
        idx = np.unique(np.linspace(lo, hi - 1, per_window).astype(int))
        ims = []
        for i in idx:
            im = Image.fromarray(vr[int(i)].asnumpy())
            w, h = im.size
            s = max_side / max(w, h)
            if s < 1:
                im = im.resize((int(w * s), int(h * s)), Image.BICUBIC)
            ims.append(im)
        windows.append(ims)
    return windows


def reinforce_prompt(source: str, user_prompt: str,
                     model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                     n_windows: int = 4, per_window: int = 2,
                     device: str = "cuda", hint: str = "") -> dict:
    """Run the windowed VLM rewriter and return the structured scene dict (rich one-shot)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id, max_pixels=420 * 420)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device, low_cpu_mem_usage=True)
    windows = _window_keyframes(source, n_windows, per_window)
    hint = hint or "(none provided — infer pose and motion from the windows)"

    content: list[dict] = []
    for wi, ims in enumerate(windows):
        content.append({"type": "text", "text": f"--- Source window {wi + 1} of {len(windows)} ---"})
        content += [{"type": "image", "image": im} for im in ims]
    content.append({"type": "text",
                    "text": USER.format(user_prompt=user_prompt, hint=hint, n=len(windows))})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": content},
    ]
    inputs = proc.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=480, do_sample=False)
    raw = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    del model
    torch.cuda.empty_cache()
    return _parse_json(raw)


def main() -> None:
    ap = argparse.ArgumentParser(description="Windowed VLM prompt rewriter (keeps the user's subject)")
    ap.add_argument("--source", required=True)
    ap.add_argument("--prompt", required=True, help="the user's raw subject prompt to keep")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n-windows", type=int, default=4, help="temporal windows to perceive the source in")
    ap.add_argument("--per-window", type=int, default=2, help="frames sampled per window")
    ap.add_argument("--hint", default="",
                    help="measured geometric facts about the source (aspect + motion axis) the "
                         "VLM should trust over its own visual reading; see silhouette.geometry_hint")
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    scene = reinforce_prompt(args.source, args.prompt, args.model,
                             n_windows=args.n_windows, per_window=args.per_window, hint=args.hint)
    json.dump(scene, open(args.out, "w"), indent=2)
    print(f"[vlm] wrote scene -> {args.out}")
    print(json.dumps(scene, indent=2))


if __name__ == "__main__":
    main()
