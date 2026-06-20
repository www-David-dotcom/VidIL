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
    "the USER's subject; from afar (blurred) its coarse BRIGHT/DARK layout must reproduce a SOURCE "
    "video shown as ordered time-windows. The source is used ONLY for its light/dark layout.\n"
    "HARD RULES:\n"
    "1. ALWAYS describe the USER's subject. NEVER describe, name, or reproduce the SOURCE's subject "
    "or its actions (if the source shows a person dancing, you output NEITHER a person NOR dancing).\n"
    "2. NEVER reuse the wording of these instructions. EVERY field value MUST be specific to the "
    "USER's subject and to what you actually see in THIS source. A value that could fit some other "
    "generic subject is WRONG — rewrite it for the user's subject.\n"
    "3. CONTRAST: arrange the subject's coarse DARK and LIGHT areas to match the source's layout "
    "(dark where the source is dark, light where it is light). If the source is high-contrast, give "
    "the subject strongly contrasting tones. Skip if the user already fixed the colours.\n"
    "4. DEPICT THE SUBJECT NATURALLY FOR WHAT IT IS:\n"
    "   - a MOVING subject (animal / person / vehicle): show it in its OWN natural full-body motion "
    "with action verbs that suit it (running, flying, swimming, driving), in a setting it belongs "
    "in.\n"
    "   - a STATIC subject, OBJECT, or a SCENE / place / landscape / building: show it calmly and "
    "naturally; its 'motion' is at most a gentle ambient or camera character (shifting light, "
    "drifting clouds, a slow pan) — NOT locomotion.\n"
    "5. ONE coherent, bright, photoreal place with natural DEPTH (a near element plus distant "
    "features that suit the scene — hills, trees, peaks, sky, skyline, water…), overall brightness "
    "matched to the source; no cuts, no added subjects, never copy the literal source location."
)
USER = (
    'The user\'s subject is: "{user_prompt}". Describe THIS — never the source\'s subject.\n'
    "Measured geometric facts about the source (use ONLY to match the from-afar layout): {hint}\n"
    "The {n} source windows above are ONLY for the source's overall ENERGY, DIRECTION and bright/dark "
    "layout — do NOT catalog or copy what the source's subject does. Reply with ONLY a JSON object "
    'whose EVERY value is specific to "{user_prompt}":\n'
    "{{\n"
    '  "subject_kind": "<classify the USER subject from the USER\'s words ONLY, NOT from what the '
    "source shows: creature | person | vehicle | object | scene — a place, building, room, temple, "
    'or landscape is a SCENE, even if the source video shows a moving person or animal>",\n'
    '  "subject_appearance": "<short colours/tones for the user\'s subject so its dark/light can '
    "match the source; for a high-contrast source prefer strongly contrasting tones; EMPTY if the "
    'user already fixed the colours>",\n'
    '  "motion": "<a MOVING subject: its OWN natural full-body action (action verbs); a STATIC '
    "subject / object / scene: a gentle ambient or camera character (drifting clouds, shifting "
    'light, slow pan); NEVER the source\'s action>",\n'
    '  "background": "<the wider setting "{user_prompt}" belongs in: ONE coherent bright scene with '
    'natural depth, brightness matched to the source; no cuts; do NOT copy the source location>",\n'
    '  "negative": ["<terms to avoid: changing background, scene cut, multiple subjects, deformed>"]\n'
    "}}\n"
    'Every value must describe "{user_prompt}" — not any other subject and not any wording from '
    "these instructions."
)
_KEYS = ("subject_kind", "subject_appearance", "motion", "background", "negative")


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

    Wraps the VLM's short fields (appearance, motion, background) around the user's OWN subject noun
    (so the source's subject can never leak in) in a fixed scaffold (full-body / photoreal / quality
    / atmosphere), de-duplicated, with ``base_negative`` + the VLM's extra negatives. The scaffold
    adapts to ``subject_kind``: a SCENE / landscape drops the "full body" framing and the
    high-contrast figure default (its tones come from the VLM), since those only fit a discrete
    subject.
    """
    user_subject = re.sub(r"\s+", " ", user_subject).strip().rstrip(".,")
    kind = str(scene.get("subject_kind", "")).strip().lower()
    is_scene = kind in ("scene", "landscape", "place", "environment")
    # Appearance: insert a SHORT colour after the article. The high-contrast "Dalmatian" default is a
    # DISCRETE-FIGURE heuristic, so skip it for scenes (their tones come from the VLM/prompt).
    appearance = str(scene.get("subject_appearance", "")).strip().rstrip(".,")
    if not appearance and inject_contrast_default and not is_scene and not _has_color(user_subject):
        appearance = HIGH_CONTRAST_DEFAULT
    if appearance:
        m = re.match(r"^(a|an|the)\s+(.*)", user_subject, flags=re.IGNORECASE)
        subject = f"{m.group(1)} {appearance} {m.group(2)}" if m else f"{appearance} {user_subject}"
    else:
        subject = user_subject

    motion = str(scene.get("motion", "")).strip().rstrip(".,")
    if not motion:
        motion = "a slow, calm establishing shot" if is_scene else DEFAULT_MOTION
    background = str(scene.get("background", "")).strip().rstrip(".,") or DEFAULT_BACKGROUND
    # "full body, entire body visible" only fits a discrete subject, not a scene.
    parts = [subject, motion, background, ATMOSPHERE, PHOTOREAL, QUALITY]
    if not is_scene:
        parts.insert(1, FULLBODY)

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



