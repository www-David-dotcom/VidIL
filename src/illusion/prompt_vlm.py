"""VLM prompt REINFORCER (replaces the hardcoded prompt_engineering.py).

A small vision-language model (Qwen2.5-VL) watches the SOURCE video and rewrites the
**user's own prompt** to fit the illusion objective — full-body subject, a motion matching
the source, a simple stable background, photoreal, with luminance alignment — only filling
in what the user left vague/inconsistent. It does NOT invent or swap the user's subject; it
is a preprocessing tool, not a scene generator.

Runs in the ISOLATED `.venv-vlm` (transformers>=4.49, conflicts with the generator's
4.46.3). Invoked as a subprocess that writes a JSON; `scene_to_prompt` (pure-python, no
heavy imports) maps that JSON into (refined_prompt, motion, negatives). No silent fallback.

  .venv-vlm/bin/python -m src.illusion.prompt_vlm --source demo/cxk_basketball.mp4 \
      --prompt "a dog" --out outputs/prompt.json --gpu N
"""
from __future__ import annotations

import argparse
import json
import os
import re

SYSTEM = (
    "You REINFORCE a user's text prompt for a hybrid-image video illusion (a normal scene up "
    "close; from afar its coarse bright/dark layout matches a SOURCE video). You do NOT invent "
    "or change the user's chosen subject — you keep it and rewrite the prompt so it fits the "
    "illusion objective: a FULL-BODY subject doing a motion that matches the source's motion, in "
    "a RICH, photorealistic, natural environment that stays ONE coherent scene with NO cuts or "
    "identity changes (coherent does NOT mean empty or frozen — a detailed, moving background is "
    "good and helps the whole frame collaborate on the illusion). Align the subject's dark/light "
    "parts AND the surrounding scene's dark/light regions to the source's coarse layout. Only "
    "fill in what the user left vague; never replace their subject or add unrelated subjects."
)
USER = (
    "The user's prompt is: \"{user_prompt}\"\n"
    "Watch the source video and answer ONLY with JSON, no prose:\n"
    "{{\n"
    '  "source_motion": "<dominant source motion: vertical/horizontal, dynamic/static>",\n'
    '  "source_silhouette": "<tall/wide, compact/spread; where bright vs dark regions sit>",\n'
    '  "refined_prompt": "<ONE rich sentence>",\n'
    '  "luminance_match": "<how the subject dark/light parts should align with the source>",\n'
    '  "negative": ["<terms to avoid: changing background, camera motion, scene cut, '
    'multiple subjects, deformed>"]\n'
    "}}\n"
    "refined_prompt MUST be one sentence containing ALL of: (1) the user's subject (kept "
    "verbatim, never swapped), (2) the phrase 'full body', (3) a single dynamic action matching "
    "source_motion, (4) a RICH, coherent natural environment (detailed and atmospheric, ONE "
    "scene, no cuts — NOT 'simple/empty/static'), (5) 'photorealistic, highly detailed'. Do NOT "
    "add extra subjects (no balls, toys, people). "
    'Example for user prompt "a dog" + a vertically-jumping source: "a full body black and white '
    'dog leaping and bounding dynamically through tall sunlit grass in a meadow with distant '
    'trees and dramatic clouds, photorealistic, highly detailed fur".'
)
_KEYS = ("source_motion", "source_silhouette", "refined_prompt", "luminance_match", "negative")


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        raise ValueError(f"VLM returned no JSON object:\n{raw[:500]}")
    obj = json.loads(m.group(0))
    missing = [k for k in _KEYS if k not in obj]
    if missing:
        raise ValueError(f"VLM JSON missing keys {missing}: {obj}")
    return obj


def scene_to_prompt(scene: dict) -> tuple[str, str, str]:
    """Map the VLM JSON -> (refined_prompt, motion_hint, extra_negatives). Pure python.

    The VLM REINFORCES the user's prompt (keeps their subject); refined_prompt is the final
    objective-aligned positive prompt for the generator."""
    refined = str(scene["refined_prompt"]).strip()
    motion = str(scene.get("source_motion", "")).strip()
    neg = scene.get("negative") or []
    extra_neg = ", ".join(str(a) for a in neg)
    return refined, motion, extra_neg


def _keyframes(source: str, n_frames: int, max_side: int = 420):
    """Pre-extract a few evenly-spaced, downsized keyframes (PIL). Passing small images instead
    of a video path keeps the visual-token count bounded (path-loading OOMs on 720p clips)."""
    import decord
    import numpy as np
    from PIL import Image
    vr = decord.VideoReader(source)
    idx = np.linspace(0, len(vr) - 1, min(n_frames, len(vr))).astype(int)
    out = []
    for i in idx:
        im = Image.fromarray(vr[int(i)].asnumpy())
        w, h = im.size
        s = max_side / max(w, h)
        if s < 1:
            im = im.resize((int(w * s), int(h * s)), Image.BICUBIC)
        out.append(im)
    return out


def reinforce_prompt(source: str, user_prompt: str,
                     model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                     n_frames: int = 6, device: str = "cuda") -> dict:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id, max_pixels=420 * 420)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device, low_cpu_mem_usage=True)
    frames = _keyframes(source, n_frames)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": (
            [{"type": "image", "image": f} for f in frames]
            + [{"type": "text", "text": USER.format(user_prompt=user_prompt)}]
        )},
    ]
    inputs = proc.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=384, do_sample=False)
    raw = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    del model
    torch.cuda.empty_cache()
    return _parse_json(raw)


def main() -> None:
    ap = argparse.ArgumentParser(description="VLM prompt reinforcer (keeps the user's subject)")
    ap.add_argument("--source", required=True)
    ap.add_argument("--prompt", required=True, help="the user's raw prompt to reinforce")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n-frames", type=int, default=6)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    scene = reinforce_prompt(args.source, args.prompt, args.model, n_frames=args.n_frames)
    json.dump(scene, open(args.out, "w"), indent=2)
    print(f"[vlm] wrote reinforced prompt -> {args.out}")
    print(json.dumps(scene, indent=2))


if __name__ == "__main__":
    main()
