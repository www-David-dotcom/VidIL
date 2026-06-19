"""General source-video -> target-scene prompt proposer (VLM).

Replaces the demo-specific, hardcoded prompt heuristics: a small vision-language model
(Qwen2.5-VL) watches the SOURCE video and proposes a target scene whose subject's
silhouette / luminance layout / motion can occupy the source subject's region — for ANY
source, with no baked-in subject.

Runs in the ISOLATED `.venv-vlm` (transformers>=4.49, conflicts with the generator's
4.46.3). Invoked as a subprocess that writes a JSON; `scene_to_prompt` (pure-python, no
heavy imports) is importable from the main venv to map that JSON into the generator's
prompt + negatives. No silent fallback: invalid output raises.

  .venv-vlm/bin/python -m src.illusion.prompt_vlm --source demo/cxk_basketball.mp4 \
      --out outputs/scene.json --gpu N
"""
from __future__ import annotations

import argparse
import json
import os
import re

SYSTEM = (
    "You are a scene-design assistant for a hybrid-image video illusion. The illusion "
    "overlays a NEW subject onto a SOURCE video so that up close the result is a natural "
    "scene, but from afar (blurred + downsized) its coarse bright/dark layout still matches "
    "the source. Propose a target scene whose MAIN SUBJECT can fill the source subject's "
    "silhouette and luminance layout while performing the SAME kind of motion."
)
USER = (
    "Watch this video and answer ONLY with JSON, no prose:\n"
    "{\n"
    '  "source_subject": "<the main moving subject>",\n'
    '  "source_motion": "<dominant motion: vertical/horizontal, dynamic/static>",\n'
    '  "source_silhouette": "<tall/wide, compact/spread; where bright vs dark regions sit>",\n'
    '  "scene_subject": "<ONE natural subject whose full body can occupy that silhouette and do that motion>",\n'
    '  "scene_action": "<a single coherent action matching source_motion>",\n'
    '  "background": "<simple, stable, uncluttered background that stays the SAME all video>",\n'
    '  "luminance_match": "<how the subject dark/light parts align with the source>",\n'
    '  "avoid": ["<things that would break it: identity change, background swap, scene cut...>"]\n'
    "}\n"
    "Rules: scene_subject is a SINGLE subject (no crowds). background is one stable phrase. "
    "scene_action is ONE integral action, not a montage."
)
_KEYS = ("source_subject", "source_motion", "source_silhouette", "scene_subject",
         "scene_action", "background", "luminance_match", "avoid")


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
    """Map the VLM scene JSON -> (raw_prompt, motion_hint, extra_negatives). Pure python."""
    raw = f"{scene['scene_subject']} {scene['scene_action']}, {scene['background']}"
    motion = str(scene.get("scene_action", "")).strip()
    avoid = scene.get("avoid") or []
    extra_neg = ", ".join(str(a) for a in avoid)
    return raw.strip(), motion, extra_neg


def propose_scene(source: str, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                  n_frames: int = 6, fps: float = 0.5, device: str = "cuda") -> dict:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    # keep visual tokens small (few keyframes, low res) — we only need coarse content/layout
    proc = AutoProcessor.from_pretrained(model_id, max_pixels=160 * 28 * 28)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [
            {"type": "video", "path": source, "fps": fps, "max_frames": n_frames},
            {"type": "text", "text": USER},
        ]},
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
    ap = argparse.ArgumentParser(description="VLM source-video -> target-scene prompt JSON")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    scene = propose_scene(args.source, args.model, n_frames=args.n_frames)
    json.dump(scene, open(args.out, "w"), indent=2)
    print(f"[vlm] wrote scene proposal -> {args.out}")
    print(json.dumps(scene, indent=2))


if __name__ == "__main__":
    main()
