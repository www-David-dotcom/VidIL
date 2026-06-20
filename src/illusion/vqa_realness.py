"""Open-ended VQA realness gate (replaces the fooled binary CLIP classifier).

The user's rule: do NOT ask a classifier "is this a <subject>?" (it rates fluffy unidentifiable
blobs P(subject)=0.97). Instead ask a VLM open-endedly *what* the main subject is, THEN decide
whether that free-form answer is a clearly-recognizable instance of the target subject. A
capable VLM names a blob "a white furry blob" and then answers "no", so blobs fail — exactly
the realness the user wants, with the bar set high.

Runs in the ISOLATED `.venv-vlm` (Qwen2.5-VL, transformers>=4.49). Subprocess → writes JSON.

  .venv-vlm/bin/python -m src.illusion.vqa_realness --video outputs/out.mp4 \
      --subject "dog" --out outputs/eval/X/vqa.json --gpu N
"""
from __future__ import annotations

import argparse
import json
import os
import re

# One open question per keyframe: NAME it first (open), THEN a strict yes/no recognizability
# gate on that named subject. Naming first is the user's "say what it is, then determine".
QUESTION = (
    "Look at this image. Answer in EXACTLY two lines, nothing else.\n"
    "Line 1 — NAME: in 1-3 words, what is the single main subject? (If it is not a clearly "
    "recognizable real thing, name it plainly, e.g. 'furry blob', 'abstract shape'.)\n"
    "Line 2 — IS_{SUBJECT_UPPER}: answer strictly 'yes' or 'no' — is the main subject a clearly "
    "recognizable, natural-looking {subject} (not a blob, smear, or ambiguous shape)?"
)


def _keyframes(video: str, n_frames: int, max_side: int = 448):
    import decord
    import numpy as np
    from PIL import Image
    vr = decord.VideoReader(video)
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


def _parse(raw: str) -> tuple[str, bool]:
    """Return (named_subject, is_recognizable_subject). Line 1 = open name; last line = yes/no."""
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if not lines:
        return "", False
    name = re.sub(r"^(line\s*1\s*[-:.]?\s*)?(name|subject)?\s*[:\-]?\s*", "", lines[0],
                  flags=re.IGNORECASE).strip()
    verdict = bool(re.search(r"\byes\b", lines[-1].lower()))
    return name[:60], verdict


def score(video: str, subject: str, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
          n_frames: int = 12, device: str = "cuda") -> dict:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    proc = AutoProcessor.from_pretrained(model_id, max_pixels=448 * 448)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map=device, low_cpu_mem_usage=True)
    frames = _keyframes(video, n_frames)
    q = QUESTION.replace("{SUBJECT_UPPER}", re.sub(r"[^A-Za-z]", "", subject).upper() or "SUBJECT")
    q = q.replace("{subject}", subject)

    names, verdicts = [], []
    with torch.inference_mode():
        for im in frames:
            messages = [{"role": "user", "content": [
                {"type": "image", "image": im}, {"type": "text", "text": q}]}]
            inputs = proc.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True,
                return_dict=True, return_tensors="pt").to(model.device)
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
            raw = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)[0]
            name, ok = _parse(raw)
            names.append(name)
            verdicts.append(ok)
    del model
    torch.cuda.empty_cache()

    from collections import Counter
    distinct = Counter(n.lower() for n in names if n)
    frac = float(sum(verdicts) / max(1, len(verdicts)))
    return {
        "subject": subject, "n_frames": len(frames),
        "vqa_realness_frac": frac,
        "named_subjects": names,
        "distinct_named": dict(distinct.most_common()),
        "per_frame_ok": verdicts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Open-ended VQA realness gate")
    ap.add_argument("--video", required=True)
    ap.add_argument("--subject", required=True,
                    help="subject phrase to gate recognizability on, e.g. 'dog', 'person', 'car'")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n-frames", type=int, default=12)
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    res = score(args.video, args.subject, args.model, n_frames=args.n_frames)
    json.dump(res, open(args.out, "w"), indent=2)
    print(f"[vqa] realness {res['vqa_realness_frac']*100:.0f}%  named={res['distinct_named']}")
    print(f"[vqa] wrote -> {args.out}")


if __name__ == "__main__":
    main()
