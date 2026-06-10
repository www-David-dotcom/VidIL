"""Freeze the 30 (source_video, reference, prompt, alpha) eval pairs.

Owned by: Person C.
See WORKLOAD.md §3.3 step 3.

After this is run, `data/eval_pairs.json` is committed and never re-rolled.
If a clip is broken, REPLACE it deterministically — never re-run with a
new seed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

EVAL_PAIRS_PATH = Path("data/eval_pairs.json")
N_EVAL_PAIRS = 30
ALPHAS = (0.2, 0.4, 0.6, 0.8)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

CANONICAL_PAIR = {
    "id": "cxk_dalmatian",
    "source_video": "demo/cxk_basketball.mp4",
    "reference": "demo/Dalmatian.png",
    "prompt": "a black-and-white dotted dog playing, running, jumping outdoors",
    "alpha": 0.5,
    "tags": ["canonical", "person_to_animal"],
}


def _repo_relative(path: Path) -> str:
    return path.as_posix()


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "item"


def _reference_prompt(reference: Path) -> str:
    stem = reference.stem
    # Normalized references are usually named like
    # places365_<category>_0000_<hash>.jpg. Recover the category when present.
    match = re.match(r"(?:places365|laion_aes)_([a-z0-9_]+)_\d{4}_[a-f0-9]{8}$", stem)
    if match:
        category = match.group(1).replace("_", " ")
        if category and category != "unknown":
            return f"a coherent {category} scene matching the reference image"
    return "a visually coherent scene matching the reference image"


def _assert_exists(pair: dict) -> None:
    missing = [key for key in ("source_video", "reference") if not Path(pair[key]).exists()]
    if missing:
        fields = ", ".join(f"{key}={pair[key]!r}" for key in missing)
        raise FileNotFoundError(f"eval pair {pair['id']!r} references missing files: {fields}")


def build_eval_pairs() -> list[dict]:
    """Construct 30 deterministic eval pairs from normalized local assets.

    The first pair is the canonical CXK→Dalmatian demo committed under
    ``demo/``. The remaining 29 pairs use the lexicographically first normalized
    eval videos and reference images. This is intentionally deterministic: no
    randomness, no re-rolling, and stable IDs derived from filenames.
    """
    eval_videos = sorted(Path("data/source_videos/eval").glob("*.mp4"))
    references = sorted(
        p for p in Path("data/references").rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    needed_auto_pairs = N_EVAL_PAIRS - 1
    if len(eval_videos) < needed_auto_pairs:
        raise RuntimeError(
            f"Need at least {needed_auto_pairs} normalized eval videos under data/source_videos/eval; "
            f"found {len(eval_videos)}. Run scripts.normalize_data first."
        )
    if len(references) < needed_auto_pairs:
        raise RuntimeError(
            f"Need at least {needed_auto_pairs} normalized references under data/references; "
            f"found {len(references)}. Run scripts.normalize_data first."
        )

    pairs = [dict(CANONICAL_PAIR)]
    _assert_exists(pairs[0])

    for index, (video, reference) in enumerate(zip(eval_videos, references, strict=False), start=1):
        if len(pairs) >= N_EVAL_PAIRS:
            break
        pair = {
            "id": f"eval_{index:02d}_{_slug(video.stem)}_{_slug(reference.stem)}",
            "source_video": _repo_relative(video),
            "reference": _repo_relative(reference),
            "prompt": _reference_prompt(reference),
            "alpha": ALPHAS[(index - 1) % len(ALPHAS)],
            "tags": ["auto", "hdtf", "normalized_reference"],
        }
        _assert_exists(pair)
        pairs.append(pair)

    if len(pairs) != N_EVAL_PAIRS:
        raise RuntimeError(f"Expected {N_EVAL_PAIRS} eval pairs, built {len(pairs)}")
    if len({pair["id"] for pair in pairs}) != len(pairs):
        raise RuntimeError("Eval pair IDs are not unique")
    return pairs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=EVAL_PAIRS_PATH)
    p.add_argument("--freeze", action="store_true", help="Mark the file as frozen (no further edits allowed).")
    args = p.parse_args()

    pairs = build_eval_pairs()
    payload = {"version": 1, "frozen": args.freeze, "pairs": pairs}
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pairs)} pairs to {args.output} (frozen={args.freeze})")


if __name__ == "__main__":
    main()
