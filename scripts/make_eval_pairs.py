"""Freeze the 30 (source_video, reference, prompt, alpha) eval pairs.

Owned by: Person C.
See WORKLOAD.md §3.3 step 3.

The eval set is deliberately GENERAL: it spans the source families defined in
WORKLOAD.md §2 (human action / dance, animal / object / scene, curated stock,
and an optional face subset) rather than being all talking-head clips. Auto
pairs are selected round-robin across whatever families normalize_data has
produced, so the frozen set is balanced instead of dominated by one source.

This must be run on a machine where ``data/source_videos/eval/`` and
``data/references/`` have been populated by ``scripts/normalize_data`` (i.e. the
cluster), then committed with ``--freeze``. After freezing, never re-roll; if a
clip is broken, REPLACE it deterministically.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

EVAL_PAIRS_PATH = Path("data/eval_pairs.json")
EVAL_PAIRS_VERSION = 2
N_EVAL_PAIRS = 30
ALPHAS = (0.2, 0.4, 0.6, 0.8)
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# Map a normalized video's filename prefix (the token before the first "_") to
# the general source family it belongs to. normalize_data names outputs
# ``{source}_{index}_{hash}.mp4``; keep this map in sync with the sources it
# emits. Unknown prefixes fall back to "other" so the set still builds.
SOURCE_FAMILY = {
    "ucf101": "human_action",
    "kinetics": "human_action",
    "aist": "human_action",
    "davis": "animal_object_scene",
    "ytvos": "animal_object_scene",
    "pexels": "curated_stock",
    "pixabay": "curated_stock",
    "celebvhq": "face_subset",
    "hdtf": "face_subset",
}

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


def _family(stem: str) -> str:
    """Source family for a normalized video filename stem."""
    prefix = stem.split("_", 1)[0].lower()
    return SOURCE_FAMILY.get(prefix, "other")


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


def _select_balanced(videos: list[Path], n: int) -> list[Path]:
    """Pick ``n`` videos round-robin across source families (deterministic).

    Sorting within each family and iterating families in sorted order keeps the
    selection reproducible while ensuring the eval set spans families instead of
    being dominated by whichever source happens to be largest.
    """
    by_family: dict[str, list[Path]] = defaultdict(list)
    for video in sorted(videos):
        by_family[_family(video.stem)].append(video)

    families = sorted(by_family)
    cursors = dict.fromkeys(families, 0)
    selected: list[Path] = []
    while len(selected) < n and any(cursors[f] < len(by_family[f]) for f in families):
        for family in families:
            if cursors[family] < len(by_family[family]):
                selected.append(by_family[family][cursors[family]])
                cursors[family] += 1
                if len(selected) >= n:
                    break
    return selected


def build_eval_pairs() -> list[dict]:
    """Construct 30 deterministic eval pairs from normalized local assets.

    The first pair is the canonical CXK→Dalmatian demo committed under
    ``demo/``. The remaining 29 pairs are selected round-robin across the source
    families present under ``data/source_videos/eval`` and paired with the
    lexicographically first reference images. Deterministic: no randomness, no
    re-rolling, stable IDs derived from filenames.
    """
    eval_videos = sorted(Path("data/source_videos/eval").glob("*.mp4"))
    references = sorted(
        p for p in Path("data/references").rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )

    needed_auto_pairs = N_EVAL_PAIRS - 1
    if len(eval_videos) < needed_auto_pairs:
        raise RuntimeError(
            f"Need at least {needed_auto_pairs} normalized eval videos under data/source_videos/eval; "
            f"found {len(eval_videos)}. Run scripts.normalize_data (with the general source families) first."
        )
    if len(references) < needed_auto_pairs:
        raise RuntimeError(
            f"Need at least {needed_auto_pairs} normalized references under data/references; "
            f"found {len(references)}. Run scripts.normalize_data first."
        )

    pairs = [dict(CANONICAL_PAIR)]
    _assert_exists(pairs[0])

    selected_videos = _select_balanced(eval_videos, needed_auto_pairs)
    for index, (video, reference) in enumerate(zip(selected_videos, references, strict=False), start=1):
        family = _family(video.stem)
        pair = {
            "id": f"eval_{index:02d}_{_slug(video.stem)}_{_slug(reference.stem)}",
            "source_video": _repo_relative(video),
            "reference": _repo_relative(reference),
            "prompt": _reference_prompt(reference),
            "alpha": ALPHAS[(index - 1) % len(ALPHAS)],
            "tags": ["auto", family, "normalized_reference"],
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
    families = sorted({tag for pair in pairs for tag in pair["tags"]} & set(SOURCE_FAMILY.values()))
    payload = {
        "version": EVAL_PAIRS_VERSION,
        "frozen": args.freeze,
        "families": families,
        "pairs": pairs,
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(pairs)} pairs to {args.output} (frozen={args.freeze}; families={families})")


if __name__ == "__main__":
    main()
