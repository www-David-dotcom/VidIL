"""Freeze the 30 (source_video, reference, prompt, α) eval pairs.

Owned by: Person C.
See WORKLOAD.md §3.3 step 3.

After this is run, `data/eval_pairs.json` is committed and never re-rolled.
If a clip is broken, REPLACE it deterministically — never re-run with a
new seed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EVAL_PAIRS_PATH = Path("data/eval_pairs.json")


def build_eval_pairs() -> list[dict]:
    """Construct 30 eval pairs spanning the four reference domains.

    Layout (target):
        - 7 town / panoramic clips
        - 7 forest / nature clips
        - 7 dotted-dog / Arcimboldo clips
        - 4 stone wall / texture clips
        - 5 self-recorded clips (canonical CXK + 4 teammate clips)

    Each entry is a dict matching the schema in data/README.md.
    """
    raise NotImplementedError(
        "Person C: implement per WORKLOAD.md §3.3 step 3. "
        "Hand-pick clips and references; this function should be "
        "deterministic and reproducible (no randomness)."
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=EVAL_PAIRS_PATH)
    p.add_argument("--freeze", action="store_true",
                   help="Mark the file as frozen (no further edits allowed).")
    args = p.parse_args()

    pairs = build_eval_pairs()
    payload = {"version": 1, "frozen": args.freeze, "pairs": pairs}
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Wrote {len(pairs)} pairs to {args.output} (frozen={args.freeze})")


if __name__ == "__main__":
    main()
