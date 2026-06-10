"""Top-level CLI dispatching to the teacher or student pipeline.

Usage:
    python -m src.pipeline --teacher \
        --source data/source_videos/demo/cxk_basketball.mp4 \
        --reference data/references/dalmatian.jpg \
        --prompt "a black-and-white dotted dog playing, running, jumping outdoors" \
        --alpha 0.5 \
        --output outputs/teacher/cxk_dalmatian.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    grp = p.add_mutually_exclusive_group(required=True)
    grp.add_argument("--teacher", action="store_true", help="Use Person A's training-free teacher.")
    grp.add_argument("--student", action="store_true", help="Use Person B's trained student.")

    p.add_argument("--source", type=Path, required=True, help="Path to source video.")
    p.add_argument("--reference", type=Path, required=True, help="Path to reference image.")
    p.add_argument("--prompt", type=str, default="", help="Optional text prompt.")
    p.add_argument("--alpha", type=float, default=0.5, help="Hiddenness in [0, 1].")
    p.add_argument("--output", type=Path, required=True, help="Output .mp4 path.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--config", type=Path, default=None, help="Override config YAML.")
    p.add_argument("--checkpoint", type=Path, default=None, help="Student adapter checkpoint.")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.teacher:
        from .teacher.pipeline import run_teacher

        run_teacher(
            source_video=args.source,
            reference_image=args.reference,
            prompt=args.prompt,
            alpha=args.alpha,
            output_path=args.output,
            seed=args.seed,
            config_path=args.config,
        )
    else:
        from .student.inference import run_student

        run_student(
            source_video=args.source,
            reference_image=args.reference,
            prompt=args.prompt,
            alpha=args.alpha,
            output_path=args.output,
            seed=args.seed,
            config_path=args.config,
            checkpoint_path=args.checkpoint,
        )


if __name__ == "__main__":
    main()
