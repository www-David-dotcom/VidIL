"""Baselines — Person C.

Four CLI-backed baseline runners, each producing:

    outputs/{method}/{eval_pair_id}.mp4
    outputs/{method}/{eval_pair_id}.json

Each baseline lives in its own module in this package. This file is the
small registry/dispatcher used by CLIs and eval-grid code so method names,
output paths, and function imports stay consistent.

See WORKLOAD.md §3.3 step 2.
"""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ...contracts import (
    METHOD_BASELINE_ADAIN,
    METHOD_BASELINE_ANYV2V,
    METHOD_BASELINE_PERFRAME,
    METHOD_BASELINE_TEACHER_ONLY,
    OUTPUTS_ROOT,
    OutputSidecar,
    output_paths,
)
from ._utils import add_runtime_args, runtime_from_args

BaselineRunner = Callable[..., OutputSidecar]


@dataclass(frozen=True)
class BaselineSpec:
    """Metadata needed to call one baseline implementation."""

    cli_name: str
    method: str
    module_name: str
    function_name: str
    description: str


BASELINE_SPECS: tuple[BaselineSpec, ...] = (
    BaselineSpec(
        cli_name="adain",
        method=METHOD_BASELINE_ADAIN,
        module_name="adain",
        function_name="run_adain",
        description="Per-frame AdaIN style-transfer sanity floor.",
    ),
    BaselineSpec(
        cli_name="perframe_cn_ipa",
        method=METHOD_BASELINE_PERFRAME,
        module_name="perframe_cn_ipa",
        function_name="run_perframe_cn_ipa",
        description="Per-frame SD 1.5 + ControlNet + IP-Adapter baseline.",
    ),
    BaselineSpec(
        cli_name="anyv2v_qrm",
        method=METHOD_BASELINE_ANYV2V,
        module_name="anyv2v_qrm",
        function_name="run_anyv2v_qrm",
        description="AnyV2V propagation from a QR-Monster-edited keyframe.",
    ),
    BaselineSpec(
        cli_name="teacher_only",
        method=METHOD_BASELINE_TEACHER_ONLY,
        module_name="teacher_only",
        function_name="run_teacher_only",
        description="Person A's teacher re-run with the eval-pinned config.",
    ),
)

_SPECS_BY_CLI_NAME = {spec.cli_name: spec for spec in BASELINE_SPECS}
_SPECS_BY_METHOD = {spec.method: spec for spec in BASELINE_SPECS}
_SPECS_BY_ALIAS = _SPECS_BY_CLI_NAME | _SPECS_BY_METHOD


def baseline_names() -> tuple[str, ...]:
    """Short CLI names accepted by this package."""

    return tuple(spec.cli_name for spec in BASELINE_SPECS)


def baseline_methods() -> tuple[str, ...]:
    """Canonical output method names used under outputs/."""

    return tuple(spec.method for spec in BASELINE_SPECS)


def get_baseline_spec(name: str) -> BaselineSpec:
    """Resolve either a short CLI name or a canonical method name."""

    try:
        return _SPECS_BY_ALIAS[name]
    except KeyError as exc:
        accepted = ", ".join(sorted(_SPECS_BY_ALIAS))
        raise ValueError(f"Unknown baseline {name!r}. Expected one of: {accepted}") from exc


def get_baseline_runner(name: str) -> BaselineRunner:
    """Lazy-import and return the runner function for a baseline."""

    spec = get_baseline_spec(name)
    package_name = __package__ or __name__
    module = importlib.import_module(f"{package_name}.{spec.module_name}")
    return getattr(module, spec.function_name)


def baseline_output_paths(
    name: str,
    eval_pair_id: str,
    outputs_root: Path = OUTPUTS_ROOT,
) -> tuple[Path, Path]:
    """Return the canonical (.mp4, .json) paths for a baseline output."""

    spec = get_baseline_spec(name)
    return output_paths(spec.method, eval_pair_id, root=outputs_root)


def run_baseline(
    name: str,
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    eval_pair_id: str,
    outputs_root: Path = OUTPUTS_ROOT,
    output_path: Path | None = None,
    seed: int = 42,
    runtime=None,
) -> OutputSidecar:
    """Run one baseline and write its sidecar next to the output video."""

    spec = get_baseline_spec(name)
    if output_path is None:
        video_path, sidecar_path = baseline_output_paths(
            spec.method,
            eval_pair_id,
            outputs_root=outputs_root,
        )
    else:
        video_path = output_path
        sidecar_path = output_path.with_suffix(".json")

    video_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)

    runner = get_baseline_runner(spec.cli_name)
    sidecar = runner(
        source_video=source_video,
        reference_image=reference_image,
        prompt=prompt,
        alpha=alpha,
        output_path=video_path,
        seed=seed,
        runtime=runtime,
    )

    sidecar_path.write_text(sidecar.to_json(), encoding="utf-8")
    return sidecar


def build_parser() -> argparse.ArgumentParser:
    """Build the shared baseline CLI parser."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "baseline",
        choices=sorted(_SPECS_BY_ALIAS),
        help="Baseline to run. Short names and canonical method names are accepted.",
    )
    parser.add_argument("--source", type=Path, required=True, help="Path to source video.")
    parser.add_argument("--reference", type=Path, required=True, help="Path to reference image.")
    parser.add_argument("--prompt", type=str, default="", help="Optional text prompt.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hiddenness in [0, 1].")
    parser.add_argument("--eval-pair-id", type=str, required=True, help="Eval pair identifier.")
    parser.add_argument(
        "--outputs-root",
        type=Path,
        default=OUTPUTS_ROOT,
        help="Root for outputs/{method}/{eval_pair_id}.mp4.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override output .mp4 path; sidecar is written next to this file.",
    )
    parser.add_argument("--seed", type=int, default=42)
    add_runtime_args(parser)
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI dispatcher for baseline runners."""

    args = build_parser().parse_args(argv)
    run_baseline(
        name=args.baseline,
        source_video=args.source,
        reference_image=args.reference,
        prompt=args.prompt,
        alpha=args.alpha,
        eval_pair_id=args.eval_pair_id,
        outputs_root=args.outputs_root,
        output_path=args.output,
        seed=args.seed,
        runtime=runtime_from_args(args),
    )


__all__ = [
    "BASELINE_SPECS",
    "BaselineRunner",
    "BaselineSpec",
    "baseline_methods",
    "baseline_names",
    "baseline_output_paths",
    "build_parser",
    "get_baseline_runner",
    "get_baseline_spec",
    "main",
    "run_baseline",
]


if __name__ == "__main__":
    main()
