"""Ablation grid runner, Person C.

See WORKLOAD.md section 3.3 step 4.

For each (method x ablation_axis x eval_pair), compute all 6 metrics and
write `outputs/metrics/{method}/{ablation_axis}/{eval_pair_id}.json`.

CLI:
    python -m src.eval.run_grid --config configs/eval.yaml
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any

import yaml

from ..contracts import REPO_ROOT, OutputSidecar, output_paths
from .metrics import clip_i_ref, dinov2_ref, edge_ssim, pose_mse, silhouette_iou, warp_error

METRIC_FNS = {
    "pose_mse": pose_mse,
    "silhouette_iou": silhouette_iou,
    "edge_ssim": edge_ssim,
    "clip_i_ref": clip_i_ref,
    "dinov2_ref": dinov2_ref,
    "warp_error": warp_error,
}


def run_grid(config_path: Path, methods: list[str] | None = None) -> None:
    """Run the configured ablation grid and write one JSON file per cell."""
    config_path = config_path.resolve()
    cfg = _load_yaml(config_path)
    repo_root = REPO_ROOT
    outputs_dir = _resolve_path(cfg.get("outputs_dir", "outputs"), repo_root)
    metrics_dir = _resolve_path(cfg.get("metrics_dir", "outputs/metrics"), repo_root)
    eval_pairs = _load_eval_pairs(_resolve_path(cfg["eval_pairs"], repo_root))
    selected_methods = methods or list(cfg.get("methods", []))
    ablations = cfg.get("ablations", {})

    for method in selected_methods:
        for axis_name, axis_values in ablations.items():
            for axis_value in axis_values:
                axis_label = _axis_label(axis_name, axis_value)
                for pair in eval_pairs:
                    pair_id = pair["id"]
                    output_video, sidecar_path = _find_output_video(
                        outputs_dir=outputs_dir,
                        method=method,
                        eval_pair_id=pair_id,
                        axis_name=axis_name,
                        axis_value=axis_value,
                    )
                    if output_video is None:
                        continue

                    source_video = _resolve_path(pair["source_video"], repo_root)
                    reference_image = _resolve_path(pair["reference"], repo_root)
                    payload = {
                        "method": method,
                        "eval_pair_id": pair_id,
                        "axis": axis_name,
                        "axis_value": axis_value,
                        "axis_label": axis_label,
                        "source_video": str(source_video),
                        "reference_image": str(reference_image),
                        "output_video": str(output_video),
                        "sidecar": _load_sidecar_payload(sidecar_path),
                        "metrics": _compute_all_metrics(output_video, source_video, reference_image),
                    }
                    metrics_path = metrics_dir / method / axis_label / f"{pair_id}.json"
                    metrics_path.parent.mkdir(parents=True, exist_ok=True)
                    metrics_path.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8",
                    )


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Eval config not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Eval config must be a YAML mapping: {path}")
    return payload


def _load_eval_pairs(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Eval pairs file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    pairs = payload.get("pairs", [])
    if not isinstance(pairs, list):
        raise ValueError(f"Eval pairs JSON must contain a list at key 'pairs': {path}")
    return pairs


def _resolve_path(path_value: str | Path, repo_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else repo_root / path


def _compute_all_metrics(output_video: Path, source_video: Path, reference_image: Path) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for name, fn in METRIC_FNS.items():
        try:
            result = fn(output_video, source_video, reference_image)
            metrics[name] = asdict(result)
        except Exception as exc:  # keep long grid runs inspectable even when one model is missing
            metrics[name] = {
                "value": None,
                "per_frame": [],
                "sub_metric": name,
                "notes": "",
                "error": f"{type(exc).__name__}: {exc}",
            }
    return metrics


def _find_output_video(
    outputs_dir: Path,
    method: str,
    eval_pair_id: str,
    axis_name: str,
    axis_value: Any,
) -> tuple[Path | None, Path | None]:
    value_slug = _value_slug(axis_value)
    candidates = [
        outputs_dir / method / axis_name / value_slug / f"{eval_pair_id}.mp4",
        outputs_dir / method / f"{axis_name}={value_slug}" / f"{eval_pair_id}.mp4",
        outputs_dir / method / f"{eval_pair_id}_{axis_name}_{value_slug}.mp4",
        outputs_dir / method / f"{eval_pair_id}-{axis_name}-{value_slug}.mp4",
    ]
    canonical_video, canonical_sidecar = output_paths(method, eval_pair_id, root=outputs_dir)
    candidates.append(canonical_video)

    for candidate in candidates:
        if not candidate.exists():
            continue
        sidecar_path = candidate.with_suffix(".json")
        if candidate == canonical_video and sidecar_path.exists():
            if not _sidecar_matches(sidecar_path, axis_name, axis_value):
                continue
        return candidate, sidecar_path if sidecar_path.exists() else canonical_sidecar
    return None, None


def _sidecar_matches(sidecar_path: Path, axis_name: str, axis_value: Any) -> bool:
    try:
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return True

    ablation_axis = str(payload.get("ablation_axis", "")).strip()
    if ablation_axis:
        return ablation_axis in {
            _axis_label(axis_name, axis_value),
            f"{axis_name}={axis_value}",
            str(axis_value),
        }

    if axis_name == "alpha" and "alpha" in payload:
        try:
            return abs(float(payload["alpha"]) - float(axis_value)) < 1e-6
        except (TypeError, ValueError):
            return True
    return True


def _load_sidecar_payload(sidecar_path: Path | None) -> dict[str, Any] | None:
    if sidecar_path is None or not sidecar_path.exists():
        return None
    text = sidecar_path.read_text(encoding="utf-8")
    try:
        return asdict(OutputSidecar.from_json(text))
    except Exception:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}


def _axis_label(axis_name: str, axis_value: Any) -> str:
    return f"{axis_name}={_value_slug(axis_value)}"


def _value_slug(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        raw = "+".join(str(item) for item in value)
    else:
        raw = f"{value:g}" if isinstance(value, float) else str(value)
    slug = re.sub(r"[^A-Za-z0-9_.+-]+", "-", raw).strip("-")
    return slug or "value"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/eval.yaml"))
    p.add_argument("--methods", nargs="*", default=None,
                   help="Subset of methods to evaluate; default = all in config.")
    args = p.parse_args()
    run_grid(args.config, args.methods)


if __name__ == "__main__":
    main()
