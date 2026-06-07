from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from src.eval import run_grid
from src.eval.metrics import edge_ssim, pose_mse, silhouette_iou, warp_error
from src.eval.metrics.structure import MetricResult


def _write_synthetic_video(path: Path, x_offset: int) -> None:
    frames = []
    for i in range(4):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[18:42, x_offset + i : x_offset + 24 + i] = [255, 255, 255]
        frames.append(frame)
    imageio.mimwrite(path, frames, fps=4, macro_block_size=1)


def test_lightweight_metrics_on_synthetic_video(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    reference = tmp_path / "reference.jpg"
    _write_synthetic_video(source, x_offset=14)
    _write_synthetic_video(output, x_offset=16)
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(reference)

    for metric_fn in (silhouette_iou, edge_ssim, warp_error, pose_mse):
        result = metric_fn(output, source, reference)
        assert isinstance(result.value, float)
        assert result.sub_metric

    assert len(warp_error(output, source, reference).per_frame) == 3


def test_pose_mse_falls_back_when_mediapipe_solutions_are_unavailable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    source = tmp_path / "source.mp4"
    output = tmp_path / "output.mp4"
    reference = tmp_path / "reference.jpg"
    _write_synthetic_video(source, x_offset=14)
    _write_synthetic_video(output, x_offset=16)
    Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8)).save(reference)

    import sys

    monkeypatch.setitem(sys.modules, "mediapipe", SimpleNamespace())

    result = pose_mse(output, source, reference)

    assert result.sub_metric == "silhouette_centroid_mse"
    assert "pose and face detections were unavailable" in result.notes


def test_run_grid_writes_metric_payload(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "eval.yaml"
    eval_pairs_path = tmp_path / "eval_pairs.json"
    outputs_dir = tmp_path / "outputs"
    metrics_dir = tmp_path / "metrics"
    output_video = outputs_dir / "teacher" / "alpha" / "0.5" / "pair1.mp4"
    output_video.parent.mkdir(parents=True)
    output_video.write_bytes(b"placeholder")

    eval_pairs_path.write_text(
        json.dumps(
            {
                "pairs": [
                    {
                        "id": "pair1",
                        "source_video": "data/source.mp4",
                        "reference": "data/reference.jpg",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    config_path.write_text(
        "\n".join(
                [
                    f'eval_pairs: "{eval_pairs_path.as_posix()}"',
                    'methods: ["teacher"]',
                    "ablations:",
                    "  alpha: [0.5]",
                    f'outputs_dir: "{outputs_dir.as_posix()}"',
                    f'metrics_dir: "{metrics_dir.as_posix()}"',
                ]
            ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        run_grid,
        "METRIC_FNS",
        {
            "dummy": lambda output, source, reference: MetricResult(
                value=1.0,
                per_frame=[1.0],
                sub_metric="dummy",
            )
        },
    )

    run_grid.run_grid(config_path)

    metrics_path = metrics_dir / "teacher" / "alpha=0.5" / "pair1.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert payload["method"] == "teacher"
    assert payload["axis_label"] == "alpha=0.5"
    assert payload["metrics"]["dummy"] == asdict(MetricResult(1.0, [1.0], "dummy"))
