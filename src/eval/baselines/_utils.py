"""Shared runtime, I/O, and orchestration helpers for baseline models."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from ...contracts import WEIGHTS_ROOT, OutputSidecar

DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, deformed, extra limbs, bad anatomy, "
    "watermark, text, logo, jpeg artifacts"
)


@dataclass(frozen=True)
class BaselineRuntimeConfig:
    """Runtime knobs shared by all baseline CLIs."""

    device: str = "auto"
    dtype: str = "auto"
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    frame_limit: int | None = None
    anyv2v_root: Path | None = None
    weights_dir: Path = WEIGHTS_ROOT


Runner = Callable[..., OutputSidecar]


def clamp_alpha(alpha: float) -> float:
    return float(max(0.0, min(1.0, alpha)))


def runtime_from_args(args: argparse.Namespace) -> BaselineRuntimeConfig:
    return BaselineRuntimeConfig(
        device=args.device,
        dtype=args.dtype,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        negative_prompt=args.negative_prompt,
        frame_limit=args.frame_limit,
        anyv2v_root=args.anyv2v_root,
        weights_dir=args.weights_dir,
    )


def resolve_device(device: str) -> str:
    """Resolve auto/cuda/cpu and fail clearly when CUDA was requested."""

    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false.")
    if device not in {"cuda", "cpu"}:
        raise ValueError(f"Unsupported device {device!r}; expected auto, cuda, or cpu.")
    return device


def resolve_torch_dtype(dtype: str, device: str):
    """Resolve fp16/fp32/auto into a torch dtype."""

    import torch

    if dtype == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    if dtype == "fp16":
        if device == "cpu":
            raise RuntimeError("fp16 on CPU is not supported for these baselines; use --dtype fp32.")
        return torch.float16
    if dtype == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype {dtype!r}; expected auto, fp16, or fp32.")


def torch_generator(seed: int, device: str):
    import torch

    generator_device = "cuda" if device == "cuda" else "cpu"
    return torch.Generator(device=generator_device).manual_seed(seed)


def model_path_or_id(weights_dir: Path, relative_dir: str, model_id: str) -> str:
    """Use a local downloaded model if present; otherwise return HF model id."""

    local = weights_dir / relative_dir
    return str(local) if local.exists() else model_id


def require_file(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def read_video_frames(
    source_video: Path,
    frame_limit: int | None = None,
    resize_to: tuple[int, int] | None = None,
) -> tuple[list[Image.Image], int]:
    """Read RGB frames from a real video. Missing or empty inputs are errors."""

    require_file(source_video, "source video")
    reader = imageio.get_reader(str(source_video))
    meta = reader.get_meta_data()
    fps = round(float(meta.get("fps", 24))) or 24
    frames: list[Image.Image] = []
    for index, frame in enumerate(reader):
        if frame_limit is not None and index >= frame_limit:
            break
        image = _array_to_pil_rgb(frame)
        if resize_to is not None:
            image = image.resize(resize_to, Image.Resampling.LANCZOS)
        frames.append(image)
    reader.close()
    if not frames:
        raise ValueError(f"No frames could be read from {source_video}")
    return frames, fps


def read_reference_image(reference_image: Path, size: tuple[int, int]) -> Image.Image:
    require_file(reference_image, "reference image")
    return Image.open(reference_image).convert("RGB").resize(size, Image.Resampling.LANCZOS)


def write_mp4(output_path: Path, frames: list[Image.Image] | list[np.ndarray], fps: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = [np.asarray(frame.convert("RGB") if isinstance(frame, Image.Image) else frame) for frame in frames]
    imageio.mimwrite(str(output_path), arrays, fps=fps, quality=8, macro_block_size=1)


def write_sidecar(
    method: str,
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int,
    n_frames: int,
    fps: int,
    resolution: int,
    elapsed_seconds: float,
    runtime: BaselineRuntimeConfig,
    model_info: dict[str, object],
    notes: str = "",
) -> OutputSidecar:
    """Create and write the output sidecar JSON next to the mp4."""

    notes_payload = {
        "notes": notes,
        "runtime": {
            "device": runtime.device,
            "dtype": runtime.dtype,
            "num_inference_steps": runtime.num_inference_steps,
            "guidance_scale": runtime.guidance_scale,
            "frame_limit": runtime.frame_limit,
        },
        "models": model_info,
    }
    sidecar = OutputSidecar(
        eval_pair_id=output_path.stem,
        method=method,
        alpha=clamp_alpha(alpha),
        source_video_path=str(source_video),
        reference_image_path=str(reference_image),
        prompt=prompt,
        seed=seed,
        n_frames=n_frames,
        fps=fps,
        resolution=resolution,
        elapsed_seconds=elapsed_seconds,
        notes=json.dumps(notes_payload, ensure_ascii=False),
    )
    output_path.with_suffix(".json").write_text(sidecar.to_json(), encoding="utf-8")
    return sidecar


def run_with_timing(fn: Callable[[], list[Image.Image]]) -> tuple[list[Image.Image], float]:
    start = time.perf_counter()
    frames = fn()
    return frames, time.perf_counter() - start


def build_single_baseline_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, required=True, help="Path to source video.")
    parser.add_argument("--reference", type=Path, required=True, help="Path to reference image.")
    parser.add_argument("--prompt", type=str, default="", help="Optional text prompt.")
    parser.add_argument("--alpha", type=float, default=0.5, help="Hiddenness/style strength in [0, 1].")
    parser.add_argument("--output", type=Path, required=True, help="Output .mp4 path.")
    parser.add_argument("--seed", type=int, default=42)
    add_runtime_args(parser)
    return parser


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--dtype", choices=["auto", "fp16", "fp32"], default="auto")
    parser.add_argument("--num-inference-steps", type=int, default=30)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--negative-prompt", type=str, default=DEFAULT_NEGATIVE_PROMPT)
    parser.add_argument("--frame-limit", type=int, default=None)
    parser.add_argument("--anyv2v-root", type=Path, default=None)
    parser.add_argument("--weights-dir", type=Path, default=WEIGHTS_ROOT)


def run_single_baseline_cli(
    runner: Runner,
    description: str,
    argv: list[str] | None = None,
) -> None:
    args = build_single_baseline_parser(description).parse_args(argv)
    sidecar = runner(
        source_video=args.source,
        reference_image=args.reference,
        prompt=args.prompt,
        alpha=args.alpha,
        output_path=args.output,
        seed=args.seed,
        runtime=runtime_from_args(args),
    )
    print(sidecar.to_json())


def resolve_anyv2v_root(root: Path | None) -> Path:
    candidate = root or os.environ.get("ANYV2V_ROOT")
    if candidate is None:
        raise FileNotFoundError(
            "AnyV2V root is required. Set ANYV2V_ROOT or pass --anyv2v-root "
            "pointing to the official TIGER-AI-Lab/AnyV2V checkout."
        )
    anyv2v_root = Path(candidate).resolve()
    scripts_dir = anyv2v_root / "i2vgen-xl" / "scripts"
    for script_name in ("run_group_ddim_inversion.py", "run_group_pnp_edit.py"):
        require_file(scripts_dir / script_name, f"AnyV2V script {script_name}")
    return anyv2v_root


@contextmanager
def temporary_json(path: Path, payload: object) -> Iterator[None]:
    """Temporarily replace an external repo config and restore it afterwards."""

    original = path.read_text(encoding="utf-8") if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        yield
    finally:
        if original is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(original, encoding="utf-8")


def run_checked(command: list[str], cwd: Path) -> None:
    completed = subprocess.run(command, cwd=cwd, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed with exit code {completed.returncode}: {' '.join(command)}"
        )


def copy_video_for_anyv2v(source_video: Path, anyv2v_root: Path, video_name: str) -> Path:
    demo_dir = anyv2v_root / "i2vgen-xl" / "demo"
    demo_dir.mkdir(parents=True, exist_ok=True)
    target = demo_dir / f"{video_name}.mp4"
    shutil.copy2(source_video, target)
    return target


def newest_mp4(root: Path) -> Path:
    candidates = list(root.rglob("*.mp4"))
    if not candidates:
        raise FileNotFoundError(f"No AnyV2V mp4 output was found under {root}")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _array_to_pil_rgb(frame: np.ndarray) -> Image.Image:
    arr = np.asarray(frame)
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")
