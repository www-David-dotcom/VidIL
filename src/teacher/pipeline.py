"""End-to-end teacher pipeline.

Owned by: Person A.
See WORKLOAD.md §3.1 steps 4-5, 8.

Workflow:
    1. Build S(x_t) for the source video (src.structure.build_structure_stack).
    2. Estimate flow between consecutive frames (src.flow.estimate_flow).
    3. Choose keyframes (src.teacher.keyframe.select_keyframe_indices).
    4. Run PTDiffusion on each keyframe with shared seed.
    5. Warp keyframes to intermediates along the flow and refine them.
    6. Encode the (T, 3, H, W) result as an .mp4 and write its sidecar.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
import yaml

from ..contracts import METHOD_TEACHER, OutputSidecar
from ..flow import estimate_flow, softmax_splat_warp
from ..io_util import read_image, read_video_frames, write_video_frames
from ..structure import build_structure_stack
from .keyframe import select_keyframe_indices
from .ptdiffusion import PTDiffusionGenerator
from .refine import refine_intermediate

DEFAULT_CONFIG = Path("configs/teacher.yaml")


def _load_config(config_path: Path | None) -> dict:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG
    with open(path) as f:
        return yaml.safe_load(f)


def _nearest_preceding_keyframe(t: int, keyframes: list[int]) -> int:
    """Largest keyframe index <= t. ``keyframes`` always contains 0."""
    return max(k for k in keyframes if k <= t)


def _warp_forward(image: torch.Tensor, flow: torch.Tensor, src: int, dst: int) -> torch.Tensor:
    """Warp ``image`` (3,H,W) from frame ``src`` forward to ``dst`` (src <= dst)."""
    for i in range(src, dst):
        image = softmax_splat_warp(image, flow[i])
    return image


def run_teacher(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    config_path: Path | None = None,
    max_frames: int | None = None,
) -> OutputSidecar:
    """Run the teacher pipeline on one (source, reference) pair.

    Writes ``output_path`` (mp4) and its ``.json`` sidecar; returns the sidecar.
    """
    cfg = _load_config(config_path)
    resolution = int(cfg["generation"]["resolution"])
    fps = int(cfg["generation"]["fps"])
    base_interval = int(cfg["temporal"]["keyframe_interval"])
    refine_strength = float(cfg["temporal"]["refine_strength"])
    flow_model = str(cfg.get("temporal", {}).get("flow_model", "raft_large"))
    flow_batch_size = int(cfg.get("temporal", {}).get("flow_batch_size", 16))
    depth_batch_size = int(cfg.get("structure", {}).get("depth_batch_size", 8))
    device = str(cfg.get("device", "cuda"))
    config_max_frames = cfg.get("teacher", {}).get("max_frames")
    if max_frames is None and config_max_frames is not None:
        max_frames = int(config_max_frames)

    started = time.time()

    structure = build_structure_stack(
        source_video,
        resolution=resolution,
        device=device,
        max_frames=max_frames,
        depth_batch_size=depth_batch_size,
    )  # (T, 5, H, W)
    frames = read_video_frames(source_video, resolution)
    if max_frames is not None:
        frames = frames[:max_frames].contiguous()
    flow = estimate_flow(frames, model=flow_model, device=device, batch_size=flow_batch_size)  # (T-1, 2, H, W)
    keyframes = select_keyframe_indices(flow, base_interval)
    reference = read_image(reference_image)

    generator = PTDiffusionGenerator(config_path)
    n_frames = structure.shape[0]
    out_frames: list[torch.Tensor | None] = [None] * n_frames

    for k in keyframes:
        out_frames[k] = generator.generate(reference, prompt, structure[k], alpha)

    for t in range(n_frames):
        if out_frames[t] is not None:
            continue
        k = _nearest_preceding_keyframe(t, keyframes)
        warped = _warp_forward(out_frames[k], flow, k, t)
        out_frames[t] = refine_intermediate(
            warped, structure[t], reference, prompt, strength=refine_strength, seed=seed
        )

    video = torch.stack(out_frames, dim=0)  # (T, 3, H, W)
    output_path = Path(output_path)
    write_video_frames(video, output_path, fps=fps)

    sidecar = OutputSidecar(
        eval_pair_id=output_path.stem,
        method=METHOD_TEACHER,
        alpha=float(alpha),
        source_video_path=str(source_video),
        reference_image_path=str(reference_image),
        prompt=prompt,
        seed=seed,
        n_frames=n_frames,
        fps=fps,
        resolution=resolution,
        elapsed_seconds=time.time() - started,
    )
    output_path.with_suffix(".json").write_text(sidecar.to_json())
    return sidecar
