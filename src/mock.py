"""Mock generators for the three contracts in src.contracts.

Every person uses these as placeholders while their upstream contract is
still being implemented. The shapes and dtypes match Contract 1 / 2 / 3
exactly, so a downstream module that works on a mock will also work on the
real artifact.

Example:
    from src.mock import mock_structure
    s = mock_structure(T=16)  # (16, 5, 512, 512) float32 in [0,1]
"""

from __future__ import annotations

from pathlib import Path

import torch

from .contracts import (
    N_STRUCTURE_CHANNELS,
    TRIPLET_FRAMES,
    TRIPLET_REFERENCE_SIZE,
    TRIPLET_TARGET_SIZE,
    OutputSidecar,
    TripletSample,
)


def mock_structure(
    T: int = 16,
    H: int = 512,
    W: int = 512,
    seed: int | None = 0,
) -> torch.Tensor:
    """Mock structure stack — Contract 1.

    Returns a (T, 5, H, W) float32 tensor in [0, 1].
    """
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.rand(T, N_STRUCTURE_CHANNELS, H, W, generator=g)


def mock_reference_image(seed: int | None = 0) -> torch.Tensor:
    """Mock reference image — (3, 1024, 1024) float32 in [0, 1]."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.rand(3, TRIPLET_REFERENCE_SIZE, TRIPLET_REFERENCE_SIZE, generator=g)


def mock_target_video(seed: int | None = 0) -> torch.Tensor:
    """Mock teacher target video — (16, 3, 512, 512) float32 in [0, 1]."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.rand(
        TRIPLET_FRAMES, 3, TRIPLET_TARGET_SIZE, TRIPLET_TARGET_SIZE, generator=g
    )


def mock_triplet(clip_id: str = "mock_0000", seed: int = 0) -> TripletSample:
    """A complete training triplet — Contract 2."""
    return TripletSample(
        clip_id=clip_id,
        structure=mock_structure(seed=seed),
        reference=mock_reference_image(seed=seed + 1),
        alpha=0.5,
        target=mock_target_video(seed=seed + 2),
    )


def mock_output_video(
    n_frames: int = 120,
    H: int = 512,
    W: int = 512,
    seed: int | None = 0,
) -> torch.Tensor:
    """A mock output video as a (T, 3, H, W) float32 tensor in [0, 1]."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    return torch.rand(n_frames, 3, H, W, generator=g)


def mock_sidecar(
    eval_pair_id: str = "mock_pair",
    method: str = "mock_method",
    alpha: float = 0.5,
) -> OutputSidecar:
    """A complete sidecar — Contract 3."""
    return OutputSidecar(
        eval_pair_id=eval_pair_id,
        method=method,
        alpha=alpha,
        source_video_path="data/source_videos/demo/cxk_basketball.mp4",
        reference_image_path="data/references/dalmatian.jpg",
        prompt="mock prompt",
        seed=42,
        n_frames=120,
        fps=24,
        resolution=512,
        elapsed_seconds=0.0,
        notes="mock",
    )


def write_mock_outputs(
    method: str,
    eval_pair_id: str,
    out_root: Path,
    n_frames: int = 120,
) -> tuple[Path, Path]:
    """Write a mock (video.mp4, sidecar.json) pair to disk for testing.

    The video is written as a tiny placeholder file — replace with real
    video encoding once src.teacher / src.student are implemented.
    """
    from .contracts import output_paths

    video_path, sidecar_path = output_paths(method, eval_pair_id, root=out_root)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"")  # placeholder; replace with imageio writer
    sidecar = mock_sidecar(eval_pair_id=eval_pair_id, method=method)
    sidecar.n_frames = n_frames
    sidecar_path.write_text(sidecar.to_json())
    return video_path, sidecar_path
