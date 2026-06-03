"""Shared video / image IO and device resolution — Person A.

Frame tensors throughout Person A's modules use one convention:
``(T, 3, H, W)`` float32 RGB in ``[0, 1]``. This module is the single place
that decodes and encodes media and resolves the runtime device, so the
extractors do not each re-implement it.

Heavy decoders are imported lazily inside the functions so the module imports
cleanly in a minimal environment.
"""

from __future__ import annotations

from pathlib import Path

import torch


def resolve_device(device: str | torch.device = "cuda") -> torch.device:
    """Resolve a device, falling back to CPU when CUDA is unavailable.

    Module APIs default to ``device="cuda"`` to match the cluster config; on a
    machine without a GPU this transparently returns CPU.
    """
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


def read_video_frames(video_path: str | Path, resolution: int | None = None) -> torch.Tensor:
    """Decode a video to a ``(T, 3, H, W)`` float32 RGB tensor in ``[0, 1]``.

    Args:
        video_path: path to a video file.
        resolution: if given, every frame is resized to ``(resolution, resolution)``.
    """
    import imageio.v2 as imageio
    import numpy as np

    reader = imageio.get_reader(str(video_path))
    try:
        arr = np.stack([frame for frame in reader])
    finally:
        reader.close()

    if arr.ndim == 3:  # grayscale (T, H, W)
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:  # drop alpha
        arr = arr[..., :3]

    frames = torch.from_numpy(arr).float().div_(255.0).permute(0, 3, 1, 2).contiguous()
    if resolution is not None:
        frames = torch.nn.functional.interpolate(
            frames, size=(resolution, resolution), mode="bilinear", align_corners=False
        )
    return frames.clamp_(0.0, 1.0)


def read_image(image_path: str | Path, size: int | None = None) -> torch.Tensor:
    """Decode an image to a ``(3, H, W)`` float32 RGB tensor in ``[0, 1]``."""
    import imageio.v2 as imageio
    import numpy as np

    arr = imageio.imread(str(image_path))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]

    img = torch.from_numpy(arr).float().div_(255.0).permute(2, 0, 1).contiguous()
    if size is not None:
        img = torch.nn.functional.interpolate(
            img.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
        ).squeeze(0)
    return img.clamp_(0.0, 1.0)


def write_video_frames(frames: torch.Tensor, path: str | Path, fps: int = 24) -> Path:
    """Encode ``(T, 3, H, W)`` float32 frames in ``[0, 1]`` to an H.264 mp4."""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (
        (frames.detach().clamp(0.0, 1.0) * 255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
    writer = imageio.get_writer(
        str(path),
        fps=fps,
        codec="libx264",
        macro_block_size=16,
        output_params=["-pix_fmt", "yuv420p"],
    )
    try:
        for frame in arr:
            writer.append_data(frame)
    finally:
        writer.close()
    return path
