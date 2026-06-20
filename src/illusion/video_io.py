"""Video decode/encode with source fps & resolution preservation.

The diffusion generator runs on a reduced *working grid* (lower fps, capped
resolution) chosen for compute. The source video's true length, fps and
resolution are recorded on read and restored on write by temporal + spatial
resampling, so the output file carries the same metaparameters as the input.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import imageio.v2 as imageio
import numpy as np


@dataclass
class SourceMeta:
    """Metaparameters of the source video, needed to restore output geometry."""

    fps: float
    width: int
    height: int
    n_frames: int

    @property
    def duration(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


@dataclass
class WorkingClip:
    """Frames sampled onto the working grid plus the source meta to restore."""

    frames: list[np.ndarray]  # RGB uint8, working resolution
    working_fps: float
    source: SourceMeta

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.frames[0].shape[:2]
        return w, h


def _round_to_multiple(x: int, m: int = 8) -> int:
    return max(m, round(x / m) * m)


def _fit_long_side(w: int, h: int, long_side: int) -> tuple[int, int]:
    """Scale so the longer side == long_side, both dims rounded to a multiple of 8."""
    scale = long_side / max(w, h)
    return _round_to_multiple(round(w * scale)), _round_to_multiple(round(h * scale))


def read_source(path: str, working_fps: float, working_long_side: int) -> WorkingClip:
    """Decode a video and downsample it onto the working grid.

    Frames are temporally subsampled toward ``working_fps`` and spatially resized
    so the long side equals ``working_long_side`` (each dim a multiple of 8).
    """
    reader = imageio.get_reader(path)
    meta = reader.get_meta_data()
    src_fps = float(meta.get("fps", 30.0))

    raw: list[np.ndarray] = []
    for frame in reader:
        raw.append(np.asarray(frame)[..., :3])  # drop alpha if present
    reader.close()
    if not raw:
        raise ValueError(f"No frames decoded from {path}")

    src_h, src_w = raw[0].shape[:2]
    source = SourceMeta(fps=src_fps, width=src_w, height=src_h, n_frames=len(raw))

    stride = max(1, round(src_fps / working_fps))
    idxs = list(range(0, len(raw), stride))
    working_fps_actual = src_fps / stride

    out_w, out_h = _fit_long_side(src_w, src_h, working_long_side)
    frames = [cv2.resize(raw[i], (out_w, out_h), interpolation=cv2.INTER_AREA) for i in idxs]

    return WorkingClip(frames=frames, working_fps=working_fps_actual, source=source)


def restore_to_source(frames: list[np.ndarray], clip: WorkingClip) -> list[np.ndarray]:
    """Resample generated working-grid frames back to source fps, length and resolution."""
    src = clip.source
    n_work = len(frames)
    resized = [
        cv2.resize(f, (src.width, src.height), interpolation=cv2.INTER_LANCZOS4) for f in frames
    ]
    out: list[np.ndarray] = []
    for j in range(src.n_frames):
        t = j / src.fps
        k = min(n_work - 1, round(t * clip.working_fps))
        out.append(resized[k])
    return out


def write_video(path: str, frames: list[np.ndarray], fps: float, quality: int = 8) -> None:
    """Encode RGB uint8 frames to an mp4 at the given fps."""
    writer = imageio.get_writer(
        path, fps=fps, codec="libx264", quality=quality, macro_block_size=8
    )
    for f in frames:
        writer.append_data(np.ascontiguousarray(f.astype(np.uint8)))
    writer.close()
