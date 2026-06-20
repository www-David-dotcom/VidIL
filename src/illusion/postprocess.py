"""Post-processing for visual consistency and appeal.

Classical CV only (no second diffusion model). Two stages, in order:

1. **Temporal color consistency** — match every frame's palette to a single fixed
   reference (default: the clip's own temporal-mean frame) with Monge-Kantorovich
   (MKL) color transfer. A *fixed* reference removes frame-to-frame color drift/pulsing
   without flattening the palette (a per-frame reference would re-introduce flicker).
2. **Luminance deflicker** — pull each frame's mean luminance toward a rolling average
   so global brightness stops pulsing.

  .venv/bin/python -m src.illusion.postprocess --input outputs/out.mp4 \
      --output outputs/out_pp.mp4
"""
from __future__ import annotations

import argparse

import numpy as np

try:
    from color_matcher import ColorMatcher
    from color_matcher.normalizer import Normalizer
    _HAS_CM = True
except Exception:
    _HAS_CM = False


def _read(path: str) -> tuple[list[np.ndarray], float]:
    import imageio.v2 as imageio
    rdr = imageio.get_reader(path)
    fps = rdr.get_meta_data().get("fps", 24.0)
    frames = [np.asarray(im)[..., :3] for im in rdr]
    rdr.close()
    return frames, float(fps)


def _write(path: str, frames: list[np.ndarray], fps: float) -> None:
    import imageio.v2 as imageio
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    for f in frames:
        w.append_data(f.astype(np.uint8))
    w.close()


def temporal_color_consistency(frames: list[np.ndarray], reference: np.ndarray | None = None,
                               method: str = "mkl") -> list[np.ndarray]:
    """MKL color-match every frame to a fixed reference (default: temporal mean frame)."""
    if not _HAS_CM:
        print("  [postproc] color_matcher unavailable; skipping color consistency")
        return frames
    if reference is None:
        reference = np.mean(np.stack(frames).astype(np.float32), axis=0).astype(np.uint8)
    cm = ColorMatcher()
    ref01 = Normalizer(reference).type_norm()
    out = []
    for f in frames:
        src01 = Normalizer(f).type_norm()
        matched = cm.transfer(src=src01, ref=ref01, method=method)
        out.append(Normalizer(matched).uint8_norm())
    return out


def deflicker_luminance(frames: list[np.ndarray], window: int = 7) -> list[np.ndarray]:
    """Scale each frame so its mean luminance tracks a rolling average (kills pulsing)."""
    import cv2
    lum = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).mean() for f in frames], dtype=np.float32)
    n = len(frames)
    half = max(1, window // 2)
    out = []
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        target = float(lum[lo:hi].mean())
        gain = target / max(lum[i], 1e-3)
        gain = float(np.clip(gain, 0.85, 1.15))  # gentle; don't over-correct real motion
        out.append(np.clip(frames[i].astype(np.float32) * gain, 0, 255).astype(np.uint8))
    return out


def postprocess(input_path: str, output_path: str, reference_path: str | None = None,
                do_color: bool = True, do_deflicker: bool = True, method: str = "mkl") -> None:
    frames, fps = _read(input_path)
    print(f"[postproc] {len(frames)} frames @ {fps:.2f}fps")
    reference = None
    if reference_path:
        import imageio.v2 as imageio
        ref_frames = [np.asarray(im)[..., :3] for im in imageio.get_reader(reference_path)]
        reference = np.mean(np.stack(ref_frames).astype(np.float32), axis=0).astype(np.uint8)
    if do_color:
        print("[postproc] temporal color consistency (MKL) ...")
        frames = temporal_color_consistency(frames, reference, method)
    if do_deflicker:
        print("[postproc] luminance deflicker ...")
        frames = deflicker_luminance(frames)
    _write(output_path, frames, fps)
    print(f"[postproc] wrote {output_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Illusion video post-processing")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--reference", default=None, help="optional reference video for palette")
    ap.add_argument("--color", action="store_true",
                    help="also apply MKL color consistency (off by default: it can wash the subject)")
    ap.add_argument("--no-deflicker", action="store_true")
    args = ap.parse_args()
    postprocess(args.input, args.output, args.reference,
                do_color=args.color, do_deflicker=not args.no_deflicker)


if __name__ == "__main__":
    main()
