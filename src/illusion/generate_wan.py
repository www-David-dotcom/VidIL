"""Stage 2 (.venv-wan): Wan2.1-VACE generation from the grayscale illusion control track.

STANDALONE — runs in `.venv-wan` (diffusers>=0.33). Imports nothing from src.illusion (that
venv lacks sam2). Reads control frames written by `prep_control.py`, runs `WanVACEPipeline`
with the control track as VACE's grayscale control + an optional reference image (identity
anchor), in overlapping 4k+1 chunks for long video, and writes the generated mp4.

VACE convention (diffusers docs): control `video` carries the per-frame structure; `mask`
white = "generate freely (follow control)", black = "keep these exact pixels" (used for the
chunk-overlap continuity region). `reference_images` anchors a persistent subject identity.

  .venv-wan/bin/python -m src.illusion.generate_wan --control-dir outputs/control/cxk \
      --prompt "a golden brown dog leaping on a grassy lawn, blue sky" \
      --out outputs/wan_cxk.mp4 --gpu N
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import torch
from PIL import Image

MODEL_DIR = "weights/wan-vace-1.3b"
NEG_DEFAULT = ("overexposed, static, blurred details, subtitles, worst quality, low quality, "
               "messy background, changing background, identity change, morphing, scene cut, "
               "multiple subjects, deformed, extra limbs")


def _round16(x: int) -> int:
    return max(16, (x // 16) * 16)


def load_control(control_dir: str, max_frames: int | None) -> tuple[list[Image.Image], dict]:
    meta = json.load(open(os.path.join(control_dir, "meta.json")))
    paths = sorted(glob.glob(os.path.join(control_dir, "ctrl_*.png")))
    if max_frames:
        paths = paths[:max_frames]
    frames = [Image.open(p).convert("RGB") for p in paths]
    return frames, meta


def gray_mask(size: tuple[int, int]) -> Image.Image:
    """All-white mask = generate the whole frame, guided by the control video."""
    return Image.new("L", size, 255)


def keep_mask(size: tuple[int, int]) -> Image.Image:
    """All-black mask = keep these exact pixels (chunk-overlap continuity)."""
    return Image.new("L", size, 0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Wan2.1-VACE illusion generation")
    ap.add_argument("--control-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default=NEG_DEFAULT)
    ap.add_argument("--ref", default=None, help="optional reference image (identity anchor)")
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--frames-per-chunk", type=int, default=81, help="must be 4k+1")
    ap.add_argument("--overlap", type=int, default=16, help="continuity frames between chunks")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--cond-scale", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--fps", type=float, default=16.0, help="output fps (Wan native 16)")
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import imageio
    from diffusers import AutoencoderKLWan, WanVACEPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    control, meta = load_control(args.control_dir, args.max_frames)
    W, H = control[0].size
    width = args.width or _round16(W)
    height = args.height or _round16(H)
    if (width, height) != (W, H):
        control = [im.resize((width, height), Image.BICUBIC) for im in control]
    ref = [Image.open(args.ref).convert("RGB").resize((width, height))] if args.ref else None
    print(f"[wan] {len(control)} control frames @ {width}x{height}; ref={'yes' if ref else 'no'}")

    print(f"[wan] loading {MODEL_DIR} (flow_shift={args.flow_shift})")
    vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(MODEL_DIR, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=args.flow_shift)
    pipe.to("cuda")
    pipe.vae.enable_tiling()

    N, ov = args.frames_per_chunk, args.overlap
    n = len(control)
    out_frames: list[np.ndarray] = []
    prev_tail: list[Image.Image] | None = None
    start = 0
    while start < n:
        chunk = control[start:start + N]
        if len(chunk) < N:  # pad to 4k+1 by repeating the last control frame
            chunk = chunk + [chunk[-1]] * (N - len(chunk))
        video = list(chunk)
        masks = [gray_mask((width, height))] * N
        if prev_tail is not None:  # enforce continuity: keep prev output in the overlap region
            for j in range(ov):
                video[j] = prev_tail[j]
                masks[j] = keep_mask((width, height))
        gen = torch.Generator().manual_seed(args.seed)
        result = pipe(
            prompt=args.prompt, negative_prompt=args.negative,
            video=video, mask=masks, reference_images=ref,
            conditioning_scale=args.cond_scale, height=height, width=width,
            num_frames=N, num_inference_steps=args.steps, guidance_scale=args.guidance,
            generator=gen,
        ).frames[0]
        # Wan returns float [0,1] frames (output_type='np'); convert to uint8 for PIL/imageio.
        result = [np.asarray(f) for f in result]
        result = [f if f.dtype == np.uint8 else (f * 255.0).clip(0, 255).astype(np.uint8) for f in result]
        take = result if prev_tail is None else result[ov:]
        out_frames.extend(take[: max(0, min(len(take), n - len(out_frames)))])
        prev_tail = [Image.fromarray(f) for f in result[-ov:]]
        print(f"[wan] chunk @{start}: +{len(take)} frames (total {len(out_frames)}/{n})")
        if start + N >= n:
            break
        start += N - ov

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    imageio.mimsave(args.out, out_frames[:n], fps=args.fps, quality=8, macro_block_size=8)
    json.dump({**meta, "prompt": args.prompt, "flow_shift": args.flow_shift,
               "cond_scale": args.cond_scale, "n_out": len(out_frames[:n])},
              open(os.path.splitext(args.out)[0] + ".json", "w"), indent=2)
    print(f"[wan] wrote {args.out} ({len(out_frames[:n])} frames)")


if __name__ == "__main__":
    main()
