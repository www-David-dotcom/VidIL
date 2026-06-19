"""Stage 2b (.venv-wan): Wan video-to-video to clean + cohere the QR-Monster illusion.

SDEdit-style: take the proven QR-Monster illusion frames as the starting content, add partial
noise (``--strength``), and let Wan lightly denoise — preserving the hidden cxk + the black/white
dog while improving render quality and enforcing temporal coherence (one identity, smooth scene).
Low strength = stay close to the illusion; higher = more Wan reinvention (cleaner but the illusion
can fade). Standalone (.venv-wan), no src.illusion imports.

  .venv-wan/bin/python src/illusion/generate_wan_v2v.py --frames-dir outputs/control/qrm_color \
      --prompt "a black and white dog ..." --strength 0.3 --out outputs/v2v.mp4 --gpu N
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image

MODEL_DIR = "weights/wan-vace-1.3b"
NEG_DEFAULT = ("overexposed, static, blurred details, worst quality, low quality, jpeg artifacts, "
               "ugly, deformed, extra limbs, messy background, changing background, scene cut, "
               "multiple subjects, glitch, noise, psychedelic")


def _round16(x: int) -> int:
    return max(16, (x // 16) * 16)


def main() -> None:
    ap = argparse.ArgumentParser(description="Wan V2V cleanup/coherence of the illusion")
    ap.add_argument("--frames-dir", required=True, help="dir of color illusion frames (ctrl_*.png)")
    ap.add_argument("--base-dir", default="weights/wan-t2v-1.3b", help="base Wan T2V (transformer)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--negative", default=NEG_DEFAULT)
    ap.add_argument("--strength", type=float, default=0.3, help="V2V denoise strength (0=keep,1=remake)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--flow-shift", type=float, default=3.0)
    ap.add_argument("--chunk", type=int, default=81, help="frames per chunk (4k+1)")
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--fps", type=float, default=16.0)
    args = ap.parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import imageio
    from diffusers import AutoencoderKLWan, WanTransformer3DModel, WanVideoToVideoPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler

    base_dir = args.base_dir

    paths = sorted(glob.glob(os.path.join(args.frames_dir, "ctrl_*.png")))
    if args.max_frames:
        paths = paths[: args.max_frames]
    frames = [Image.open(p).convert("RGB") for p in paths]
    W, H = frames[0].size
    width, height = _round16(W), _round16(H)
    if (width, height) != (W, H):
        frames = [f.resize((width, height), Image.BICUBIC) for f in frames]
    print(f"[v2v] {len(frames)} frames @ {width}x{height}; strength={args.strength}")

    # V2V needs the BASE T2V transformer (the VACE transformer requires control inputs); reuse
    # the VACE VAE + text encoder + tokenizer + scheduler from MODEL_DIR.
    vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float32)
    transformer = WanTransformer3DModel.from_pretrained(base_dir, subfolder="transformer",
                                                        torch_dtype=torch.bfloat16)
    pipe = WanVideoToVideoPipeline.from_pretrained(MODEL_DIR, vae=vae, transformer=transformer,
                                                   torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=args.flow_shift)
    pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()

    out_frames: list[np.ndarray] = []
    n = len(frames)
    start = 0
    while start < n:
        chunk = frames[start:start + args.chunk]
        # pad to a 4k+1 length
        m = len(chunk)
        valid = ((m - 1) // 4) * 4 + 1
        chunk = chunk[:valid] if valid >= 1 else chunk
        gen = torch.Generator().manual_seed(args.seed)
        result = pipe(
            video=chunk, prompt=args.prompt, negative_prompt=args.negative,
            strength=args.strength, num_inference_steps=args.steps, guidance_scale=args.guidance,
            height=height, width=width, generator=gen,
        ).frames[0]
        result = [f if np.asarray(f).dtype == np.uint8 else (np.asarray(f) * 255).clip(0, 255).astype(np.uint8)
                  for f in result]
        out_frames.extend(np.asarray(f) for f in result)
        print(f"[v2v] chunk @{start}: +{len(result)} (total {len(out_frames)}/{n})")
        start += valid

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    imageio.mimsave(args.out, out_frames, fps=args.fps, quality=8, macro_block_size=8)
    print(f"[v2v] wrote {args.out} ({len(out_frames)} frames)")


if __name__ == "__main__":
    main()
