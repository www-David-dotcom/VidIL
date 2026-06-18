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


def encode_target_latents(pipe, frames: list[Image.Image], height: int, width: int, downscale: int = 2):
    """Encode the from-afar target (low-pass grayscale cxk frames) into Wan's normalized
    latent space, so we can inject its low-frequency band during denoising. Encoded at reduced
    resolution (the target is heavily blurred, so spatial precision is irrelevant) to avoid the
    full-res VAE encode OOMing the 40GB node; the callback upsamples the latent to match."""
    import torch
    from diffusers.pipelines.wan.pipeline_wan_vace import retrieve_latents
    th = max(16, ((height // downscale) // 16) * 16)
    tw = max(16, ((width // downscale) // 16) * 16)
    vid = pipe.video_processor.preprocess_video(frames, th, tw).to(
        device=pipe._execution_device, dtype=pipe.vae.dtype)  # [1,3,T,h,w] in [-1,1]
    with torch.no_grad():
        z = retrieve_latents(pipe.vae.encode(vid), sample_mode="argmax")
    mean = torch.tensor(pipe.vae.config.latents_mean, device=z.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    std = 1.0 / torch.tensor(pipe.vae.config.latents_std, device=z.device, dtype=torch.float32).view(1, -1, 1, 1, 1)
    z = ((z.float() - mean) * std).to(z.dtype)
    torch.cuda.empty_cache()
    return z


def make_illusion_callback(z_target, strength: float, end_frac: float, sigma: float, total_steps: int):
    """Factorized-Diffusion-style hybrid guidance: each early step, pull the latent's
    LOW-frequency band toward the target (cxk) while leaving the HIGH-frequency band (the
    dog detail from the prompt) free. Released after end_frac of steps for natural texture."""
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    k = max(3, int(sigma * 4) | 1)  # odd kernel

    def lowpass(x):  # blur over spatial dims of [B,C,T,h,w]
        b, c, t, h, w = x.shape
        xr = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        xr = TF.gaussian_blur(xr, kernel_size=[k, k], sigma=[sigma, sigma])
        return xr.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4)

    zt = z_target

    def cb(pipe, step, timestep, kwargs):
        if step >= int(end_frac * total_steps):
            return kwargs
        lat = kwargs["latents"]
        zt_l = zt.to(lat.device, lat.dtype)
        if zt_l.shape[-2:] != lat.shape[-2:] or zt_l.shape[-3] != lat.shape[-3]:
            zt_l = F.interpolate(zt_l, size=lat.shape[-3:], mode="trilinear", align_corners=False)
        # blend the latent's LOW band toward the target's low band (hybrid-image low-freq)
        lat = lat + strength * (lowpass(zt_l) - lowpass(lat))
        kwargs["latents"] = lat
        return kwargs

    return cb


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
    # Factorized-Diffusion hybrid guidance (the "hide cxk" mechanism on top of Wan)
    ap.add_argument("--illusion-dir", default=None, help="dir of from-afar target frames (low-pass grayscale cxk)")
    ap.add_argument("--illusion-strength", type=float, default=0.0, help="0=off; low-freq pull toward target")
    ap.add_argument("--illusion-end", type=float, default=0.6, help="apply for this fraction of early steps")
    ap.add_argument("--illusion-sigma", type=float, default=2.0, help="latent-space low-pass sigma")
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
    illusion = None
    if args.illusion_dir and args.illusion_strength > 0:
        import glob as _glob
        ip = sorted(_glob.glob(os.path.join(args.illusion_dir, "ctrl_*.png")))
        if args.max_frames:
            ip = ip[:args.max_frames]
        illusion = [Image.open(p).convert("RGB").resize((width, height)) for p in ip]
    print(f"[wan] {len(control)} control frames @ {width}x{height}; ref={'yes' if ref else 'no'}; "
          f"illusion={'on' if illusion else 'off'}(s={args.illusion_strength})")

    print(f"[wan] loading {MODEL_DIR} (flow_shift={args.flow_shift})")
    vae = AutoencoderKLWan.from_pretrained(MODEL_DIR, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanVACEPipeline.from_pretrained(MODEL_DIR, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=args.flow_shift)
    # model CPU offload: keep the transformer off-GPU while the VAE encodes (control + illusion
    # target), so the extra target encode doesn't OOM the 40GB node. Slower but robust.
    pipe.enable_model_cpu_offload()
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
        cb, cb_inputs = None, ["latents"]
        if illusion is not None:
            ill_chunk = illusion[start:start + N]
            if len(ill_chunk) < N:
                ill_chunk = ill_chunk + [ill_chunk[-1]] * (N - len(ill_chunk))
            z_target = encode_target_latents(pipe, ill_chunk, height, width)
            cb = make_illusion_callback(z_target, args.illusion_strength, args.illusion_end,
                                        args.illusion_sigma, args.steps)
        result = pipe(
            prompt=args.prompt, negative_prompt=args.negative,
            video=video, mask=masks, reference_images=ref,
            conditioning_scale=args.cond_scale, height=height, width=width,
            num_frames=N, num_inference_steps=args.steps, guidance_scale=args.guidance,
            generator=gen, callback_on_step_end=cb, callback_on_step_end_tensor_inputs=cb_inputs,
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
