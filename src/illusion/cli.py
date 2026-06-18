"""CLI: source video + prompt + temperature -> hidden-motion illusion video.

    python -m src.illusion.cli --source demo/cxk_basketball.mp4 \
        --prompt "a dog is jumping and playing in a scene" --temperature 0.6

Pipeline: read onto working grid -> S (SAM 2 silhouettes) -> G (AnimateDiff-
ControlNet) -> restore source fps/length/resolution -> write mp4 (+ json sidecar).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from dataclasses import asdict

import yaml

from .depth import extract_depth_control
from .generate import GenConfig, IllusionGenerator, tau_to_knobs
from .prompt_engineering import enhance_prompt, motion_from_masks
from .silhouette import SilhouetteParams, propagate_masks, render_control
from .video_io import read_source, restore_to_source, write_video

DEFAULT_NEGATIVE = (
    "low quality, worst quality, blurry, deformed, distorted, watermark, text, ugly, "
    "changing background, inconsistent background, flickering, jitter, morphing, "
    "scene cut, montage, collage, multiple scenes"
)


def _pick_free_gpu(min_free_mb: int = 12000) -> int | None:
    """Return the index of the GPU with the most free memory, or None if none qualify.

    Honors the gpustat-before-every-run rule: we never grab a contended GPU.
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
        )
    except Exception:
        return None
    best, best_free = None, -1
    for line in out.strip().splitlines():
        idx, free = (x.strip() for x in line.split(","))
        free_mb = int(free)
        if free_mb >= min_free_mb and free_mb > best_free:
            best, best_free = int(idx), free_mb
    return best


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    ap = argparse.ArgumentParser(description="Hidden-Motion Video Illusions")
    ap.add_argument("--source", required=True, help="source video path")
    ap.add_argument("--prompt", required=True, help="text describing the up-close content")
    ap.add_argument("--negative", default=DEFAULT_NEGATIVE)
    ap.add_argument("--temperature", type=float, default=0.6, help="illusion temperature in [0,1]")
    ap.add_argument("--output", default="outputs/illusion.mp4")
    ap.add_argument("--config", default="configs/illusion.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--working-fps", type=float, default=None)
    ap.add_argument("--working-res", type=int, default=None, help="working long side (px)")
    ap.add_argument("--point", default=None, help="seed click on frame 0 as 'x,y'")
    ap.add_argument("--gpu", type=int, default=None, help="CUDA index; auto-picks freest if unset")
    ap.add_argument("--no-enhance", action="store_true",
                    help="use the raw prompt instead of the objective-aligned rewrite")
    ap.add_argument("--no-postprocess", action="store_true",
                    help="skip the luminance-deflicker post-pass")
    args = ap.parse_args()

    cfg = load_config(args.config)
    work = cfg.get("working", {})
    working_fps = args.working_fps or work.get("fps", 12.0)
    working_res = args.working_res or work.get("long_side", 512)
    seed = args.seed if args.seed is not None else cfg.get("seed", 1234)

    gen_cfg = GenConfig(**cfg.get("generate", {}))
    sil_cfg = cfg.get("silhouette", {})
    knobs = tau_to_knobs(args.temperature, gen_cfg)

    gpu = args.gpu if args.gpu is not None else _pick_free_gpu()
    if gpu is None:
        raise SystemExit(
            "No GPU with enough free memory (run `gpustat` to check). "
            "Pass --gpu to override."
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    device = "cuda"

    print(f"[1/4] reading {args.source} -> working grid {working_res}px @ {working_fps}fps")
    clip = read_source(args.source, working_fps=working_fps, working_long_side=working_res)
    w, h = clip.size
    print(f"      {len(clip.frames)} working frames at {w}x{h}; "
          f"source {clip.source.width}x{clip.source.height} @ {clip.source.fps:.2f}fps "
          f"({clip.source.n_frames} frames)")

    point = tuple(int(v) for v in args.point.split(",")) if args.point else None
    sil_params = SilhouetteParams(
        sigma=knobs["sigma"],
        amplitude=sil_cfg.get("amplitude", 64.0),
        value_strength=sil_cfg.get("value_strength", 0.6),
        feather=sil_cfg.get("feather", 6.0),
        seed_point=point,
        box_frac=tuple(sil_cfg.get("box_frac", (0.2, 0.05, 0.8, 0.98))),
    )
    print(f"[2/4] S: SAM 2 soft value field (sigma={knobs['sigma']:.1f}, "
          f"amp={sil_params.amplitude:.0f}, value={sil_params.value_strength:.2f})")
    masks = propagate_masks(clip.frames, sil_params, device=device)
    control = [render_control(clip.frames[i], masks[i], sil_params) for i in range(len(clip.frames))]

    if args.no_enhance:
        prompt, negative = args.prompt, args.negative
    else:
        motion = motion_from_masks(masks)
        prompt, negative = enhance_prompt(args.prompt, motion_hint=motion)
        print(f"      prompt -> {prompt}")

    depth = None
    if gen_cfg.use_depth:
        print(f"      + depth control (scale={knobs['depth_scale']:.2f}, end={knobs['depth_end']:.2f})")
        depth = extract_depth_control(clip.frames, masks, sigma=knobs["sigma"], device=device)

    print(f"[3/4] G: AnimateDiff-ControlNet "
          f"(scale={knobs['controlnet_scale']:.2f}, control_end={knobs['control_end']:.2f})")
    gen = IllusionGenerator(gen_cfg, device=device)
    gen_frames = gen.generate(
        control_frames=control,
        prompt=prompt,
        negative_prompt=negative,
        controlnet_scale=knobs["controlnet_scale"],
        control_end=knobs["control_end"],
        seed=seed,
        size=(w, h),
        depth_frames=depth,
        depth_scale=knobs["depth_scale"],
        depth_end=knobs["depth_end"],
    )

    print(f"[4/4] restore to source meta -> {args.output}")
    out_frames = restore_to_source(gen_frames, clip)
    if not args.no_postprocess:
        from .postprocess import deflicker_luminance
        out_frames = deflicker_luminance(out_frames)
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    write_video(args.output, out_frames, fps=clip.source.fps)

    sidecar = os.path.splitext(args.output)[0] + ".json"
    with open(sidecar, "w") as f:
        json.dump(
            {
                "source": args.source,
                "raw_prompt": args.prompt,
                "prompt": prompt,
                "negative": negative,
                "temperature": args.temperature,
                "knobs": knobs,
                "seed": seed,
                "working_fps": clip.working_fps,
                "working_size": [w, h],
                "source_fps": clip.source.fps,
                "source_size": [clip.source.width, clip.source.height],
                "source_n_frames": clip.source.n_frames,
                "gpu": gpu,
                "gen_config": asdict(gen_cfg),
            },
            f,
            indent=2,
        )
    print(f"done: {args.output}  (sidecar: {sidecar})")


if __name__ == "__main__":
    main()
