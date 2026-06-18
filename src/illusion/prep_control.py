"""Stage 1 (main venv): source video -> Wan-VACE grayscale control track on disk.

The control signal (SAM2 masks + soft mid-gray luminance field) needs the main venv
(sam2). Wan-VACE needs `.venv-wan` (diffusers>=0.33). So this stage writes the per-frame
control frames (and a meta.json) to a directory that `generate_wan.py` reads back — the two
never share a process/venv. The control frame *is* the VACE grayscale control: mid-gray
(128) = "free", subject region = median-centered source luminance (the from-afar percept).

  python -m src.illusion.prep_control --source demo/cxk_basketball.mp4 \
      --out-dir outputs/control/cxk --temperature 0.6 --gpu N
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import yaml

from .generate import GenConfig, tau_to_knobs
from .silhouette import SilhouetteParams, propagate_masks, render_control
from .video_io import read_source


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare Wan-VACE grayscale control track")
    ap.add_argument("--source", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--config", default="configs/illusion.yaml")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--working-fps", type=float, default=None)
    ap.add_argument("--working-res", type=int, default=None)
    ap.add_argument("--max-frames", type=int, default=None, help="cap for fast iteration")
    ap.add_argument("--point", default=None, help="seed click 'x,y' on frame 0")
    ap.add_argument("--gpu", type=int, default=None)
    args = ap.parse_args()

    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cfg = yaml.safe_load(open(args.config)) or {}
    work = cfg.get("working", {})
    working_fps = args.working_fps or work.get("fps", 12.0)
    working_res = args.working_res or work.get("long_side", 512)
    sil_cfg = cfg.get("silhouette", {})
    knobs = tau_to_knobs(args.temperature, GenConfig(**cfg.get("generate", {})))

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"[prep] reading {args.source} -> {working_res}px @ {working_fps}fps")
    clip = read_source(args.source, working_fps=working_fps, working_long_side=working_res)
    frames = clip.frames if args.max_frames is None else clip.frames[: args.max_frames]
    w, h = clip.size

    point = tuple(int(v) for v in args.point.split(",")) if args.point else None
    sil = SilhouetteParams(
        sigma=knobs["sigma"], amplitude=sil_cfg.get("amplitude", 105.0),
        value_strength=sil_cfg.get("value_strength", 0.9), feather=sil_cfg.get("feather", 4.0),
        seed_point=point, box_frac=tuple(sil_cfg.get("box_frac", (0.2, 0.05, 0.8, 0.98))),
    )
    print(f"[prep] SAM2 masks + grayscale value field ({len(frames)} frames, sigma={knobs['sigma']:.1f})")
    masks = propagate_masks(frames, sil, device="cuda")
    for i in range(len(frames)):
        ctrl = render_control(frames[i], masks[i], sil)  # RGB mid-gray luminance field
        cv2.imwrite(os.path.join(args.out_dir, f"ctrl_{i:05d}.png"), cv2.cvtColor(ctrl, cv2.COLOR_RGB2BGR))

    meta = {
        "source": args.source, "temperature": args.temperature, "knobs": knobs,
        "n_frames": len(frames), "working_size": [w, h], "working_fps": clip.working_fps,
        "source_fps": clip.source.fps, "source_size": [clip.source.width, clip.source.height],
        "source_n_frames": clip.source.n_frames,
    }
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)
    print(f"[prep] wrote {len(frames)} control frames + meta.json -> {args.out_dir}")


if __name__ == "__main__":
    main()
