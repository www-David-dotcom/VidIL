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
from .prompt_vlm import assemble_prompt
from .silhouette import (
    SilhouetteParams,
    geometry_hint,
    propagate_masks,
    render_control,
    temporal_smooth_control,
)
from .video_io import read_source, restore_to_source, write_video

# Rich, general quality+anti-DRIFT negative (matches the baseline). Anti-cuts/identity-flips/
# flicker and anti-deformity/blob, NOT anti-richness — a detailed moving scene is wanted. Always
# applied as the base; the VLM's per-video negatives (if any) are appended on top.
DEFAULT_NEGATIVE = (
    "low quality, worst quality, blurry, deformed, distorted, disfigured, mutated, "
    "extra limbs, bad anatomy, watermark, text, signature, crayon drawing, sketch, "
    "cartoon, painting, flickering, jitter, morphing, identity change, scene cut, "
    "montage, collage, multiple scenes, teleporting, cropped, out of frame, duplicate"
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


def reinforce_prompt_via_vlm(source: str, raw_prompt: str, base_negative: str,
                             out_dir: str, hint: str = "") -> tuple[str, str]:
    """Refine the user's prompt with the VLM reinforcer (Qwen2.5-VL, isolated ``.venv-vlm``).

    The VLM watches the SOURCE video and rewrites the user's *own* prompt to fit the illusion
    objective — a full-body subject, a motion matching the source, a rich coherent natural
    background, photoreal — keeping the user's subject (it never swaps it). It runs in its own
    venv as a subprocess (it needs transformers>=4.49, which conflicts with the generator's
    pinned 4.46.3) and writes a JSON we map with :func:`scene_to_prompt`.

    Returns ``(refined_positive, combined_negative)``. **No silent fallback**: if the VLM venv
    is missing or the call fails, raise — use ``--no-enhance`` to run the raw prompt instead.
    """
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    vlm_py = os.path.join(repo_root, ".venv-vlm", "bin", "python")
    if not os.path.exists(vlm_py):
        raise SystemExit(
            f"VLM venv not found at {vlm_py}. Run `bash scripts/setup_vlm.sh` to create it, "
            "or pass --no-enhance to use the raw prompt verbatim."
        )
    os.makedirs(out_dir, exist_ok=True)
    scene_path = os.path.join(out_dir, "_vlm_prompt.json")
    # The parent has already set CUDA_VISIBLE_DEVICES to the chosen GPU; the child inherits it
    # (so it uses that single device). The VLM loads then frees before the generator loads,
    # so the two never co-reside in memory.
    cmd = [vlm_py, "-m", "src.illusion.prompt_vlm",
           "--source", source, "--prompt", raw_prompt, "--out", scene_path]
    if hint:
        cmd += ["--hint", hint]
    print("      VLM reinforcer (.venv-vlm): watching source, refining prompt ...")
    subprocess.run(cmd, cwd=repo_root, check=True)
    with open(scene_path) as f:
        scene = json.load(f)
    # Deterministic assembler combines the user's subject + the VLM's video-grounded slots with the
    # fixed illusion scaffold (full-body, photoreal, quality, matched negative).
    return assemble_prompt(raw_prompt, scene, base_negative)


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
    ap.add_argument("--ip-scale", type=float, default=0.0,
                    help="IP-Adapter identity/scene anchor scale (>0 enables; ~0.5-0.7). Locks "
                         "the subject + background across the clip to kill identity/bg drift.")
    ap.add_argument("--global-strength", type=float, default=None,
                    help="whole-frame illusion control (>0): imprint the source's coarse luminance "
                         "OUTSIDE the subject too, so the surround collaborates on the from-afar "
                         "percept (holistic). ~0.4-0.6. Overrides config silhouette.global_strength.")
    ap.add_argument("--anchor-factor", type=float, default=None,
                    help="IP-Adapter anchor control multiplier (only with --ip-scale): 1.0 = anchor "
                         "carries the full illusion (vs 0.5 clean subject). Overrides config.")
    ap.add_argument("--mask-smooth", type=float, default=None,
                    help="temporally smooth the control field (sigma in frames, ~1-2) so the subject "
                         "flows through the source motion instead of mechanically snapping to each "
                         "source pose. Overrides config silhouette.temporal_smooth.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    work = cfg.get("working", {})
    working_fps = args.working_fps or work.get("fps", 12.0)
    working_res = args.working_res or work.get("long_side", 512)
    seed = args.seed if args.seed is not None else cfg.get("seed", 1234)

    gen_cfg = GenConfig(**cfg.get("generate", {}))
    if args.anchor_factor is not None:
        gen_cfg.anchor_control_factor = args.anchor_factor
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
    global_strength = (args.global_strength if args.global_strength is not None
                       else sil_cfg.get("global_strength", 0.0))
    mask_smooth = (args.mask_smooth if args.mask_smooth is not None
                   else sil_cfg.get("temporal_smooth", 0.0))
    sil_params = SilhouetteParams(
        sigma=knobs["sigma"],
        amplitude=sil_cfg.get("amplitude", 64.0),
        value_strength=sil_cfg.get("value_strength", 0.6),
        feather=sil_cfg.get("feather", 6.0),
        global_strength=global_strength,
        global_gamma=sil_cfg.get("global_gamma", 1.0),
        temporal_smooth=mask_smooth,
        seed_point=point,
        box_frac=tuple(sil_cfg.get("box_frac", (0.2, 0.05, 0.8, 0.98))),
    )
    print(f"[2/4] S: SAM 2 soft value field (sigma={knobs['sigma']:.1f}, "
          f"amp={sil_params.amplitude:.0f}, value={sil_params.value_strength:.2f}, "
          f"global={global_strength:.2f})")
    masks = propagate_masks(clip.frames, sil_params, device=device)
    control = [render_control(clip.frames[i], masks[i], sil_params) for i in range(len(clip.frames))]
    if sil_params.temporal_smooth > 0:
        print(f"      mask temporal smoothing (sigma={sil_params.temporal_smooth:.1f} frames)")
        control = temporal_smooth_control(control, sil_params.temporal_smooth)

    if args.no_enhance:
        prompt, negative = args.prompt, args.negative
    else:
        prompt, negative = reinforce_prompt_via_vlm(
            args.source, args.prompt, args.negative,
            out_dir=os.path.dirname(args.output) or ".",
            hint=geometry_hint(masks))
        print(f"      prompt -> {prompt}")

    depth = None
    if gen_cfg.use_depth:
        print(f"      + depth control (scale={knobs['depth_scale']:.2f}, end={knobs['depth_end']:.2f})")
        depth = extract_depth_control(clip.frames, masks, sigma=knobs["sigma"], device=device)

    print(f"[3/4] G: AnimateDiff-ControlNet "
          f"(scale={knobs['controlnet_scale']:.2f}, control_end={knobs['control_end']:.2f})")
    gen = IllusionGenerator(gen_cfg, device=device)

    anchor_img = None
    if args.ip_scale and args.ip_scale > 0:
        print(f"      + IP-Adapter anchor (scale={args.ip_scale:.2f}): generating reference scene "
              f"(control x{gen_cfg.anchor_control_factor:.2f}) ...")
        anchor_img = gen.make_anchor(
            control, prompt, negative,
            controlnet_scale=knobs["controlnet_scale"], control_end=knobs["control_end"],
            seed=seed, size=(w, h), k=gen_cfg.context_length,
        )
        anchor_path = os.path.splitext(args.output)[0] + "_anchor.png"
        anchor_img.save(anchor_path)
        gen_cfg.use_ip_adapter = True
        gen_cfg.ip_adapter_scale = float(args.ip_scale)
        gen.enable_ip_adapter(args.ip_scale)
        print(f"      anchor saved -> {anchor_path}; IP-Adapter loaded")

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
        ip_adapter_image=anchor_img,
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
                "global_strength": global_strength,
                "ip_scale": args.ip_scale,
                "anchor_factor": gen_cfg.anchor_control_factor,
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
