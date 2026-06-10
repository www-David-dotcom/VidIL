"""AnyV2V + QR-Code-Monster baseline.

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

Edit the first frame with SD 1.5 + QR-Monster ControlNet + IP-Adapter,
then propagate via official TIGER-AI-Lab/AnyV2V.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ...contracts import METHOD_BASELINE_ANYV2V, OutputSidecar
from ._utils import (
    BaselineRuntimeConfig,
    clamp_alpha,
    copy_video_for_anyv2v,
    model_path_or_id,
    read_reference_image,
    read_video_frames,
    resolve_anyv2v_root,
    resolve_device,
    resolve_torch_dtype,
    run_checked,
    run_single_baseline_cli,
    temporary_json,
    torch_generator,
    write_sidecar,
)

BASE_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
QR_MONSTER_ID = "monster-labs/control_v1p_sd15_qrcode_monster"
IP_ADAPTER_ID = "h94/IP-Adapter"
IP_ADAPTER_WEIGHT = "ip-adapter-plus_sd15.bin"


def run_anyv2v_qrm(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    runtime: BaselineRuntimeConfig | None = None,
) -> OutputSidecar:
    """Generate first frame with QR-Monster, then invoke official AnyV2V."""

    runtime = runtime or BaselineRuntimeConfig()
    alpha = clamp_alpha(alpha)
    device = resolve_device(runtime.device)
    torch_dtype = resolve_torch_dtype(runtime.dtype, device)
    anyv2v_root = resolve_anyv2v_root(runtime.anyv2v_root)

    frames, source_fps = read_video_frames(
        source_video,
        frame_limit=runtime.frame_limit,
        resize_to=(512, 512),
    )
    reference = read_reference_image(reference_image, size=(512, 512))
    video_name = output_path.stem
    prompt_text = prompt or "a high quality video matching the reference image"

    start = time.perf_counter()
    edited_first_frame = _make_edited_first_frame(
        first_frame=frames[0],
        reference=reference,
        prompt=prompt_text,
        alpha=alpha,
        seed=seed,
        runtime=runtime,
        device=device,
        torch_dtype=torch_dtype,
    )
    copied_source = copy_video_for_anyv2v(source_video, anyv2v_root, video_name)
    edited_frame_path = _write_anyv2v_first_frame(anyv2v_root, video_name, edited_first_frame)

    i2v_root = anyv2v_root / "i2vgen-xl"
    before = {path.resolve() for path in i2v_root.rglob("*.mp4")}
    inversion_config = [
        {
            "active": True,
            "force_recompute_latents": True,
            "video_name": video_name,
            "image_size": [512, 512],
            "recon_config": {"enable_recon": False},
        }
    ]
    edit_config = [
        {
            "active": True,
            "task_name": "Style-Transfer",
            "video_name": video_name,
            "edited_first_frame_path": str(edited_frame_path.relative_to(i2v_root)).replace("\\", "/"),
            "editing_prompt": prompt_text,
            "edited_video_name": f"{video_name}_qrm_anyv2v",
            "ddim_init_latents_t_idx": 0,
            "pnp_f_t": 1.0,
            "pnp_spatial_attn_t": 1.0,
            "pnp_temp_attn_t": 1.0,
        }
    ]

    with temporary_json(i2v_root / "configs/group_ddim_inversion/group_config.json", inversion_config):
        with temporary_json(i2v_root / "configs/group_pnp_edit/group_config.json", edit_config):
            run_checked(
                [
                    sys.executable,
                    "scripts/run_group_ddim_inversion.py",
                    "--template_config",
                    "configs/group_ddim_inversion/template.yaml",
                    "--configs_json",
                    "configs/group_ddim_inversion/group_config.json",
                ],
                cwd=i2v_root,
            )
            run_checked(
                [
                    sys.executable,
                    "scripts/run_group_pnp_edit.py",
                    "--template_config",
                    "configs/group_pnp_edit/template.yaml",
                    "--configs_json",
                    "configs/group_pnp_edit/group_config.json",
                ],
                cwd=i2v_root,
            )

    generated = _find_generated_anyv2v_video(i2v_root, before, copied_source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(generated, output_path)
    elapsed = time.perf_counter() - start

    out_frames, out_fps = read_video_frames(output_path)
    return write_sidecar(
        method=METHOD_BASELINE_ANYV2V,
        source_video=source_video,
        reference_image=reference_image,
        prompt=prompt,
        alpha=alpha,
        output_path=output_path,
        seed=seed,
        n_frames=len(out_frames),
        fps=out_fps or source_fps,
        resolution=512,
        elapsed_seconds=elapsed,
        runtime=runtime,
        model_info={
            "first_frame_base_model": BASE_MODEL_ID,
            "qr_monster_controlnet": QR_MONSTER_ID,
            "ip_adapter": IP_ADAPTER_ID,
            "ip_adapter_weight": IP_ADAPTER_WEIGHT,
            "anyv2v_root": str(anyv2v_root),
            "anyv2v_generated_video": str(generated),
            "device_resolved": device,
            "dtype_resolved": str(torch_dtype),
        },
        notes="official AnyV2V wrapper; first frame edited with QR-Monster ControlNet + IP-Adapter",
    )


def _make_edited_first_frame(
    first_frame: Image.Image,
    reference: Image.Image,
    prompt: str,
    alpha: float,
    seed: int,
    runtime: BaselineRuntimeConfig,
    device: str,
    torch_dtype,
) -> Image.Image:
    from diffusers import ControlNetModel, StableDiffusionControlNetImg2ImgPipeline

    base_model = model_path_or_id(runtime.weights_dir, "sd15", BASE_MODEL_ID)
    qrm_model = model_path_or_id(runtime.weights_dir, "controlnet-qrm-sd15", QR_MONSTER_ID)
    ip_adapter = model_path_or_id(runtime.weights_dir, "ip-adapter", IP_ADAPTER_ID)
    controlnet = ControlNetModel.from_pretrained(qrm_model, torch_dtype=torch_dtype)
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        base_model,
        controlnet=controlnet,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.load_ip_adapter(ip_adapter, subfolder="models", weight_name=IP_ADAPTER_WEIGHT)
    pipe.set_ip_adapter_scale(0.65)
    pipe.to(device)
    control_image = _qr_monster_control(first_frame)
    return pipe(
        prompt=prompt,
        negative_prompt=runtime.negative_prompt,
        image=first_frame,
        control_image=control_image,
        ip_adapter_image=reference,
        strength=0.45 + 0.30 * alpha,
        controlnet_conditioning_scale=0.70 + 0.80 * alpha,
        num_inference_steps=runtime.num_inference_steps,
        guidance_scale=runtime.guidance_scale,
        generator=torch_generator(seed, device),
    ).images[0]


def _qr_monster_control(frame: Image.Image) -> Image.Image:
    """Build a high-contrast hidden-structure map for QR-Monster ControlNet."""

    gray = frame.convert("L").filter(ImageFilter.GaussianBlur(radius=2))
    arr = np.asarray(gray, dtype=np.uint8)
    try:
        import cv2

        edges = cv2.Canny(arr, 80, 180)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
        control = np.maximum(arr, edges)
    except ImportError:
        gy, gx = np.gradient(arr.astype(np.float32))
        control = np.clip(np.sqrt(gx * gx + gy * gy) * 4.0 + arr * 0.35, 0, 255)
    return Image.fromarray(control.astype(np.uint8), mode="L").convert("RGB")


def _write_anyv2v_first_frame(anyv2v_root: Path, video_name: str, image: Image.Image) -> Path:
    edited_dir = anyv2v_root / "i2vgen-xl" / "demo" / video_name / "edited_first_frame"
    edited_dir.mkdir(parents=True, exist_ok=True)
    edited_path = edited_dir / "qr_monster_ip_adapter.png"
    image.save(edited_path)
    return edited_path


def _find_generated_anyv2v_video(i2v_root: Path, before: set[Path], copied_source: Path) -> Path:
    candidates = [
        path
        for path in i2v_root.rglob("*.mp4")
        if path.resolve() not in before and path.resolve() != copied_source.resolve()
    ]
    if not candidates:
        raise FileNotFoundError(
            "AnyV2V finished but no new mp4 output was found. Check the official AnyV2V "
            "logs, model weights, and group_pnp_edit output configuration."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime)


def main(argv: list[str] | None = None) -> None:
    run_single_baseline_cli(run_anyv2v_qrm, __doc__ or "", argv=argv)


if __name__ == "__main__":
    main()
