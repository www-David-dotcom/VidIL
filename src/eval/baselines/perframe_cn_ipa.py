"""Per-frame ControlNet + IP-Adapter baseline.

Owned by: Person C.
See WORKLOAD.md §3.3 step 2.

SD 1.5 + ControlNet (softedge + depth) + IP-Adapter, run independently on
every frame. No temporal model — exposes the flicker problem that motivates
Person B's student.
"""

from __future__ import annotations

from pathlib import Path

from ...contracts import METHOD_BASELINE_PERFRAME, OutputSidecar
from ._utils import (
    BaselineRuntimeConfig,
    clamp_alpha,
    model_path_or_id,
    read_reference_image,
    read_video_frames,
    resolve_device,
    resolve_torch_dtype,
    run_single_baseline_cli,
    run_with_timing,
    torch_generator,
    write_mp4,
    write_sidecar,
)

BASE_MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
SOFTEDGE_CONTROLNET_ID = "lllyasviel/control_v11p_sd15_softedge"
DEPTH_CONTROLNET_ID = "lllyasviel/control_v11f1p_sd15_depth"
IP_ADAPTER_ID = "h94/IP-Adapter"
IP_ADAPTER_WEIGHT = "ip-adapter-plus_sd15.bin"
ANNOTATOR_ID = "lllyasviel/Annotators"


def run_perframe_cn_ipa(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    runtime: BaselineRuntimeConfig | None = None,
) -> OutputSidecar:
    """Per-frame SD 1.5 + softedge/depth ControlNet + IP-Adapter."""

    runtime = runtime or BaselineRuntimeConfig()
    alpha = clamp_alpha(alpha)
    device = resolve_device(runtime.device)
    torch_dtype = resolve_torch_dtype(runtime.dtype, device)

    frames, fps = read_video_frames(source_video, frame_limit=runtime.frame_limit, resize_to=(512, 512))
    reference = read_reference_image(reference_image, size=frames[0].size)
    pipe = _build_pipeline(runtime, device=device, torch_dtype=torch_dtype)
    hed, midas = _build_preprocessors(device)

    def transform_frames():
        out = []
        softedge_scale = 0.45 + 0.55 * alpha
        depth_scale = 0.30 + 0.30 * alpha
        for frame_idx, frame in enumerate(frames):
            softedge = hed(frame, detect_resolution=512, image_resolution=512)
            depth = midas(frame, detect_resolution=512, image_resolution=512)
            generator = torch_generator(seed + frame_idx, device)
            result = pipe(
                prompt=prompt or "a high quality image matching the reference domain",
                negative_prompt=runtime.negative_prompt,
                image=[softedge, depth],
                ip_adapter_image=reference,
                num_inference_steps=runtime.num_inference_steps,
                guidance_scale=runtime.guidance_scale,
                controlnet_conditioning_scale=[softedge_scale, depth_scale],
                generator=generator,
            ).images[0]
            out.append(result)
        return out

    output_frames, elapsed = run_with_timing(transform_frames)
    write_mp4(output_path, output_frames, fps=fps)
    return write_sidecar(
        method=METHOD_BASELINE_PERFRAME,
        source_video=source_video,
        reference_image=reference_image,
        prompt=prompt,
        alpha=alpha,
        output_path=output_path,
        seed=seed,
        n_frames=len(output_frames),
        fps=fps,
        resolution=512,
        elapsed_seconds=elapsed,
        runtime=runtime,
        model_info={
            "base_model": BASE_MODEL_ID,
            "controlnets": [SOFTEDGE_CONTROLNET_ID, DEPTH_CONTROLNET_ID],
            "ip_adapter": IP_ADAPTER_ID,
            "ip_adapter_weight": IP_ADAPTER_WEIGHT,
            "annotators": ANNOTATOR_ID,
            "device_resolved": device,
            "dtype_resolved": str(torch_dtype),
        },
        notes="independent per-frame generation; no temporal state or shared latent",
    )


def _build_pipeline(runtime: BaselineRuntimeConfig, device: str, torch_dtype):
    import torch
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    base_model = model_path_or_id(runtime.weights_dir, "sd15", BASE_MODEL_ID)
    softedge_model = model_path_or_id(
        runtime.weights_dir,
        "controlnet-softedge-sd15",
        SOFTEDGE_CONTROLNET_ID,
    )
    depth_model = model_path_or_id(
        runtime.weights_dir,
        "controlnet-depth-sd15",
        DEPTH_CONTROLNET_ID,
    )
    ip_adapter = model_path_or_id(runtime.weights_dir, "ip-adapter", IP_ADAPTER_ID)

    controlnets = [
        ControlNetModel.from_pretrained(softedge_model, torch_dtype=torch_dtype),
        ControlNetModel.from_pretrained(depth_model, torch_dtype=torch_dtype),
    ]
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        base_model,
        controlnet=controlnets,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.load_ip_adapter(ip_adapter, subfolder="models", weight_name=IP_ADAPTER_WEIGHT)
    pipe.set_ip_adapter_scale(0.65)
    pipe.to(device)
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    return pipe


def _build_preprocessors(device: str):
    from controlnet_aux import HEDdetector, MidasDetector

    hed = HEDdetector.from_pretrained(ANNOTATOR_ID)
    midas = MidasDetector.from_pretrained(ANNOTATOR_ID)
    if hasattr(hed, "to"):
        hed = hed.to(device)
    if hasattr(midas, "to"):
        midas = midas.to(device)
    return hed, midas


def main(argv: list[str] | None = None) -> None:
    run_single_baseline_cli(run_perframe_cn_ipa, __doc__ or "", argv=argv)


if __name__ == "__main__":
    main()
