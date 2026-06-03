"""Flow-warp + low-strength img2img refinement for intermediate frames.

Owned by: Person A.
See WORKLOAD.md §3.1 step 5.

For each non-keyframe ``t`` the teacher pipeline warps the nearest keyframe's
illusion to ``t`` along the flow, then this module runs SD 1.5 img2img at low
strength with ControlNet (softedge + depth) and IP-Adapter to clean up warping
artifacts without destroying the warped content.

The diffusers pipeline is imported lazily; the structure->control mapping and
tensor<->PIL conversions are pure.
"""

from __future__ import annotations

import torch


def controlnet_inputs(structure_frame: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map an ``S(x_t)`` slice ``(5, H, W)`` to (softedge, depth) control images.

    Channel 1 (edges) -> softedge; channel 2 (depth) -> depth. Each is expanded
    to a 3-channel ``(3, H, W)`` image in [0, 1].
    """
    softedge = structure_frame[1:2].repeat(3, 1, 1)
    depth = structure_frame[2:3].repeat(3, 1, 1)
    return softedge.clamp(0.0, 1.0), depth.clamp(0.0, 1.0)


def _to_pil(image: torch.Tensor):
    """``(3, H, W)`` float [0, 1] -> PIL.Image (RGB)."""
    from PIL import Image

    arr = (image.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def _from_pil(image) -> torch.Tensor:
    """PIL.Image -> ``(3, H, W)`` float [0, 1]."""
    import numpy as np

    arr = np.array(image.convert("RGB"))
    return torch.from_numpy(arr).float().div_(255.0).permute(2, 0, 1).contiguous()


def _load_refiner():
    """Lazily build the SD 1.5 ControlNet img2img pipeline with IP-Adapter."""
    from diffusers import (
        ControlNetModel,
        StableDiffusionControlNetImg2ImgPipeline,
    )

    controlnets = [
        ControlNetModel.from_pretrained("lllyasviel/control_v11p_sd15_softedge"),
        ControlNetModel.from_pretrained("lllyasviel/control_v11f1p_sd15_depth"),
    ]
    pipe = StableDiffusionControlNetImg2ImgPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5", controlnet=controlnets
    )
    pipe.load_ip_adapter("h94/IP-Adapter", subfolder="models", weight_name="ip-adapter-plus_sd15.bin")
    return pipe


def refine_intermediate(
    warped_frame: torch.Tensor,
    structure_frame: torch.Tensor,
    reference_image: torch.Tensor,
    prompt: str,
    strength: float = 0.20,
    seed: int = 42,
) -> torch.Tensor:
    """Run img2img refinement on a single warped intermediate frame.

    Args:
        warped_frame: ``(3, H, W)`` float32 in [0, 1].
        structure_frame: ``(5, H, W)`` the corresponding ``S(x_t)`` slice.
        reference_image: ``(3, H_ref, W_ref)`` reference image.
        prompt: text prompt.
        strength: img2img denoising strength.

    Returns:
        ``(3, H, W)`` refined frame in [0, 1].
    """
    pipe = _load_refiner()
    softedge, depth = controlnet_inputs(structure_frame)
    generator = torch.Generator().manual_seed(seed)
    result = pipe(
        prompt=prompt,
        image=_to_pil(warped_frame),
        control_image=[_to_pil(softedge), _to_pil(depth)],
        ip_adapter_image=_to_pil(reference_image),
        strength=strength,
        generator=generator,
    )
    return _from_pil(result.images[0])
