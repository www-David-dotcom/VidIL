"""Flow-warp + low-strength img2img refinement for intermediate frames.

Owned by: Person A.
See WORKLOAD.md §3.1 step 5.

For each non-keyframe t:
    1. Find the nearest keyframe k.
    2. Warp the keyframe's generated illusion to t via softmax-splat along
       the cumulative flow from k -> t.
    3. Run SD 1.5 img2img at strength 0.15–0.30 with the same ControlNet
       (softedge + depth) and IP-Adapter to clean up warping artifacts
       without destroying the warped content.
"""

from __future__ import annotations

import torch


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
        warped_frame: (3, H, W) float32 in [0, 1].
        structure_frame: (5, H, W) the corresponding S(x_t) slice.
        reference_image: (3, H_ref, W_ref) reference image.
        prompt: text prompt.
        strength: img2img denoising strength.

    Returns:
        (3, H, W) refined frame.
    """
    raise NotImplementedError(
        "Person A: implement per WORKLOAD.md §3.1 step 5. "
        "Use diffusers' StableDiffusionControlNetImg2ImgPipeline with "
        "softedge + depth ControlNets and IP-Adapter on the reference."
    )
