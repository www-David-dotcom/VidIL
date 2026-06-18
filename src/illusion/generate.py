"""G: controlled video generator.

One `diffusers` pipeline = SD 1.5 (content prior, text) + AnimateDiff v3 motion
module (temporal coherence) + QR-Monster ControlNet (imprints the blurred
silhouette so it is legible only from afar). A single sampling loop; no model is
run on another's output. FreeNoise gives long, constant-memory video.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from diffusers import (
    AnimateDiffControlNetPipeline,
    ControlNetModel,
    DDIMScheduler,
    MotionAdapter,
)
from diffusers.pipelines.free_noise_utils import AnimateDiffFreeNoiseMixin
from PIL import Image

SD15 = "weights/sd15"
MOTION_ADAPTER = "weights/animatediff-v3"
CONTROLNET_QRM = "weights/controlnet-qrm-sd15"


def _patch_freenoise_for_v3() -> None:
    """AnimateDiff v3 has no motion module in the UNet mid-block; FreeNoise's
    per-block enable/disable assumes every block has ``motion_modules``. Skip
    blocks that don't, instead of crashing."""
    orig_enable = AnimateDiffFreeNoiseMixin._enable_free_noise_in_block
    orig_disable = AnimateDiffFreeNoiseMixin._disable_free_noise_in_block

    def safe_enable(self, block):
        if not hasattr(block, "motion_modules"):
            return
        return orig_enable(self, block)

    def safe_disable(self, block):
        if not hasattr(block, "motion_modules"):
            return
        return orig_disable(self, block)

    AnimateDiffFreeNoiseMixin._enable_free_noise_in_block = safe_enable
    AnimateDiffFreeNoiseMixin._disable_free_noise_in_block = safe_disable


@dataclass
class GenConfig:
    steps: int = 25
    guidance_scale: float = 6.5
    context_length: int = 16
    context_stride: int = 2  # heavier window overlap -> smoother long-range coherence
    noise_type: str = "repeat_context"  # shared noise block per window -> stable background
    # FreeInit: iterative low-frequency noise reinit -> coherent identity + steady background.
    free_init_iters: int = 3
    free_init_order: int = 4
    free_init_spatial: float = 0.25
    free_init_temporal: float = 0.25
    # temperature -> knob schedules
    sigma_hi: float = 13.0
    sigma_lo: float = 4.0
    scale_lo: float = 0.7
    scale_span: float = 1.5
    control_end_lo: float = 0.4
    control_end_span: float = 0.5  # 0.4..0.9: release control for late detail steps (naturalness)
    dtype: str = "float16"


def tau_to_knobs(tau: float, cfg: GenConfig) -> dict:
    """Map illusion temperature in [0,1] to the three monotonic knobs."""
    tau = float(np.clip(tau, 0.0, 1.0))
    return {
        "sigma": (1 - tau) * cfg.sigma_hi + tau * cfg.sigma_lo,
        "controlnet_scale": cfg.scale_lo + cfg.scale_span * tau,
        "control_end": cfg.control_end_lo + cfg.control_end_span * tau,
    }


class IllusionGenerator:
    def __init__(self, cfg: GenConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        dtype = torch.float16 if cfg.dtype == "float16" else torch.float32

        _patch_freenoise_for_v3()
        adapter = MotionAdapter.from_pretrained(MOTION_ADAPTER, torch_dtype=dtype)
        controlnet = ControlNetModel.from_pretrained(CONTROLNET_QRM, torch_dtype=dtype)
        pipe = AnimateDiffControlNetPipeline.from_pretrained(
            SD15, motion_adapter=adapter, controlnet=controlnet, torch_dtype=dtype
        )
        pipe.scheduler = DDIMScheduler.from_config(
            pipe.scheduler.config,
            beta_schedule="linear",
            clip_sample=False,
            timestep_spacing="linspace",
        )
        pipe.set_progress_bar_config(disable=True)
        pipe = pipe.to(device)
        # Long clips push all frames through the 2D UNet/ControlNet path at once; slice + tile the
        # VAE so decode memory stays flat. Pair with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        # (set in run_demo.sh) to avoid the reserved-but-unallocated fragmentation that OOMs on a
        # contended shared GPU.
        pipe.enable_vae_slicing()
        pipe.enable_vae_tiling()
        if cfg.free_init_iters and cfg.free_init_iters > 1:
            pipe.enable_free_init(
                num_iters=cfg.free_init_iters,
                method="butterworth",
                order=cfg.free_init_order,
                spatial_stop_frequency=cfg.free_init_spatial,
                temporal_stop_frequency=cfg.free_init_temporal,
            )
        self.pipe = pipe

    def generate(
        self,
        control_frames: list[np.ndarray],
        prompt: str,
        negative_prompt: str,
        controlnet_scale: float,
        control_end: float,
        seed: int,
        size: tuple[int, int],
    ) -> list[np.ndarray]:
        """Run one AnimateDiff-ControlNet pass; return RGB uint8 frames."""
        w, h = size
        n = len(control_frames)
        cond = [Image.fromarray(f) for f in control_frames]

        self.pipe.enable_free_noise(
            context_length=min(self.cfg.context_length, n),
            context_stride=self.cfg.context_stride,
            weighting_scheme="pyramid",
            noise_type=self.cfg.noise_type,
        )
        generator = torch.Generator("cpu").manual_seed(seed)
        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=n,
            conditioning_frames=cond,
            controlnet_conditioning_scale=float(controlnet_scale),
            control_guidance_start=0.0,
            control_guidance_end=float(control_end),
            num_inference_steps=self.cfg.steps,
            guidance_scale=self.cfg.guidance_scale,
            height=h,
            width=w,
            generator=generator,
        )
        return [np.asarray(im) for im in result.frames[0]]
