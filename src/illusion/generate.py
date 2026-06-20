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
from diffusers.pipelines.controlnet.multicontrolnet import MultiControlNetModel
from diffusers.pipelines.free_noise_utils import AnimateDiffFreeNoiseMixin
from PIL import Image

SD15 = "weights/sd15"
MOTION_ADAPTER = "weights/animatediff-v3"
CONTROLNET_QRM = "weights/controlnet-qrm-sd15"
CONTROLNET_DEPTH = "weights/controlnet-depth-sd15"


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
    steps: int = 28
    guidance_scale: float = 7.5
    context_length: int = 16
    context_stride: int = 2  # heavier window overlap -> smoother long-range coherence
    noise_type: str = "repeat_context"  # shared noise block per window -> stable background
    qrm_subfolder: str = "v2"  # QR-Monster v2 (stronger, gray-blend aware) vs v1 root
    # FreeInit: iterative low-frequency noise reinit -> coherent identity + steady background.
    # Gaussian is the paper default; Butterworth over-smooths and washes texture ("crayon").
    free_init_iters: int = 3
    free_init_method: str = "gaussian"
    free_init_order: int = 4
    free_init_spatial: float = 0.25
    free_init_temporal: float = 0.25
    # Second ControlNet (depth of the source subject) so the generated subject's coarse SHAPE
    # matches the source -> the hidden figure is legible from afar. Single pass (MultiControlNet).
    use_depth: bool = False
    depth_scale_lo: float = 0.25
    depth_scale_span: float = 0.35   # 0.25..0.6
    depth_end_lo: float = 0.30
    depth_end_span: float = 0.30     # 0.30..0.60 (structure early, release for natural fur)
    # temperature -> knob schedules
    sigma_hi: float = 8.0
    sigma_lo: float = 3.0
    scale_lo: float = 1.0
    scale_span: float = 0.92         # 1.0..1.92 QR-Monster imprint strength (tau=0.6 -> ~1.55)
    control_start: float = 0.0
    control_end_lo: float = 0.55
    control_end_span: float = 0.33   # 0.55..0.88
    # IP-Adapter identity/scene anchor (coherence fix): a single fixed reference SCENE image
    # injected every frame locks the subject's identity/colour AND the background across the clip
    # -> kills identity drift (e.g. black->white->yellow) + background drift, still ONE sampling
    # loop. The reference is generated once (a short, lower-control pass = a clean recognizable
    # subject-in-scene), so it also counteracts the blob tendency of strong control. Off unless
    # --ip-scale > 0.
    use_ip_adapter: bool = False
    ip_adapter_dir: str = "weights/ip-adapter"
    ip_adapter_subfolder: str = "models"
    ip_adapter_weight: str = "ip-adapter_sd15.safetensors"
    ip_adapter_scale: float = 0.6
    anchor_control_factor: float = 0.5   # anchor uses this * controlnet_scale -> cleaner reference
    dtype: str = "float16"


def tau_to_knobs(tau: float, cfg: GenConfig) -> dict:
    """Map illusion temperature in [0,1] to the monotonic knobs (both ControlNets)."""
    tau = float(np.clip(tau, 0.0, 1.0))
    return {
        "sigma": (1 - tau) * cfg.sigma_hi + tau * cfg.sigma_lo,
        "controlnet_scale": cfg.scale_lo + cfg.scale_span * tau,
        "control_end": cfg.control_end_lo + cfg.control_end_span * tau,
        "depth_scale": cfg.depth_scale_lo + cfg.depth_scale_span * tau,
        "depth_end": cfg.depth_end_lo + cfg.depth_end_span * tau,
    }


class IllusionGenerator:
    def __init__(self, cfg: GenConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        dtype = torch.float16 if cfg.dtype == "float16" else torch.float32

        _patch_freenoise_for_v3()
        adapter = MotionAdapter.from_pretrained(MOTION_ADAPTER, torch_dtype=dtype)
        qrm = ControlNetModel.from_pretrained(
            CONTROLNET_QRM, subfolder=cfg.qrm_subfolder, torch_dtype=dtype
        )
        if cfg.use_depth:
            depth = ControlNetModel.from_pretrained(CONTROLNET_DEPTH, torch_dtype=dtype)
            controlnet = MultiControlNetModel([qrm, depth])
        else:
            controlnet = qrm
        self.multi = cfg.use_depth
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
                method=cfg.free_init_method,
                order=cfg.free_init_order,
                spatial_stop_frequency=cfg.free_init_spatial,
                temporal_stop_frequency=cfg.free_init_temporal,
            )
        self.pipe = pipe
        self.ip_loaded = False

    def enable_ip_adapter(self, scale: float | None = None) -> None:
        """Load the IP-Adapter (idempotent) and set its scale. Call AFTER make_anchor so the
        anchor pass itself is un-anchored. The image encoder loads from <dir>/<subfolder>/image_encoder."""
        if not self.ip_loaded:
            self.pipe.load_ip_adapter(
                self.cfg.ip_adapter_dir,
                subfolder=self.cfg.ip_adapter_subfolder,
                weight_name=self.cfg.ip_adapter_weight,
            )
            self.ip_loaded = True
        self.pipe.set_ip_adapter_scale(self.cfg.ip_adapter_scale if scale is None else float(scale))

    def generate(
        self,
        control_frames: list[np.ndarray],
        prompt: str,
        negative_prompt: str,
        controlnet_scale: float,
        control_end: float,
        seed: int,
        size: tuple[int, int],
        depth_frames: list[np.ndarray] | None = None,
        depth_scale: float = 0.0,
        depth_end: float = 0.5,
        ip_adapter_image: Image.Image | None = None,
        steps: int | None = None,
    ) -> list[np.ndarray]:
        """Run one AnimateDiff-(Multi)ControlNet pass; return RGB uint8 frames.

        control_frames = QR-Monster luminance control; depth_frames = optional second
        control imposing the subject's coarse shape; ip_adapter_image = optional fixed
        reference scene that anchors identity+background across all frames. All summed inside
        one sampling loop — a single diffusion pass, no model stacking.
        """
        w, h = size
        n = len(control_frames)
        qrm_cond = [Image.fromarray(f) for f in control_frames]
        ip_kw = {}
        if ip_adapter_image is not None and self.ip_loaded:
            ip_kw["ip_adapter_image"] = ip_adapter_image

        self.pipe.enable_free_noise(
            context_length=min(self.cfg.context_length, n),
            context_stride=self.cfg.context_stride,
            weighting_scheme="pyramid",
            noise_type=self.cfg.noise_type,
        )
        generator = torch.Generator("cpu").manual_seed(seed)

        if self.multi and depth_frames is not None:
            cond = [qrm_cond, [Image.fromarray(f) for f in depth_frames]]
            scale = [float(controlnet_scale), float(depth_scale)]
            start = [self.cfg.control_start, self.cfg.control_start]
            end = [float(control_end), float(depth_end)]
        else:
            cond = qrm_cond
            scale = float(controlnet_scale)
            start = self.cfg.control_start
            end = float(control_end)

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_frames=n,
            conditioning_frames=cond,
            controlnet_conditioning_scale=scale,
            control_guidance_start=start,
            control_guidance_end=end,
            num_inference_steps=steps or self.cfg.steps,
            guidance_scale=self.cfg.guidance_scale,
            height=h,
            width=w,
            generator=generator,
            **ip_kw,
        )
        return [np.asarray(im) for im in result.frames[0]]

    def make_anchor(
        self,
        control_frames: list[np.ndarray],
        prompt: str,
        negative_prompt: str,
        controlnet_scale: float,
        control_end: float,
        seed: int,
        size: tuple[int, int],
        k: int = 16,
    ) -> Image.Image:
        """Generate a short, lower-control pass and return its medoid frame as the identity/scene
        anchor (a clean, recognizable subject-in-scene). Run BEFORE enable_ip_adapter so this pass
        is itself un-anchored. Lower control (anchor_control_factor) keeps the anchor a natural
        subject rather than a strong-illusion blob, so IP-Adapter pulls the full clip toward clean."""
        k = min(k, len(control_frames))
        frames = self.generate(
            control_frames[:k], prompt, negative_prompt,
            controlnet_scale=controlnet_scale * self.cfg.anchor_control_factor,
            control_end=control_end, seed=seed, size=size,
        )
        # medoid: the frame minimal in mean abs-diff to all others (most representative)
        arrs = [f.astype(np.float32) for f in frames]
        best, best_cost = 0, float("inf")
        for i, a in enumerate(arrs):
            cost = sum(float(np.abs(a - b).mean()) for b in arrs)
            if cost < best_cost:
                best, best_cost = i, cost
        return Image.fromarray(frames[best])
