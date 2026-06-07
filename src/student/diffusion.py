"""Diffusion/AnimateDiff utilities shared by student training and inference.

This module contains only production paths: it loads the configured SD 1.5,
AnimateDiff motion adapter, IP-Adapter, and scheduler components, then exposes
small tensor helpers for the Person B training and inference entry points.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

from ..contracts import WEIGHTS_ROOT
from .conditioner import ConditionerOutput, HiddenIllusionConditioner


@dataclass
class StudentDiffusionStack:
    """Frozen diffusion stack plus the trainable student adapter."""

    pipe: Any
    adapter: HiddenIllusionConditioner
    noise_scheduler: Any
    inference_scheduler: Any

    @property
    def vae(self):
        return self.pipe.vae

    @property
    def unet(self):
        return self.pipe.unet

    @property
    def tokenizer(self):
        return self.pipe.tokenizer

    @property
    def text_encoder(self):
        return self.pipe.text_encoder


def torch_dtype_from_precision(precision: str, device: torch.device | str) -> torch.dtype:
    """Resolve config precision strings into torch dtypes."""

    dev = torch.device(device)
    normalized = precision.lower()
    if normalized in {"bf16", "bfloat16"}:
        return torch.bfloat16 if dev.type == "cuda" else torch.float32
    if normalized in {"fp16", "float16"}:
        return torch.float16 if dev.type == "cuda" else torch.float32
    if normalized in {"fp32", "float32", "no", "none"}:
        return torch.float32
    raise ValueError(f"Unsupported precision {precision!r}; expected bf16, fp16, or fp32")


def load_student_stack(
    cfg: dict[str, Any],
    device: torch.device | str,
    torch_dtype: torch.dtype,
) -> StudentDiffusionStack:
    """Load frozen SD/AnimateDiff/IP-Adapter components and the trainable adapter."""

    from diffusers import AnimateDiffPipeline, DDIMScheduler, DDPMScheduler, MotionAdapter

    weights_dir = Path(cfg.get("weights_dir", WEIGHTS_ROOT))
    base_model_id = model_path_or_id(weights_dir, "sd15", cfg["base_model"]["sd15"])
    motion_adapter_id = model_path_or_id(
        weights_dir,
        "animatediff-v3",
        cfg["base_model"]["motion_adapter"],
    )
    ip_adapter_id = model_path_or_id(weights_dir, "ip-adapter", cfg["ip_adapter"]["weights"])
    ip_adapter_weight = cfg["ip_adapter"]["variant"]

    motion_adapter = MotionAdapter.from_pretrained(motion_adapter_id, torch_dtype=torch_dtype)
    pipe = AnimateDiffPipeline.from_pretrained(
        base_model_id,
        motion_adapter=motion_adapter,
        torch_dtype=torch_dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.load_ip_adapter(ip_adapter_id, subfolder="models", weight_name=ip_adapter_weight)
    pipe.set_ip_adapter_scale(float(cfg.get("ip_adapter", {}).get("scale", 0.65)))
    if hasattr(pipe, "enable_vae_slicing"):
        pipe.enable_vae_slicing()
    if hasattr(pipe, "enable_vae_tiling"):
        pipe.enable_vae_tiling()
    pipe.to(device)

    noise_scheduler = DDPMScheduler.from_pretrained(base_model_id, subfolder="scheduler")
    inference_scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler = inference_scheduler

    adapter_cfg = dict(cfg["adapter"])
    adapter_cfg.pop("freeze_unet", None)
    adapter_cfg.pop("freeze_motion_adapter", None)
    adapter_cfg.pop("motion_lora_rank", None)
    adapter = HiddenIllusionConditioner(**adapter_cfg).to(device=device, dtype=torch_dtype)

    _freeze_module(pipe.vae)
    _freeze_module(pipe.text_encoder)
    _freeze_module(pipe.unet)
    if hasattr(pipe, "image_encoder") and pipe.image_encoder is not None:
        _freeze_module(pipe.image_encoder)

    if bool(cfg["adapter"].get("freeze_unet", True)) is False:
        raise NotImplementedError(
            "configs/student.yaml requested freeze_unet=false, but the production path trains "
            "the HiddenIllusionConditioner only. Use motion_lora_rank for the stretch run."
        )
    if int(cfg["adapter"].get("motion_lora_rank", 0)) > 0:
        raise NotImplementedError(
            "motion_lora_rank>0 is reserved for the stretch run and needs a PEFT LoRA wiring "
            "pass before launch. Set motion_lora_rank: 0 for the primary A100 training run."
        )

    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    return StudentDiffusionStack(
        pipe=pipe,
        adapter=adapter,
        noise_scheduler=noise_scheduler,
        inference_scheduler=inference_scheduler,
    )


def model_path_or_id(weights_dir: Path, relative_dir: str, model_id: str) -> str:
    local = weights_dir / relative_dir
    return str(local) if local.exists() else model_id


def _freeze_module(module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)


def load_adapter_checkpoint(
    adapter: HiddenIllusionConditioner,
    checkpoint_path: Path,
    map_location: torch.device | str = "cpu",
    use_ema: bool = True,
) -> dict[str, Any]:
    """Load a saved student checkpoint into ``adapter`` and return metadata."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Student checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=map_location)
    if isinstance(payload, dict):
        state = None
        if use_ema:
            state = payload.get("ema_adapter")
        state = state or payload.get("adapter") or payload.get("state_dict")
        if state is None:
            raise KeyError(
                f"Checkpoint {checkpoint_path} does not contain 'ema_adapter', 'adapter', "
                "or 'state_dict'."
            )
        adapter.load_state_dict(state, strict=True)
        return payload

    raise TypeError(f"Unsupported checkpoint payload type at {checkpoint_path}: {type(payload)!r}")


def encode_prompt(pipe, prompt: str | list[str], batch_size: int, device: torch.device) -> torch.Tensor:
    """Encode text prompts using the frozen SD text encoder."""

    prompts = [prompt] * batch_size if isinstance(prompt, str) else prompt
    if len(prompts) != batch_size:
        raise ValueError(f"Expected {batch_size} prompts, got {len(prompts)}")

    tokens = pipe.tokenizer(
        prompts,
        padding="max_length",
        max_length=pipe.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    input_ids = tokens.input_ids.to(device)
    attention_mask = getattr(tokens, "attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    with torch.no_grad():
        return pipe.text_encoder(input_ids, attention_mask=attention_mask)[0]


def prepare_ip_adapter_embeds(
    pipe,
    reference: torch.Tensor,
    device: torch.device,
) -> Any:
    """Prepare IP-Adapter image embeddings from ``(B,3,H,W)`` reference tensors."""

    if not hasattr(pipe, "prepare_ip_adapter_image_embeds"):
        raise AttributeError(
            "The loaded diffusers pipeline does not expose prepare_ip_adapter_image_embeds; "
            "upgrade diffusers or use a pipeline version with IP-Adapter support."
        )

    images = tensor_batch_to_pil(reference.detach().float().cpu())
    fn = pipe.prepare_ip_adapter_image_embeds
    kwargs = {
        "ip_adapter_image": images,
        "ip_adapter_image_embeds": None,
        "device": device,
        "num_images_per_prompt": 1,
        "do_classifier_free_guidance": False,
    }
    accepted = inspect.signature(fn).parameters
    kwargs = {key: value for key, value in kwargs.items() if key in accepted}
    return fn(**kwargs)


def tensor_batch_to_pil(images: torch.Tensor) -> list[Image.Image]:
    """Convert ``(B,3,H,W)`` float tensors in [0,1] to RGB PIL images."""

    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f"reference images must be (B,3,H,W); got {tuple(images.shape)}")
    arrays = (
        images.clamp(0.0, 1.0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .numpy()
    )
    return [Image.fromarray(array).convert("RGB") for array in arrays]


def encode_video_latents(vae, video: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Encode ``(B,T,3,H,W)`` RGB video tensors in [0,1] into latent videos."""

    if video.ndim != 5 or video.shape[2] != 3:
        raise ValueError(f"video must be (B,T,3,H,W); got {tuple(video.shape)}")
    bsz, frames, channels, height, width = video.shape
    flat = video.reshape(bsz * frames, channels, height, width).to(dtype=dtype)
    flat = flat.mul(2.0).sub(1.0)
    posterior = vae.encode(flat).latent_dist
    latents = posterior.sample() * vae.config.scaling_factor
    _, latent_channels, latent_h, latent_w = latents.shape
    return latents.reshape(bsz, frames, latent_channels, latent_h, latent_w).permute(0, 2, 1, 3, 4)


def decode_video_latents(vae, latents: torch.Tensor) -> torch.Tensor:
    """Decode latent videos ``(B,4,T,H,W)`` to ``(B,T,3,H*8,W*8)`` in [0,1]."""

    if latents.ndim != 5:
        raise ValueError(f"latents must be (B,C,T,H,W); got {tuple(latents.shape)}")
    bsz, channels, frames, height, width = latents.shape
    flat = latents.permute(0, 2, 1, 3, 4).reshape(bsz * frames, channels, height, width)
    flat = flat / vae.config.scaling_factor
    decoded = vae.decode(flat).sample
    decoded = decoded.add(1.0).div(2.0).clamp(0.0, 1.0)
    _, out_channels, out_h, out_w = decoded.shape
    return decoded.reshape(bsz, frames, out_channels, out_h, out_w)


def predict_original_latents(
    noisy_latents: torch.Tensor,
    noise_pred: torch.Tensor,
    timesteps: torch.Tensor,
    scheduler,
) -> torch.Tensor:
    """Recover x0 latents from epsilon prediction for decoded training losses."""

    alphas_cumprod = scheduler.alphas_cumprod.to(device=noisy_latents.device, dtype=noisy_latents.dtype)
    alpha_t = alphas_cumprod[timesteps].view(-1, 1, 1, 1, 1)
    beta_t = (1.0 - alpha_t).clamp_min(1e-8)
    return (noisy_latents - beta_t.sqrt() * noise_pred) / alpha_t.sqrt().clamp_min(1e-8)


def call_unet_with_conditioning(
    unet,
    noisy_latents: torch.Tensor,
    timesteps: torch.Tensor,
    text_embeddings: torch.Tensor,
    residuals: ConditionerOutput,
    ip_adapter_embeds: Any,
) -> torch.Tensor:
    """Call the frozen motion UNet with student residuals and IP-Adapter embeds."""

    kwargs: dict[str, Any] = {
        "sample": noisy_latents,
        "timestep": timesteps,
        "encoder_hidden_states": text_embeddings,
        "down_block_additional_residuals": residuals.down_block_residuals,
        "mid_block_additional_residual": residuals.mid_block_residual,
    }
    if ip_adapter_embeds is not None:
        kwargs["added_cond_kwargs"] = {"image_embeds": ip_adapter_embeds}

    accepted = inspect.signature(unet.forward).parameters
    unsupported = {
        key for key in ("down_block_additional_residuals", "mid_block_additional_residual")
        if key not in accepted
    }
    if unsupported:
        raise TypeError(
            "The loaded UNet does not accept ControlNet-style residual arguments "
            f"{sorted(unsupported)}. Use a diffusers AnimateDiff UNet version that supports "
            "additional residuals."
        )
    if "sample" in accepted:
        kwargs = {key: value for key, value in kwargs.items() if key in accepted}
        output = unet(**kwargs)
    else:
        kwargs.pop("sample")
        kwargs = {key: value for key, value in kwargs.items() if key in accepted}
        output = unet(noisy_latents, **kwargs)
    return output.sample if hasattr(output, "sample") else output[0]


def resize_video_tensor(video: torch.Tensor, size: int) -> torch.Tensor:
    """Resize ``(T,3,H,W)`` or ``(B,T,3,H,W)`` video tensors to square size."""

    squeeze = video.ndim == 4
    if squeeze:
        video = video.unsqueeze(0)
    if video.ndim != 5:
        raise ValueError(f"video must be (T,3,H,W) or (B,T,3,H,W); got {tuple(video.shape)}")
    bsz, frames, channels, height, width = video.shape
    flat = video.reshape(bsz * frames, channels, height, width)
    flat = F.interpolate(flat, size=(size, size), mode="bilinear", align_corners=False)
    resized = flat.reshape(bsz, frames, channels, size, size)
    return resized.squeeze(0) if squeeze else resized
