"""PTDiffusion-style keyframe generator used by the teacher pipeline.

This is NOT a reimplementation of PTDiffusion's phase-transfer algorithm (the
upstream repository is not distributed through PyPI). It is a shim that provides
the stateful production interface the rest of the project expects —
``PTDiffusionGenerator.generate(reference, prompt, structure, alpha)`` — built
from off-the-shelf controllable ingredients: SD 1.5, softedge/depth ControlNet,
IP-Adapter reference conditioning, and (the primary hidden-structure mechanism)
the QR-Monster ControlNet applied to the low-frequency luminance channel. The
``alpha`` knob maps to ControlNet/IP-Adapter scales and step schedules, not to
diffusion-feature phase transfer. PTDiffusion is cited as conceptual inspiration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml

from ...contracts import WEIGHTS_ROOT
from ...io_util import resolve_device
from ..refine import _from_pil, _to_pil, controlnet_inputs


class PTDiffusionGenerator:
    """Stateful alpha-conditioned keyframe generator.

    The alpha knobs from ``configs/teacher.yaml`` are mapped into the number of
    denoising steps, ControlNet strength, and IP-Adapter scale. Higher alpha
    preserves more source structure; lower alpha gives more freedom to the
    reference domain.
    """

    def __init__(self, config_path: str | Path | None = None) -> None:
        self.config_path = Path(config_path) if config_path is not None else Path("configs/teacher.yaml")
        self.cfg = self._load_config(self.config_path)
        self.device = resolve_device(str(self.cfg.get("device", "cuda")))
        self.dtype = self._resolve_dtype(str(self.cfg.get("dtype", "fp16")))
        self.pipe = self._load_pipeline()

    def generate(
        self,
        reference: torch.Tensor,
        prompt: str,
        structure: torch.Tensor,
        alpha: float,
    ) -> torch.Tensor:
        """Generate one keyframe as ``(3,H,W)`` float32 RGB in [0,1]."""

        alpha = float(max(0.0, min(1.0, alpha)))
        softedge, depth = controlnet_inputs(structure)
        steps = self._steps_for_alpha(alpha)
        control_scales = self._control_scales(alpha)
        self.pipe.set_ip_adapter_scale(self._ip_adapter_scale(alpha))
        generator = torch.Generator(device=self.device.type if self.device.type == "cuda" else "cpu")
        generator.manual_seed(int(self.cfg.get("generation", {}).get("seed", 42)))

        result = self.pipe(
            prompt=prompt or "a high quality image matching the reference domain",
            negative_prompt=self.cfg.get("generation", {}).get(
                "negative_prompt",
                "low quality, blurry, distorted, deformed, watermark, text",
            ),
            image=[_to_pil(softedge), _to_pil(depth)],
            ip_adapter_image=_to_pil(reference),
            num_inference_steps=steps,
            guidance_scale=float(self.cfg.get("generation", {}).get("guidance_scale", 7.5)),
            controlnet_conditioning_scale=control_scales,
            generator=generator,
        )
        return _from_pil(result.images[0])

    @staticmethod
    def _load_config(path: Path) -> dict[str, Any]:
        with path.open("r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        normalized = dtype.lower()
        if self.device.type != "cuda":
            return torch.float32
        if normalized in {"fp16", "float16"}:
            return torch.float16
        if normalized in {"bf16", "bfloat16"}:
            return torch.bfloat16
        if normalized in {"fp32", "float32"}:
            return torch.float32
        raise ValueError(f"Unsupported teacher dtype {dtype!r}; expected fp16, bf16, or fp32")

    def _load_pipeline(self):
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

        weights_dir = Path(self.cfg.get("weights_dir", WEIGHTS_ROOT))
        base_model = _model_path_or_id(weights_dir, "sd15", self.cfg["base_model"]["sd15"])
        softedge_model = _model_path_or_id(
            weights_dir,
            "controlnet-softedge-sd15",
            self.cfg["controlnet"]["softedge"],
        )
        depth_model = _model_path_or_id(
            weights_dir,
            "controlnet-depth-sd15",
            self.cfg["controlnet"]["depth"],
        )
        ip_adapter = _model_path_or_id(weights_dir, "ip-adapter", self.cfg["ip_adapter"]["weights"])
        ip_adapter_weight = self.cfg["ip_adapter"]["variant"]

        controlnets = [
            ControlNetModel.from_pretrained(softedge_model, torch_dtype=self.dtype),
            ControlNetModel.from_pretrained(depth_model, torch_dtype=self.dtype),
        ]
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            base_model,
            controlnet=controlnets,
            torch_dtype=self.dtype,
            safety_checker=None,
            requires_safety_checker=False,
        )
        pipe.load_ip_adapter(ip_adapter, subfolder="models", weight_name=ip_adapter_weight)
        pipe.to(self.device)
        if hasattr(pipe, "enable_vae_slicing"):
            pipe.enable_vae_slicing()
        if hasattr(pipe, "enable_vae_tiling"):
            pipe.enable_vae_tiling()
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
        return pipe

    def _steps_for_alpha(self, alpha: float) -> int:
        ptd = self.cfg.get("ptdiffusion", {})
        generation = self.cfg.get("generation", {})
        base_steps = int(generation.get("n_inference_steps", 50))
        direct = int(ptd.get("direct_transfer_steps", 15))
        decayed = int(ptd.get("decayed_transfer_steps", 10))
        async_ahead = int(ptd.get("async_ahead_steps", 5))
        exponent = float(ptd.get("exponent", 2.0))
        alpha_boost = round((direct + decayed + async_ahead) * (alpha ** exponent) / 4.0)
        return max(10, base_steps + alpha_boost)

    @staticmethod
    def _control_scales(alpha: float) -> list[float]:
        softedge = 0.45 + 0.55 * alpha
        depth = 0.30 + 0.35 * alpha
        return [softedge, depth]

    @staticmethod
    def _ip_adapter_scale(alpha: float) -> float:
        return 0.85 - 0.30 * alpha


def _model_path_or_id(weights_dir: Path, relative_dir: str, model_id: str) -> str:
    local = weights_dir / relative_dir
    return str(local) if local.exists() else model_id
