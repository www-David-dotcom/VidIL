"""Single-call student inference.

Owned by: Person B.
See WORKLOAD.md §3.2 step 4.

Target wall-time: < 30 s for a 10-second clip on one A100.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
import yaml

from ..contracts import METHOD_STUDENT, OutputSidecar, TRIPLET_FRAMES, TRIPLET_REFERENCE_SIZE
from ..io_util import read_image, resolve_device, write_video_frames
from ..structure import build_structure_stack
from .diffusion import (
    call_unet_with_conditioning,
    decode_video_latents,
    encode_prompt,
    load_adapter_checkpoint,
    load_student_stack,
    prepare_ip_adapter_embeds,
    torch_dtype_from_precision,
)

DEFAULT_CONFIG = Path("configs/student.yaml")


def run_student(
    source_video: Path,
    reference_image: Path,
    prompt: str,
    alpha: float,
    output_path: Path,
    seed: int = 42,
    config_path: Path | None = None,
    checkpoint_path: Path | None = None,
) -> OutputSidecar:
    """Run the trained student on one (source, reference) pair.

    Writes:
        output_path                       — H.264 mp4.
        output_path.with_suffix('.json')  — OutputSidecar JSON.
    """

    source_video = Path(source_video)
    reference_image = Path(reference_image)
    output_path = Path(output_path)
    _validate_inputs(source_video, reference_image, alpha, checkpoint_path)

    started = time.perf_counter()
    cfg = _load_config(config_path)
    train_cfg = cfg["train"]
    generation_cfg = cfg["generation"]
    resolution = int(train_cfg["resolution"])
    fps = int(generation_cfg["fps"])
    chunk_frames = int(train_cfg.get("n_frames", TRIPLET_FRAMES))
    prompt = prompt or cfg.get("prompt", "a high quality image matching the reference domain")

    device = resolve_device(str(cfg.get("device", "cuda")))
    torch_dtype = torch_dtype_from_precision(str(train_cfg["precision"]), device)
    stack = load_student_stack(cfg, device=device, torch_dtype=torch_dtype)
    load_adapter_checkpoint(stack.adapter, Path(checkpoint_path), map_location=device, use_ema=True)
    stack.adapter.eval()

    structure = build_structure_stack(source_video, resolution=resolution, device=str(device))
    reference = read_image(reference_image, size=TRIPLET_REFERENCE_SIZE).unsqueeze(0).to(
        device=device,
        dtype=torch_dtype,
    )

    with torch.inference_mode():
        chunks = []
        for chunk_index, chunk in enumerate(_iter_structure_chunks(structure, chunk_frames)):
            frames = _generate_chunk(
                stack=stack,
                structure=chunk.to(device=device, dtype=torch_dtype),
                reference=reference,
                prompt=prompt,
                alpha=float(alpha),
                seed=seed + chunk_index,
                cfg=cfg,
                device=device,
                torch_dtype=torch_dtype,
            )
            chunks.append(frames.cpu())
    video = torch.cat(chunks, dim=0)[: structure.shape[0]]
    write_video_frames(video, output_path, fps=fps)

    sidecar = OutputSidecar(
        eval_pair_id=output_path.stem,
        method=METHOD_STUDENT,
        alpha=float(alpha),
        source_video_path=str(source_video),
        reference_image_path=str(reference_image),
        prompt=prompt,
        seed=seed,
        n_frames=int(video.shape[0]),
        fps=fps,
        resolution=resolution,
        elapsed_seconds=time.perf_counter() - started,
        notes=f"checkpoint={checkpoint_path}; chunk_frames={chunk_frames}",
    )
    output_path.with_suffix(".json").write_text(sidecar.to_json(), encoding="utf-8")
    return sidecar


def _validate_inputs(
    source_video: Path,
    reference_image: Path,
    alpha: float,
    checkpoint_path: Path | None,
) -> None:
    if not source_video.exists():
        raise FileNotFoundError(f"Source video not found: {source_video}")
    if not reference_image.exists():
        raise FileNotFoundError(f"Reference image not found: {reference_image}")
    if checkpoint_path is None:
        raise ValueError("Student inference requires --checkpoint pointing to outputs/student_ckpts/best.pt")
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f"Student checkpoint not found: {checkpoint_path}")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0,1], got {alpha}")


def _load_config(config_path: Path | None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    for section in ("adapter", "train", "generation", "base_model", "ip_adapter"):
        if section not in cfg:
            raise KeyError(f"Missing required student config section: {section}")
    return cfg


def _iter_structure_chunks(structure: torch.Tensor, chunk_frames: int):
    if chunk_frames <= 0:
        raise ValueError(f"chunk frame count must be positive; got {chunk_frames}")
    n_frames = structure.shape[0]
    for start in range(0, n_frames, chunk_frames):
        chunk = structure[start : start + chunk_frames]
        if chunk.shape[0] < chunk_frames:
            pad = chunk[-1:].expand(chunk_frames - chunk.shape[0], -1, -1, -1)
            chunk = torch.cat([chunk, pad], dim=0)
        yield chunk.contiguous()


def _generate_chunk(
    stack,
    structure: torch.Tensor,
    reference: torch.Tensor,
    prompt: str,
    alpha: float,
    seed: int,
    cfg: dict[str, Any],
    device: torch.device,
    torch_dtype: torch.dtype,
) -> torch.Tensor:
    generation_cfg = cfg["generation"]
    resolution = int(cfg["train"]["resolution"])
    n_frames = structure.shape[0]
    latent_h = resolution // 8
    latent_w = resolution // 8
    scheduler = stack.inference_scheduler
    scheduler.set_timesteps(int(generation_cfg["n_inference_steps"]), device=device)

    generator = torch.Generator(device=device.type if device.type == "cuda" else "cpu").manual_seed(seed)
    latents = torch.randn(
        (1, 4, n_frames, latent_h, latent_w),
        generator=generator,
        device=device,
        dtype=torch_dtype,
    )
    if hasattr(scheduler, "init_noise_sigma"):
        latents = latents * scheduler.init_noise_sigma

    text_embeddings = encode_prompt(stack.pipe, prompt, batch_size=1, device=device).to(dtype=torch_dtype)
    ip_adapter_embeds = prepare_ip_adapter_embeds(stack.pipe, reference, device)
    alpha_tensor = torch.tensor([alpha], device=device, dtype=torch_dtype)
    structure_batch = structure.unsqueeze(0)

    for timestep in scheduler.timesteps:
        timestep_batch = timestep.reshape(1).to(device=device) if torch.is_tensor(timestep) else torch.tensor([timestep], device=device)
        residuals = stack.adapter(structure_batch, alpha_tensor, timestep_batch)
        noise_pred = call_unet_with_conditioning(
            stack.unet,
            latents,
            timestep,
            text_embeddings,
            residuals,
            ip_adapter_embeds,
        )
        latents = scheduler.step(noise_pred, timestep, latents).prev_sample

    decoded = decode_video_latents(stack.vae, latents)
    return decoded.squeeze(0)
