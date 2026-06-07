"""Training loop for the Hidden-Illusion Conditioner.

Owned by: Person B.
See WORKLOAD.md §3.2 steps 2–3.

Launched by `scripts/launch_student_train.sh` (8× A100 per run, up to 5
parallel hyperparam configurations).

CLI:
    accelerate launch -m src.student.train --config configs/student.yaml
"""

from __future__ import annotations

import argparse
import copy
import io
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from ..contracts import (
    TRIPLET_FRAMES,
    TRIPLET_REFERENCE_SIZE,
    TRIPLET_TARGET_SIZE,
    assert_flow_tensor,
    assert_structure_tensor,
)
from ..io_util import read_video_frames
from .diffusion import (
    call_unet_with_conditioning,
    decode_video_latents,
    encode_prompt,
    encode_video_latents,
    load_student_stack,
    predict_original_latents,
    prepare_ip_adapter_embeds,
    resize_video_tensor,
    torch_dtype_from_precision,
)
from .losses import total_loss

DEFAULT_CONFIG = Path("configs/student.yaml")


class EMAModel:
    """Exponential moving average over the trainable adapter weights."""

    def __init__(self, module: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = {
            name: parameter.detach().clone().float()
            for name, parameter in module.named_parameters()
            if parameter.requires_grad
        }

    @torch.no_grad()
    def update(self, module: torch.nn.Module) -> None:
        for name, parameter in module.named_parameters():
            if not parameter.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(parameter.detach().float(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {name: value.cpu() for name, value in self.shadow.items()}


def load_yaml(config_path: Path) -> dict[str, Any]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    for section in ("adapter", "train", "loss", "data", "generation", "base_model", "ip_adapter"):
        if section not in cfg:
            raise KeyError(f"Missing required student config section: {section}")
    return cfg


def make_triplet_dataloader(cfg: dict[str, Any]):
    """Build the production WebDataset dataloader for Contract 2 triplets."""

    import webdataset as wds
    from torch.utils.data import DataLoader

    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    shard_pattern = data_cfg["triplet_shards"]
    dataset = (
        wds.WebDataset(shard_pattern, shardshuffle=True)
        .shuffle(int(data_cfg.get("shuffle_buffer", 1024)))
        .map(_decode_webdataset_sample)
        .batched(int(train_cfg["batch_size"]), collation_fn=_collate_triplets, partial=False)
    )
    return DataLoader(dataset, batch_size=None, num_workers=int(train_cfg.get("num_workers", 8)))


def _decode_webdataset_sample(sample: dict[str, Any]) -> dict[str, Any]:
    key = sample.get("__key__", "")
    required = ("structure.pt", "flow.pt", "reference.jpg", "alpha.txt", "target.mp4")
    missing = [name for name in required if name not in sample]
    if missing:
        raise KeyError(
            f"Training shard sample {key!r} is missing {missing}. Regenerate data/training_triplets "
            "with the updated Person A data factory so each sample includes flow.pt."
        )

    structure = _load_torch_bytes(sample["structure.pt"])
    flow = _load_torch_bytes(sample["flow.pt"])
    reference = _decode_reference(sample["reference.jpg"])
    alpha = float(_as_text(sample["alpha.txt"]).strip())
    target = _decode_video_bytes(sample["target.mp4"])

    assert_structure_tensor(structure)
    assert_flow_tensor(flow, n_frames=structure.shape[0])
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0,1], got {alpha} for sample {key!r}")

    target = _normalize_triplet_target(target)
    structure = _normalize_structure_frames(structure)
    flow = _normalize_flow_frames(flow)
    return {
        "clip_id": str(key),
        "structure": structure,
        "flow": flow,
        "reference": reference,
        "alpha": torch.tensor(alpha, dtype=torch.float32),
        "target": target,
    }


def _load_torch_bytes(payload: bytes) -> torch.Tensor:
    return torch.load(io.BytesIO(payload), map_location="cpu")


def _as_text(payload: bytes | str) -> str:
    return payload.decode("utf-8") if isinstance(payload, bytes) else payload


def _decode_reference(payload: bytes) -> torch.Tensor:
    from PIL import Image
    import numpy as np

    with Image.open(io.BytesIO(payload)) as image:
        image = image.convert("RGB").resize(
            (TRIPLET_REFERENCE_SIZE, TRIPLET_REFERENCE_SIZE),
            Image.Resampling.LANCZOS,
        )
        arr = np.asarray(image, dtype="float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _decode_video_bytes(payload: bytes) -> torch.Tensor:
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mp4") as handle:
        handle.write(payload)
        handle.flush()
        return read_video_frames(handle.name, resolution=TRIPLET_TARGET_SIZE)


def _normalize_triplet_target(target: torch.Tensor) -> torch.Tensor:
    if target.shape[0] < TRIPLET_FRAMES:
        raise ValueError(f"target.mp4 must contain at least {TRIPLET_FRAMES} frames; got {target.shape[0]}")
    return target[:TRIPLET_FRAMES].contiguous()


def _normalize_structure_frames(structure: torch.Tensor) -> torch.Tensor:
    if structure.shape[0] < TRIPLET_FRAMES:
        raise ValueError(
            f"structure.pt must contain at least {TRIPLET_FRAMES} frames; got {structure.shape[0]}"
        )
    return structure[:TRIPLET_FRAMES].contiguous()


def _normalize_flow_frames(flow: torch.Tensor) -> torch.Tensor:
    if flow.shape[0] < TRIPLET_FRAMES - 1:
        raise ValueError(f"flow.pt must contain at least {TRIPLET_FRAMES - 1} flows; got {flow.shape[0]}")
    return flow[: TRIPLET_FRAMES - 1].contiguous()


def _collate_triplets(samples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "clip_id": [sample["clip_id"] for sample in samples],
        "structure": torch.stack([sample["structure"] for sample in samples]),
        "flow": torch.stack([sample["flow"] for sample in samples]),
        "reference": torch.stack([sample["reference"] for sample in samples]),
        "alpha": torch.stack([sample["alpha"] for sample in samples]),
        "target": torch.stack([sample["target"] for sample in samples]),
    }


def train(config_path: Path) -> None:
    """Main Accelerate/DDP training loop."""

    from accelerate import Accelerator
    from accelerate.utils import ProjectConfiguration, set_seed
    from torch.optim import AdamW
    from tqdm.auto import tqdm

    cfg = load_yaml(config_path)
    train_cfg = cfg["train"]
    generation_cfg = cfg["generation"]

    accelerator = Accelerator(
        gradient_accumulation_steps=int(train_cfg["grad_accum"]),
        mixed_precision=str(train_cfg["precision"]),
        project_config=ProjectConfiguration(project_dir=str(Path("outputs/student_ckpts"))),
    )
    set_seed(int(generation_cfg.get("seed", 42)), device_specific=True)

    device = accelerator.device
    torch_dtype = torch_dtype_from_precision(str(train_cfg["precision"]), device)
    stack = load_student_stack(cfg, device=device, torch_dtype=torch_dtype)
    dataloader = make_triplet_dataloader(cfg)
    optimizer = AdamW(
        stack.adapter.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.01)),
    )
    ema = EMAModel(stack.adapter, decay=float(train_cfg["ema_decay"]))

    stack.adapter, optimizer, dataloader = accelerator.prepare(stack.adapter, optimizer, dataloader)
    global_step = 0
    progress = tqdm(
        total=int(train_cfg["max_steps"]),
        disable=not accelerator.is_local_main_process,
        desc="student-train",
    )

    while global_step < int(train_cfg["max_steps"]):
        for batch in dataloader:
            if global_step >= int(train_cfg["max_steps"]):
                break
            with accelerator.accumulate(stack.adapter):
                loss_dict = training_step(stack, batch, cfg, device, torch_dtype)
                accelerator.backward(loss_dict["total"])
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(stack.adapter.parameters(), float(train_cfg.get("max_grad_norm", 1.0)))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            if accelerator.sync_gradients:
                unwrapped = accelerator.unwrap_model(stack.adapter)
                ema.update(unwrapped)
                global_step += 1
                progress.update(1)
                if accelerator.trackers:
                    accelerator.log(
                        {f"loss/{name}": value.detach().float() for name, value in loss_dict.items()},
                        step=global_step,
                    )
                if global_step % int(train_cfg["checkpoint_every"]) == 0:
                    _save_checkpoint(accelerator, stack.adapter, optimizer, ema, cfg, global_step)

    _save_checkpoint(accelerator, stack.adapter, optimizer, ema, cfg, global_step, final=True)
    progress.close()


def training_step(
    stack,
    batch: dict[str, Any],
    cfg: dict[str, Any],
    device: torch.device,
    torch_dtype: torch.dtype,
) -> dict[str, torch.Tensor]:
    train_cfg = cfg["train"]
    loss_cfg = cfg["loss"]

    target = batch["target"].to(device=device, dtype=torch_dtype)
    structure = batch["structure"].to(device=device, dtype=torch_dtype)
    flow = batch["flow"].to(device=device, dtype=torch.float32)
    reference = batch["reference"].to(device=device, dtype=torch_dtype)
    alpha = batch["alpha"].to(device=device, dtype=torch_dtype)

    resolution = int(train_cfg["resolution"])
    target = resize_video_tensor(target, resolution)
    structure = _resize_structure_tensor(structure, resolution)
    flow = _resize_training_flow(flow, resolution)

    latents = encode_video_latents(stack.vae, target, dtype=torch_dtype)
    noise = torch.randn_like(latents)
    timesteps = torch.randint(
        0,
        stack.noise_scheduler.config.num_train_timesteps,
        (latents.shape[0],),
        device=device,
        dtype=torch.long,
    )
    noisy_latents = stack.noise_scheduler.add_noise(latents, noise, timesteps)
    text_embeddings = encode_prompt(
        stack.pipe,
        [cfg.get("prompt", "a high quality image matching the reference domain")] * latents.shape[0],
        latents.shape[0],
        device,
    ).to(dtype=torch_dtype)
    ip_adapter_embeds = prepare_ip_adapter_embeds(stack.pipe, reference, device)
    residuals = stack.adapter(structure, alpha, timesteps)
    eps_pred = call_unet_with_conditioning(
        stack.unet,
        noisy_latents,
        timesteps,
        text_embeddings,
        residuals,
        ip_adapter_embeds,
    )

    x0_latents = predict_original_latents(noisy_latents, eps_pred, timesteps, stack.noise_scheduler)
    decoded = decode_video_latents(stack.vae, x0_latents.detach() if not _uses_decoded_grad(loss_cfg) else x0_latents)
    return total_loss(
        eps_pred=eps_pred,
        eps_target=noise,
        decoded=decoded,
        flow=flow,
        reference=reference,
        lambda_recon=float(loss_cfg.get("recon", 1.0)),
        lambda_temp=float(loss_cfg["temporal"]),
        lambda_ref=float(loss_cfg["ref"]),
    )


def _uses_decoded_grad(loss_cfg: dict[str, Any]) -> bool:
    return float(loss_cfg.get("temporal", 0.0)) > 0.0 or float(loss_cfg.get("ref", 0.0)) > 0.0


def _resize_structure_tensor(structure: torch.Tensor, resolution: int) -> torch.Tensor:
    bsz, frames, channels, height, width = structure.shape
    flat = structure.reshape(bsz * frames, channels, height, width)
    flat = F.interpolate(flat, size=(resolution, resolution), mode="bilinear", align_corners=False)
    return flat.reshape(bsz, frames, channels, resolution, resolution)


def _resize_training_flow(flow: torch.Tensor, resolution: int) -> torch.Tensor:
    bsz, transitions, channels, height, width = flow.shape
    flat = flow.reshape(bsz * transitions, channels, height, width)
    flat = F.interpolate(flat, size=(resolution, resolution), mode="bilinear", align_corners=False)
    flat[:, 0].mul_(resolution / width)
    flat[:, 1].mul_(resolution / height)
    return flat.reshape(bsz, transitions, channels, resolution, resolution)


def _save_checkpoint(
    accelerator,
    adapter: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    ema: EMAModel,
    cfg: dict[str, Any],
    step: int,
    final: bool = False,
) -> None:
    if not accelerator.is_main_process:
        return
    output_dir = Path(cfg["train"].get("checkpoint_dir", "outputs/student_ckpts"))
    output_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(adapter)
    payload = {
        "step": step,
        "adapter": unwrapped.state_dict(),
        "ema_adapter": _ema_to_full_state_dict(unwrapped, ema),
        "optimizer": optimizer.state_dict(),
        "config": copy.deepcopy(cfg),
    }
    name = "best.pt" if final else f"step_{step:08d}.pt"
    torch.save(payload, output_dir / name)
    if final:
        torch.save(payload, output_dir / "last.pt")


def _ema_to_full_state_dict(module: torch.nn.Module, ema: EMAModel) -> dict[str, torch.Tensor]:
    state = module.state_dict()
    out = {}
    for name, value in state.items():
        out[name] = ema.shadow.get(name, value.detach().float()).to(dtype=value.dtype).cpu()
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = p.parse_args()
    train(args.config)


if __name__ == "__main__":
    main()
