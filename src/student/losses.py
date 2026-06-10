"""Loss functions for student training.

Owned by: Person B.
See WORKLOAD.md §3.2 step 2.

Total loss:
    L = L_recon + λ_temp · L_temporal + λ_ref · L_ref
"""

from __future__ import annotations

from functools import lru_cache

import torch
import torch.nn.functional as F

from ..contracts import WEIGHTS_ROOT
from ..flow import softmax_splat_warp

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CLIP_INPUT_SIZE = 224


def recon_loss(
    eps_pred: torch.Tensor,
    eps_target: torch.Tensor,
) -> torch.Tensor:
    """Standard ε-prediction MSE against teacher latents."""

    if eps_pred.shape != eps_target.shape:
        raise ValueError(
            f"eps_pred and eps_target must have identical shapes; got "
            f"{tuple(eps_pred.shape)} and {tuple(eps_target.shape)}"
        )
    return F.mse_loss(eps_pred.float(), eps_target.float())


def temporal_loss(
    decoded: torch.Tensor,
    flow: torch.Tensor,
) -> torch.Tensor:
    """Warping loss: penalize ‖y_{t+1} − W(y_t, flow_t)‖₁."""

    if decoded.ndim != 5 or decoded.shape[2] != 3:
        raise ValueError(f"decoded must be (B,T,3,H,W); got {tuple(decoded.shape)}")
    if flow.ndim != 5 or flow.shape[2] != 2:
        raise ValueError(f"flow must be (B,T-1,2,H,W); got {tuple(flow.shape)}")

    batch_size, n_frames, _, height, width = decoded.shape
    if n_frames < 2:
        return decoded.new_zeros(())
    if flow.shape[0] != batch_size or flow.shape[1] != n_frames - 1:
        raise ValueError(
            f"flow batch/time dims must be (B,T-1)=({batch_size},{n_frames - 1}); "
            f"got {tuple(flow.shape[:2])}"
        )

    flow = _resize_flow(flow.to(device=decoded.device, dtype=decoded.dtype), height, width)
    warped_frames = []
    for t in range(n_frames - 1):
        warped_frames.append(softmax_splat_warp(decoded[:, t], flow[:, t]).to(decoded.dtype))
    warped = torch.stack(warped_frames, dim=1)
    return F.l1_loss(warped, decoded[:, 1:])


def reference_loss(
    decoded: torch.Tensor,
    reference: torch.Tensor,
    encoder_name: str = "openai/clip-vit-large-patch14",
) -> torch.Tensor:
    """1 − cosine similarity between CLIP embeddings of output frames and ref."""

    if decoded.ndim != 5 or decoded.shape[2] != 3:
        raise ValueError(f"decoded must be (B,T,3,H,W); got {tuple(decoded.shape)}")
    if reference.ndim != 4 or reference.shape[1] != 3:
        raise ValueError(f"reference must be (B,3,H,W); got {tuple(reference.shape)}")
    if decoded.shape[0] != reference.shape[0]:
        raise ValueError(
            f"decoded and reference batch sizes must match; got {decoded.shape[0]} and {reference.shape[0]}"
        )

    batch_size, n_frames = decoded.shape[:2]
    device = decoded.device
    clip = _load_clip_image_model(encoder_name, str(device))
    model = clip["model"]
    processor = clip["processor"]

    flat_frames = decoded.reshape(batch_size * n_frames, 3, decoded.shape[-2], decoded.shape[-1])
    flat_refs = reference[:, None].expand(batch_size, n_frames, *reference.shape[1:])
    flat_refs = flat_refs.reshape(batch_size * n_frames, 3, reference.shape[-2], reference.shape[-1])

    frame_features = _encode_clip_tensor_images(flat_frames, model, processor, encoder_name)
    with torch.no_grad():
        ref_features = _encode_clip_tensor_images(flat_refs, model, processor, encoder_name)
    scores = (frame_features * ref_features).sum(dim=-1)
    return 1.0 - scores.mean()


def total_loss(
    eps_pred: torch.Tensor,
    eps_target: torch.Tensor,
    decoded: torch.Tensor,
    flow: torch.Tensor,
    reference: torch.Tensor,
    lambda_recon: float = 1.0,
    lambda_temp: float = 0.5,
    lambda_ref: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Combined loss; returns a dict with each component for logging."""

    recon = recon_loss(eps_pred, eps_target)
    temp = temporal_loss(decoded, flow) if lambda_temp else recon.new_zeros(())
    ref = reference_loss(decoded, reference) if lambda_ref else recon.new_zeros(())
    total = float(lambda_recon) * recon + float(lambda_temp) * temp + float(lambda_ref) * ref
    return {"recon": recon, "temporal": temp, "ref": ref, "total": total}


def _resize_flow(flow: torch.Tensor, height: int, width: int) -> torch.Tensor:
    flow_h, flow_w = flow.shape[-2:]
    if (flow_h, flow_w) == (height, width):
        return flow

    flat = flow.reshape(flow.shape[0] * flow.shape[1], 2, flow_h, flow_w)
    resized = F.interpolate(flat, size=(height, width), mode="bilinear", align_corners=False)
    resized[:, 0].mul_(width / flow_w)
    resized[:, 1].mul_(height / flow_h)
    return resized.reshape(flow.shape[0], flow.shape[1], 2, height, width)


@lru_cache(maxsize=2)
def _load_clip_image_model(encoder_name: str, device: str) -> dict[str, object]:
    try:
        from transformers import CLIPImageProcessor, CLIPModel
    except ImportError as exc:
        raise ImportError(
            "reference_loss requires transformers with CLIPModel. Run `uv sync` on the cluster."
        ) from exc

    local = WEIGHTS_ROOT / "clip-vit-l"
    source = str(local) if local.exists() else encoder_name
    processor = CLIPImageProcessor.from_pretrained(source)
    model = CLIPModel.from_pretrained(source).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return {"processor": processor, "model": model}


def _encode_clip_tensor_images(
    images: torch.Tensor,
    model,
    processor,
    encoder_name: str,
) -> torch.Tensor:
    _ = encoder_name
    crop_size = getattr(processor, "crop_size", None) or {"height": CLIP_INPUT_SIZE, "width": CLIP_INPUT_SIZE}
    if isinstance(crop_size, dict):
        size = (int(crop_size.get("height", CLIP_INPUT_SIZE)), int(crop_size.get("width", CLIP_INPUT_SIZE)))
    else:
        size = (int(crop_size), int(crop_size))

    x = F.interpolate(images.float().clamp(0.0, 1.0), size=size, mode="bicubic", align_corners=False)
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    x = (x - mean) / std
    model_dtype = next(model.parameters()).dtype
    x = x.to(dtype=model_dtype)
    features = model.get_image_features(pixel_values=x)
    return F.normalize(features.float(), dim=-1)
