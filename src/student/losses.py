"""Loss functions for student training.

Owned by: Person B.
See WORKLOAD.md §3.2 step 2.

Total loss:
    L = L_recon + λ_temp · L_temporal + λ_ref · L_ref
"""

from __future__ import annotations

import torch


def recon_loss(
    eps_pred: torch.Tensor,
    eps_target: torch.Tensor,
) -> torch.Tensor:
    """Standard ε-prediction MSE against teacher latents."""
    raise NotImplementedError("Person B: WORKLOAD.md §3.2 step 2.")


def temporal_loss(
    decoded: torch.Tensor,        # (B, T, 3, H, W) decoded student frames
    flow: torch.Tensor,           # (B, T-1, 2, H, W) flow precomputed by Person A
) -> torch.Tensor:
    """Warping loss: penalize ‖y_{t+1} − W(y_t, flow_t)‖₁."""
    raise NotImplementedError("Person B: WORKLOAD.md §3.2 step 2.")


def reference_loss(
    decoded: torch.Tensor,        # (B, T, 3, H, W)
    reference: torch.Tensor,      # (B, 3, H_ref, W_ref)
    encoder_name: str = "openai/clip-vit-large-patch14",
) -> torch.Tensor:
    """1 − cosine similarity between CLIP embeddings of output frames and ref."""
    raise NotImplementedError("Person B: WORKLOAD.md §3.2 step 2.")


def total_loss(
    eps_pred: torch.Tensor,
    eps_target: torch.Tensor,
    decoded: torch.Tensor,
    flow: torch.Tensor,
    reference: torch.Tensor,
    lambda_temp: float = 0.5,
    lambda_ref: float = 0.1,
) -> dict[str, torch.Tensor]:
    """Combined loss; returns a dict with each component for logging."""
    raise NotImplementedError("Person B: WORKLOAD.md §3.2 step 2.")
