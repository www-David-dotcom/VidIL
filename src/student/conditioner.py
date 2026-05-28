"""Hidden-Illusion Conditioner — the trained adapter.

Owned by: Person B.
See WORKLOAD.md §3.2 step 1.

Architecture (~120M trainable params, UNet + motion adapter frozen):
    - Encoder: 3 conv blocks + 1 transformer block, maps
        5-channel S(x_t) -> per-timestep residuals injected into the
        SD 1.5 UNet's encoder blocks (ControlNet-style addition).
    - Reference path: frozen h94/IP-Adapter cross-attention.
    - Hiddenness α: FiLM modulation (single MLP α -> (γ, β) per block).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..contracts import N_STRUCTURE_CHANNELS


class HiddenIllusionConditioner(nn.Module):
    """Lightweight motion-aware ControlNet-style adapter.

    Args:
        in_channels: number of input structure channels (must equal
            N_STRUCTURE_CHANNELS from contracts).
        hidden_dim: width of internal feature maps.
        n_conv_blocks: number of conv blocks in the encoder.
        n_transformer_blocks: number of motion-aware transformer blocks.
        film_alpha: whether to FiLM-modulate by the α scalar.
    """

    def __init__(
        self,
        in_channels: int = N_STRUCTURE_CHANNELS,
        hidden_dim: int = 320,
        n_conv_blocks: int = 3,
        n_transformer_blocks: int = 1,
        film_alpha: bool = True,
    ) -> None:
        super().__init__()
        assert in_channels == N_STRUCTURE_CHANNELS, (
            f"Adapter input must match contract: got {in_channels}, "
            f"expected {N_STRUCTURE_CHANNELS}"
        )
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.n_conv_blocks = n_conv_blocks
        self.n_transformer_blocks = n_transformer_blocks
        self.film_alpha = film_alpha
        # Person B: implement the actual layers here.

    def forward(
        self,
        structure: torch.Tensor,   # (B, T, 5, H, W)
        alpha: torch.Tensor,       # (B,) in [0, 1]
        timestep: torch.Tensor,    # (B,)
    ) -> list[torch.Tensor]:
        """Return per-block residual tensors to inject into the UNet encoder."""
        raise NotImplementedError(
            "Person B: implement per WORKLOAD.md §3.2 step 1."
        )
