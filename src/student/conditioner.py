"""Hidden-Illusion Conditioner — the trained adapter.

Owned by: Person B.
See WORKLOAD.md §3.2 step 1.

Architecture (UNet + motion adapter frozen; only this adapter trains):
    - Encoder: 3 conv blocks + 1 transformer block, maps
        5-channel S(x_t) -> per-timestep residuals injected into the
        SD 1.5 UNet's encoder blocks (ControlNet-style addition).
    - Reference path: frozen h94/IP-Adapter cross-attention.
    - Hiddenness α: FiLM modulation (single MLP α -> (γ, β) per block).

The default config trains ~8.6M parameters; the encoder can be widened toward
the originally-planned ~120M capacity via config once training data is ample.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..contracts import N_STRUCTURE_CHANNELS


@dataclass(frozen=True)
class ConditionerOutput:
    """ControlNet-style residuals produced by the student adapter."""

    down_block_residuals: tuple[torch.Tensor, ...]
    mid_block_residual: torch.Tensor

    def as_tuple(self) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        return self.down_block_residuals, self.mid_block_residual


class ConvBlock(nn.Module):
    """Stride-aware Conv/GN/SiLU block used by the structure encoder."""

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        groups = min(32, out_channels)
        while out_channels % groups != 0:
            groups -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
            nn.GroupNorm(groups, out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalTransformer(nn.Module):
    """Transformer over the time axis at each spatial location."""

    def __init__(self, dim: int, n_blocks: int) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=max(1, min(8, dim // 64)),
                dim_feedforward=dim * 4,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_blocks)
        )

    def forward(self, x: torch.Tensor, batch_size: int, n_frames: int) -> torch.Tensor:
        if not self.blocks:
            return x
        _, channels, height, width = x.shape
        seq = x.reshape(batch_size, n_frames, channels, height, width)
        seq = seq.permute(0, 3, 4, 1, 2).reshape(batch_size * height * width, n_frames, channels)
        for block in self.blocks:
            seq = block(seq)
        seq = seq.reshape(batch_size, height, width, n_frames, channels).permute(0, 3, 4, 1, 2)
        return seq.reshape(batch_size * n_frames, channels, height, width)


class HiddenIllusionConditioner(nn.Module):
    """Motion-aware ControlNet-style adapter for the student model.

    Args:
        in_channels: number of input structure channels (must equal
            N_STRUCTURE_CHANNELS from contracts).
        hidden_dim: width of internal feature maps.
        n_conv_blocks: number of stride-2 conv blocks after the latent stem.
        n_transformer_blocks: number of motion-aware transformer blocks.
        film_alpha: whether to FiLM-modulate by the α scalar.
        residual_specs: ``(channels, feature_level)`` entries matching SD 1.5's
            12 ControlNet-style down-block residual slots. Feature level 0 is the
            latent resolution, level 1 is half latent resolution, etc.
        mid_block_channels: channel width of the UNet mid-block residual.
        latent_downsample_factor: input structure is resized by this factor before
            residual generation; SD 1.5 VAE uses factor 8.
    """

    def __init__(
        self,
        in_channels: int = N_STRUCTURE_CHANNELS,
        hidden_dim: int = 320,
        n_conv_blocks: int = 3,
        n_transformer_blocks: int = 1,
        film_alpha: bool = True,
        residual_specs: tuple[tuple[int, int], ...] = (
            (320, 0), (320, 0), (320, 0),
            (320, 1), (640, 1), (640, 1),
            (640, 2), (1280, 2), (1280, 2),
            (1280, 3), (1280, 3), (1280, 3),
        ),
        mid_block_channels: int = 1280,
        latent_downsample_factor: int = 8,
    ) -> None:
        super().__init__()
        if in_channels != N_STRUCTURE_CHANNELS:
            raise ValueError(
                f"Adapter input must match contract: got {in_channels}, "
                f"expected {N_STRUCTURE_CHANNELS}"
            )
        if n_conv_blocks < 1:
            raise ValueError("n_conv_blocks must be at least 1")
        if latent_downsample_factor < 1:
            raise ValueError("latent_downsample_factor must be positive")
        if not residual_specs:
            raise ValueError("residual_specs must not be empty")
        max_level = max(level for _, level in residual_specs)
        if max_level < 0:
            raise ValueError("residual_specs feature levels must be non-negative")

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.n_conv_blocks = n_conv_blocks
        self.n_transformer_blocks = n_transformer_blocks
        self.film_alpha = film_alpha
        self.residual_specs = tuple((int(channels), int(level)) for channels, level in residual_specs)
        self.mid_block_channels = int(mid_block_channels)
        self.latent_downsample_factor = int(latent_downsample_factor)
        self.n_feature_levels = max(max_level + 1, n_conv_blocks + 1)

        self.stem = ConvBlock(in_channels, hidden_dim, stride=1)
        self.conv_blocks = nn.ModuleList(
            ConvBlock(hidden_dim, hidden_dim, stride=2) for _ in range(n_conv_blocks)
        )
        self.temporal = TemporalTransformer(hidden_dim, n_transformer_blocks)

        self.residual_projections = nn.ModuleList(
            nn.Conv2d(hidden_dim, channels, kernel_size=1) for channels, _ in self.residual_specs
        )
        self.mid_projection = nn.Conv2d(hidden_dim, self.mid_block_channels, kernel_size=1)

        self.alpha_time_mlp = nn.Sequential(
            nn.Linear(1 + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.n_feature_levels * hidden_dim * 2),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        self._init_residual_layers()

    def _init_residual_layers(self) -> None:
        for projection in [*self.residual_projections, self.mid_projection]:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)

    def forward(
        self,
        structure: torch.Tensor,
        alpha: torch.Tensor,
        timestep: torch.Tensor,
    ) -> ConditionerOutput:
        """Return residual tensors to inject into the frozen UNet encoder."""

        batch_size, n_frames, height, width = self._validate_inputs(structure, alpha, timestep)
        dtype = next(self.parameters()).dtype
        structure = structure.to(dtype=dtype)
        alpha = alpha.to(device=structure.device, dtype=dtype).flatten()
        alpha = alpha.expand(batch_size) if alpha.numel() == 1 else alpha.reshape(batch_size)
        timestep = timestep.to(device=structure.device).flatten()
        timestep = timestep.expand(batch_size) if timestep.numel() == 1 else timestep.reshape(batch_size)

        latent_h = max(1, height // self.latent_downsample_factor)
        latent_w = max(1, width // self.latent_downsample_factor)
        flat = structure.reshape(batch_size * n_frames, self.in_channels, height, width)
        flat = F.interpolate(flat, size=(latent_h, latent_w), mode="bilinear", align_corners=False)

        features = self._encode_features(flat)
        features[-1] = self.temporal(features[-1], batch_size=batch_size, n_frames=n_frames)

        gammas, betas = self._film_parameters(alpha, timestep)
        conditioned = [
            self._apply_film(feat, gammas[idx], betas[idx], batch_size, n_frames)
            for idx, feat in enumerate(features)
        ]

        residuals = []
        for projection, (_, level) in zip(self.residual_projections, self.residual_specs, strict=True):
            residual = projection(conditioned[level])
            residuals.append(_to_video_residual(residual, batch_size, n_frames))

        mid = self.mid_projection(conditioned[-1])
        mid = _to_video_residual(mid, batch_size, n_frames)
        return ConditionerOutput(tuple(residuals), mid)

    def _encode_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = [self.stem(x)]
        x = features[0]
        for block in self.conv_blocks:
            x = block(x)
            features.append(x)
        while len(features) < self.n_feature_levels:
            x = F.avg_pool2d(x, kernel_size=2, stride=2, ceil_mode=True)
            features.append(x)
        return features[: self.n_feature_levels]

    def _validate_inputs(
        self,
        structure: torch.Tensor,
        alpha: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[int, int, int, int]:
        if structure.ndim != 5:
            raise ValueError(f"structure must be (B,T,C,H,W); got {tuple(structure.shape)}")
        batch_size, n_frames, channels, height, width = structure.shape
        if channels != self.in_channels:
            raise ValueError(f"structure channel dim must be {self.in_channels}; got {channels}")
        if height < self.latent_downsample_factor or width < self.latent_downsample_factor:
            raise ValueError(
                f"structure spatial size {(height, width)} is too small for latent_downsample_factor "
                f"{self.latent_downsample_factor}"
            )
        if alpha.numel() not in {1, batch_size}:
            raise ValueError(f"alpha must have one value or B={batch_size} values; got {tuple(alpha.shape)}")
        if timestep.numel() not in {1, batch_size}:
            raise ValueError(
                f"timestep must have one value or B={batch_size} values; got {tuple(timestep.shape)}"
            )
        alpha_values = alpha.detach().float()
        if float(alpha_values.min()) < 0.0 or float(alpha_values.max()) > 1.0:
            raise ValueError("alpha values must be in [0, 1]")
        return batch_size, n_frames, height, width

    def _film_parameters(
        self,
        alpha: torch.Tensor,
        timestep: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.film_alpha:
            zeros = torch.zeros(
                self.n_feature_levels,
                alpha.shape[0],
                self.hidden_dim,
                device=alpha.device,
                dtype=alpha.dtype,
            )
            return zeros, zeros

        if timestep.numel() == 1 and alpha.numel() > 1:
            timestep = timestep.expand(alpha.numel())
        time_emb = timestep_embedding(timestep.reshape(-1), self.hidden_dim).to(dtype=alpha.dtype)
        time_emb = self.time_mlp(time_emb)
        cond = torch.cat([alpha.reshape(-1, 1), time_emb], dim=1)
        film = self.alpha_time_mlp(cond)
        film = film.reshape(alpha.shape[0], self.n_feature_levels, 2, self.hidden_dim)
        gammas = film[:, :, 0].permute(1, 0, 2).contiguous()
        betas = film[:, :, 1].permute(1, 0, 2).contiguous()
        return gammas, betas

    @staticmethod
    def _apply_film(
        feat: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        batch_size: int,
        n_frames: int,
    ) -> torch.Tensor:
        gamma = gamma.repeat_interleave(n_frames, dim=0).unsqueeze(-1).unsqueeze(-1)
        beta = beta.repeat_interleave(n_frames, dim=0).unsqueeze(-1).unsqueeze(-1)
        return feat * (1.0 + gamma) + beta


def _to_video_residual(residual: torch.Tensor, batch_size: int, n_frames: int) -> torch.Tensor:
    residual = residual.reshape(batch_size, n_frames, residual.shape[1], residual.shape[2], residual.shape[3])
    return residual.permute(0, 2, 1, 3, 4).contiguous()


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10_000) -> torch.Tensor:
    """Sinusoidal timestep embeddings matching diffusion-model convention."""

    if timesteps.ndim != 1:
        timesteps = timesteps.reshape(-1)
    half = dim // 2
    max_period_tensor = torch.tensor(float(max_period), device=timesteps.device, dtype=torch.float32)
    freqs = torch.exp(
        -torch.arange(half, device=timesteps.device, dtype=torch.float32)
        * torch.log(max_period_tensor)
        / max(half, 1)
    )
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb
