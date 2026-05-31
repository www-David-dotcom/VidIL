"""PyTorch AdaIN model pieces.

Architecture follows the public PyTorch AdaIN implementation by
naoto0804/pytorch-AdaIN, which ports the AdaIN baseline to PyTorch.
Weights are expected at weights/adain/{decoder.pth,vgg_normalised.pth}.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

ADAIN_RELEASE_URL = "https://github.com/naoto0804/pytorch-AdaIN/releases/tag/v0.0.0"


def calc_mean_std(feat: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    size = feat.size()
    if len(size) != 4:
        raise ValueError(f"Expected 4D feature tensor, got {size}")
    batch, channels = size[:2]
    feat_var = feat.view(batch, channels, -1).var(dim=2) + eps
    feat_std = feat_var.sqrt().view(batch, channels, 1, 1)
    feat_mean = feat.view(batch, channels, -1).mean(dim=2).view(batch, channels, 1, 1)
    return feat_mean, feat_std


def adaptive_instance_normalization(content_feat: torch.Tensor, style_feat: torch.Tensor) -> torch.Tensor:
    if content_feat.size()[:2] != style_feat.size()[:2]:
        raise ValueError("Content and style features must have matching batch/channel dims.")
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat)
    content_mean, content_std = calc_mean_std(content_feat)
    normalized = (content_feat - content_mean.expand(size)) / content_std.expand(size)
    return normalized * style_std.expand(size) + style_mean.expand(size)


def build_decoder() -> nn.Sequential:
    return nn.Sequential(
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 256, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 128, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 64, (3, 3)),
        nn.ReLU(),
        nn.Upsample(scale_factor=2, mode="nearest"),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 3, (3, 3)),
    )


def build_vgg() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 3, (1, 1)),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(3, 64, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 64, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(64, 128, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 128, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(128, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 256, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(256, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.MaxPool2d((2, 2), (2, 2), (0, 0), ceil_mode=True),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
        nn.ReflectionPad2d((1, 1, 1, 1)),
        nn.Conv2d(512, 512, (3, 3)),
        nn.ReLU(),
    )


def require_adain_weights(weights_dir: Path) -> tuple[Path, Path]:
    adain_dir = weights_dir / "adain"
    decoder = adain_dir / "decoder.pth"
    vgg_candidates = [adain_dir / "vgg_normalised.pth", adain_dir / "vgg_normalized.pth"]
    vgg = next((path for path in vgg_candidates if path.exists()), None)
    if not decoder.exists() or vgg is None:
        raise FileNotFoundError(
            "AdaIN weights are missing. Download decoder.pth and vgg_normalised.pth "
            f"from {ADAIN_RELEASE_URL} and place them under {adain_dir}."
        )
    return decoder, vgg


def load_adain_models(
    weights_dir: Path,
    device: str,
) -> tuple[nn.Sequential, nn.Sequential]:
    decoder_path, vgg_path = require_adain_weights(weights_dir)
    decoder = build_decoder()
    vgg = build_vgg()
    decoder.load_state_dict(torch.load(decoder_path, map_location=device))
    vgg.load_state_dict(torch.load(vgg_path, map_location=device))
    vgg = nn.Sequential(*list(vgg.children())[:31])
    decoder.eval().to(device)
    vgg.eval().to(device)
    for param in vgg.parameters():
        param.requires_grad = False
    for param in decoder.parameters():
        param.requires_grad = False
    return vgg, decoder


def style_transfer(
    vgg: nn.Sequential,
    decoder: nn.Sequential,
    content: torch.Tensor,
    style: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    content_feat = vgg(content)
    style_feat = vgg(style)
    feat = adaptive_instance_normalization(content_feat, style_feat)
    feat = feat * alpha + content_feat * (1.0 - alpha)
    return decoder(feat)
