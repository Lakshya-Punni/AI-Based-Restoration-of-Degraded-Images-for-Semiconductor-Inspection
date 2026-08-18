"""Original lightweight range-aware restoration network."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _groups(channels: int) -> int:
    for candidate in (8, 4, 2):
        if channels % candidate == 0:
            return candidate
    return 1


class ChannelGate(nn.Module):
    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)


class EfficientResidualBlock(nn.Module):
    """Depthwise spatial mixing, pointwise channel mixing, and channel gating."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(_groups(channels), channels),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, channels * 2, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels * 2, channels, 1),
            ChannelGate(channels),
        )
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.scale * self.body(x)


class MultiScaleContext(nn.Module):
    """Parallel dilated depthwise filters capture local and wider structures."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(_groups(channels), channels)
        self.local = nn.Conv2d(channels, channels, 3, padding=1, groups=channels)
        self.mid = nn.Conv2d(
            channels, channels, 3, padding=2, dilation=2, groups=channels
        )
        self.wide = nn.Conv2d(
            channels, channels, 3, padding=3, dilation=3, groups=channels
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 3, channels, 1),
            nn.SiLU(inplace=True),
            ChannelGate(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.norm(x)
        return x + self.fuse(torch.cat([self.local(z), self.mid(z), self.wide(z)], 1))


class RangeAwareRestorationNet(nn.Module):
    """Joint denoising and 2x SR with lossless range-aware input encoding.

    The official NoisyLR arrays can exceed [0, 1]. The range-aware stem receives
    the raw image, its physically displayable component, and the signed overflow.
    No information is discarded before feature extraction.
    """

    def __init__(
        self,
        base_channels: int = 32,
        shallow_blocks: int = 4,
        deep_blocks: int = 4,
        range_aware: bool = True,
        correction_scale: float = 0.5,
        scale: int = 2,
    ) -> None:
        super().__init__()
        if scale != 2:
            raise ValueError("This implementation currently supports scale=2 only.")
        self.range_aware = range_aware
        self.correction_scale = correction_scale
        input_channels = 3 if range_aware else 1
        deep_channels = base_channels * 2

        self.stem = nn.Conv2d(input_channels, base_channels, 3, padding=1)
        self.shallow = nn.Sequential(
            *[EfficientResidualBlock(base_channels) for _ in range(shallow_blocks)]
        )
        self.down = nn.Sequential(
            nn.GroupNorm(_groups(base_channels), base_channels),
            nn.Conv2d(base_channels, deep_channels, 3, stride=2, padding=1),
            nn.SiLU(inplace=True),
        )
        self.deep = nn.Sequential(
            MultiScaleContext(deep_channels),
            *[EfficientResidualBlock(deep_channels) for _ in range(deep_blocks)],
        )
        self.up_project = nn.Conv2d(deep_channels, base_channels, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            EfficientResidualBlock(base_channels),
        )
        self.reconstruction = nn.Sequential(
            nn.GroupNorm(_groups(base_channels), base_channels),
            nn.Conv2d(base_channels, base_channels * 4, 3, padding=1),
            nn.PixelShuffle(2),
            nn.SiLU(inplace=True),
            nn.Conv2d(base_channels, 1, 3, padding=1),
        )

    def encode_range(self, x: torch.Tensor) -> torch.Tensor:
        displayable = x.clamp(0.0, 1.0)
        if not self.range_aware:
            return displayable
        overflow = x - displayable
        return torch.cat([x, displayable, overflow], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError(f"Expected NCHW grayscale input, received {tuple(x.shape)}")
        encoded = self.encode_range(x)
        shallow = self.shallow(self.stem(encoded))
        deep = self.deep(self.down(shallow))
        deep = F.interpolate(deep, size=shallow.shape[-2:], mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([shallow, self.up_project(deep)], dim=1))
        residual = self.reconstruction(fused)
        base = F.interpolate(x.clamp(0.0, 1.0), scale_factor=2, mode="bicubic", align_corners=False)
        return base + self.correction_scale * torch.tanh(residual)

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def build_model(config: dict, scale: int = 2) -> RangeAwareRestorationNet:
    return RangeAwareRestorationNet(scale=scale, **config)

