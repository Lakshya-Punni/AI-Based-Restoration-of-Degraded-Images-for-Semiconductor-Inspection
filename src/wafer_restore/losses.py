"""Restoration losses with no pretrained-network dependency."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _gaussian_window(size: int, sigma: float, device, dtype) -> torch.Tensor:
    coordinates = torch.arange(size, device=device, dtype=dtype) - size // 2
    gaussian = torch.exp(-(coordinates**2) / (2 * sigma**2))
    gaussian = gaussian / gaussian.sum()
    return (gaussian[:, None] @ gaussian[None, :])[None, None]


def differentiable_ssim(
    prediction: torch.Tensor, target: torch.Tensor, window_size: int = 11
) -> torch.Tensor:
    window = _gaussian_window(window_size, 1.5, prediction.device, prediction.dtype)
    padding = window_size // 2
    mu_x = F.conv2d(prediction, window, padding=padding)
    mu_y = F.conv2d(target, window, padding=padding)
    sigma_x = F.conv2d(prediction * prediction, window, padding=padding) - mu_x.square()
    sigma_y = F.conv2d(target * target, window, padding=padding) - mu_y.square()
    sigma_xy = F.conv2d(prediction * target, window, padding=padding) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    )
    border = padding
    if min(score.shape[-2:]) > 2 * border:
        score = score[..., border:-border, border:-border]
    return score.mean()


def laplacian(image: torch.Tensor) -> torch.Tensor:
    kernel = image.new_tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]])
    return F.conv2d(image, kernel[None, None], padding=1)


class CompositeRestorationLoss(nn.Module):
    def __init__(self, weights: dict[str, float], epsilon: float = 1e-3) -> None:
        super().__init__()
        self.weights = weights
        self.epsilon = epsilon

    def forward(
        self, prediction: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, float]]:
        charbonnier = torch.sqrt((prediction - target).square() + self.epsilon**2).mean()
        ssim_loss = 1.0 - differentiable_ssim(prediction.clamp(0, 1), target)
        laplacian_loss = F.l1_loss(laplacian(prediction), laplacian(target))
        range_loss = (F.relu(-prediction) + F.relu(prediction - 1.0)).mean()
        components = {
            "charbonnier": charbonnier,
            "ssim": ssim_loss,
            "laplacian": laplacian_loss,
            "range": range_loss,
        }
        total = sum(self.weights[name] * value for name, value in components.items())
        return total, {name: float(value.detach()) for name, value in components.items()}

