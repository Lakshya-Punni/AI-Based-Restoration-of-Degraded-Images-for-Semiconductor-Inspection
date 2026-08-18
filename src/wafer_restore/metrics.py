"""PSNR, SSIM, and optional LPIPS with correct grayscale handling."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(peak_signal_noise_ratio(target, np.clip(prediction, 0, 1), data_range=1.0))


def ssim(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(structural_similarity(target, np.clip(prediction, 0, 1), data_range=1.0))


@dataclass
class LPIPSMetric:
    device: torch.device

    def __post_init__(self) -> None:
        try:
            import lpips  # type: ignore
        except ImportError as error:
            raise RuntimeError(
                "LPIPS is optional. Install requirements-lpips.txt and ensure its "
                "pretrained backbone is available before using --lpips."
            ) from error
        self.model = lpips.LPIPS(net="alex").to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, prediction: np.ndarray, target: np.ndarray) -> float:
        pred = torch.from_numpy(np.clip(prediction, 0, 1)).float()[None, None]
        gt = torch.from_numpy(target).float()[None, None]
        pred = pred.repeat(1, 3, 1, 1).mul(2).sub(1).to(self.device)
        gt = gt.repeat(1, 3, 1, 1).mul(2).sub(1).to(self.device)
        return float(self.model(pred, gt).item())


def mean_or_none(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and math.isfinite(value)]
    return float(np.mean(finite)) if finite else None

