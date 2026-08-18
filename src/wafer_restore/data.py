"""Strict paired-array loading and synchronized augmentation."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def paired_filenames(noisy_dir: str | Path, gt_dir: str | Path) -> list[str]:
    noisy = {path.name for path in Path(noisy_dir).glob("*.npy")}
    gt = {path.name for path in Path(gt_dir).glob("*.npy")}
    if not noisy:
        raise FileNotFoundError(f"No .npy files found in {noisy_dir}")
    if noisy != gt:
        missing_gt = sorted(noisy - gt)[:5]
        missing_noisy = sorted(gt - noisy)[:5]
        raise ValueError(
            f"Input/target filenames differ. Missing GT={missing_gt}; "
            f"missing NoisyLR={missing_noisy}"
        )
    return sorted(noisy)


def split_filenames(
    filenames: list[str], val_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1.")
    shuffled = filenames.copy()
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_fraction))
    if val_count >= len(shuffled):
        raise ValueError("At least one training and one validation sample are required.")
    return sorted(shuffled[val_count:]), sorted(shuffled[:val_count])


class RestorationDataset(Dataset):
    def __init__(
        self,
        noisy_dir: str | Path,
        gt_dir: str | Path,
        filenames: list[str] | None = None,
        crop_lr: int | None = None,
        scale: int = 2,
        augment: bool = False,
    ) -> None:
        self.noisy_dir = Path(noisy_dir)
        self.gt_dir = Path(gt_dir)
        self.filenames = filenames or paired_filenames(noisy_dir, gt_dir)
        self.crop_lr = crop_lr
        self.scale = scale
        self.augment = augment

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, index: int):
        filename = self.filenames[index]
        noisy = np.load(self.noisy_dir / filename, allow_pickle=False).astype(np.float32)
        gt = np.load(self.gt_dir / filename, allow_pickle=False).astype(np.float32)
        if noisy.ndim != 2 or gt.ndim != 2:
            raise ValueError(f"{filename}: expected 2D grayscale arrays.")
        expected = (noisy.shape[0] * self.scale, noisy.shape[1] * self.scale)
        if gt.shape != expected:
            raise ValueError(f"{filename}: NoisyLR {noisy.shape} expects GT {expected}, got {gt.shape}")
        if not np.isfinite(noisy).all() or not np.isfinite(gt).all():
            raise ValueError(f"{filename}: NaN or Inf detected.")

        if self.crop_lr:
            crop = self.crop_lr
            if min(noisy.shape) < crop:
                raise ValueError(f"{filename}: crop_lr={crop} exceeds input shape {noisy.shape}")
            top = random.randint(0, noisy.shape[0] - crop)
            left = random.randint(0, noisy.shape[1] - crop)
            noisy = noisy[top : top + crop, left : left + crop]
            gt_top, gt_left = top * self.scale, left * self.scale
            gt_crop = crop * self.scale
            gt = gt[gt_top : gt_top + gt_crop, gt_left : gt_left + gt_crop]

        if self.augment:
            if random.random() < 0.5:
                noisy, gt = np.fliplr(noisy), np.fliplr(gt)
            if random.random() < 0.5:
                noisy, gt = np.flipud(noisy), np.flipud(gt)
            rotations = random.randint(0, 3)
            noisy, gt = np.rot90(noisy, rotations), np.rot90(gt, rotations)

        noisy_tensor = torch.from_numpy(np.ascontiguousarray(noisy))[None]
        gt_tensor = torch.from_numpy(np.ascontiguousarray(gt))[None]
        return noisy_tensor, gt_tensor, filename

