"""Evaluator-safe array and preview I/O."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_grayscale_npy(path: str | Path) -> np.ndarray:
    array = np.load(path, allow_pickle=False).astype(np.float32)
    if array.ndim != 2:
        raise ValueError(f"{path}: expected a 2D grayscale array, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{path}: NaN or Inf detected")
    return array


def save_prediction(array: np.ndarray, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.save(destination, np.clip(array, 0, 1).astype(np.float32))


def save_preview(array: np.ndarray, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.round(np.clip(array, 0, 1) * 255).astype(np.uint8), mode="L")
    image.save(destination)

