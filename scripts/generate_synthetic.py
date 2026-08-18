"""Create a deterministic procedural dataset for pipeline testing only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def make_target(seed: int, size: int = 256) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size]
    base = 0.18 + 0.08 * np.sin(x / rng.uniform(7, 20)) + 0.06 * np.cos(y / rng.uniform(9, 24))
    base += 0.04 * np.sin((x + y) / rng.uniform(5, 14))
    image = Image.fromarray(np.round(np.clip(base, 0, 1) * 255).astype(np.uint8), mode="L")
    draw = ImageDraw.Draw(image)
    for _ in range(rng.integers(10, 20)):
        x0, y0 = int(rng.integers(8, size - 45)), int(rng.integers(8, size - 45))
        width, height = int(rng.integers(8, 45)), int(rng.integers(4, 30))
        fill = int(rng.integers(55, 235))
        if rng.random() < 0.55:
            draw.rectangle((x0, y0, x0 + width, y0 + height), outline=fill, width=int(rng.integers(1, 4)))
        else:
            draw.ellipse((x0, y0, x0 + width, y0 + height), outline=fill, width=int(rng.integers(1, 4)))
    for _ in range(rng.integers(4, 9)):
        start = tuple(int(value) for value in rng.integers(0, size, size=2))
        end = tuple(int(value) for value in rng.integers(0, size, size=2))
        draw.line((*start, *end), fill=int(rng.integers(70, 240)), width=int(rng.integers(1, 3)))
    image = image.filter(ImageFilter.GaussianBlur(radius=0.35))
    return np.asarray(image, dtype=np.float32) / 255.0


def degrade(target: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = Image.fromarray(np.round(target * 255).astype(np.uint8), mode="L")
    low = np.asarray(image.resize((128, 128), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    speckle = low * rng.normal(0.0, rng.uniform(0.08, 0.18), low.shape)
    gaussian = rng.normal(0.0, rng.uniform(0.025, 0.07), low.shape)
    impulse_mask = rng.random(low.shape) < 0.002
    impulse = rng.choice([-0.4, 0.6], size=low.shape) * impulse_mask
    return (low + speckle + gaussian + impulse).astype(np.float32)


def generate_split(root: Path, split: str, count: int, seed_offset: int) -> None:
    gt_dir, noisy_dir = root / split / "GT", root / split / "NoisyLR"
    gt_dir.mkdir(parents=True, exist_ok=True)
    noisy_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        seed = seed_offset + index
        target = make_target(seed)
        noisy = degrade(target, seed + 10_000)
        filename = f"{index:06d}.npy"
        np.save(gt_dir / filename, target.astype(np.float32))
        np.save(noisy_dir / filename, noisy)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic KLA-shaped arrays for tests.")
    parser.add_argument("--output-root", default="data/synthetic")
    parser.add_argument("--train-count", type=int, default=20)
    parser.add_argument("--test-count", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    root = Path(args.output_root)
    generate_split(root, "train", args.train_count, args.seed)
    generate_split(root, "test", args.test_count, args.seed + 50_000)
    print(f"Generated {args.train_count} train and {args.test_count} test pairs under {root}")


if __name__ == "__main__":
    main()

