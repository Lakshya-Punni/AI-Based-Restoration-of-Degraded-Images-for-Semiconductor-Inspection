"""Validate pair counts, shapes, ranges, corruption, and exact duplicates."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wafer_restore.data import paired_filenames
from wafer_restore.utils import save_json


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate paired KLA .npy directories.")
    parser.add_argument("--noisy-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--output", default="results/generated/dataset_validation.json")
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()

    filenames = paired_filenames(args.noisy_dir, args.gt_dir)
    ranges = {"noisy_min": float("inf"), "noisy_max": float("-inf"), "gt_min": float("inf"), "gt_max": float("-inf")}
    shapes, errors = defaultdict(int), []
    gt_hashes, noisy_hashes = defaultdict(list), defaultdict(list)
    for filename in filenames:
        try:
            noisy = np.load(Path(args.noisy_dir) / filename, allow_pickle=False)
            gt = np.load(Path(args.gt_dir) / filename, allow_pickle=False)
            if noisy.ndim != 2 or gt.ndim != 2:
                raise ValueError(f"expected 2D arrays, got {noisy.shape} and {gt.shape}")
            expected = (noisy.shape[0] * args.scale, noisy.shape[1] * args.scale)
            if gt.shape != expected:
                raise ValueError(f"expected GT {expected}, got {gt.shape}")
            if not np.isfinite(noisy).all() or not np.isfinite(gt).all():
                raise ValueError("NaN or Inf detected")
            ranges["noisy_min"] = min(ranges["noisy_min"], float(noisy.min()))
            ranges["noisy_max"] = max(ranges["noisy_max"], float(noisy.max()))
            ranges["gt_min"] = min(ranges["gt_min"], float(gt.min()))
            ranges["gt_max"] = max(ranges["gt_max"], float(gt.max()))
            shapes[f"{noisy.shape}->{gt.shape}"] += 1
            noisy_hashes[digest(noisy)].append(filename)
            gt_hashes[digest(gt)].append(filename)
        except Exception as error:
            errors.append({"filename": filename, "error": str(error)})
    report = {
        "paired_files": len(filenames),
        "valid_files": len(filenames) - len(errors),
        "errors": errors,
        "shape_counts": dict(shapes),
        "ranges": ranges,
        "exact_duplicate_noisy_groups": [names for names in noisy_hashes.values() if len(names) > 1],
        "exact_duplicate_gt_groups": [names for names in gt_hashes.values() if len(names) > 1],
        "notes": "Exact hashing detects identical arrays only; it is not a near-duplicate detector.",
    }
    save_json(report, args.output)
    print(f"Validated {report['valid_files']}/{report['paired_files']} pairs; errors={len(errors)}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

