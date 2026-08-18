"""Compare bicubic and a trained model on paired arrays."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wafer_restore.data import paired_filenames
from wafer_restore.io import load_grayscale_npy
from wafer_restore.metrics import LPIPSMetric, mean_or_none, psnr, ssim
from wafer_restore.model import build_model
from wafer_restore.utils import save_json, select_device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def to_uint8(array: np.ndarray) -> np.ndarray:
    return np.round(np.clip(array, 0, 1) * 255).astype(np.uint8)


def comparison_panel(gt, noisy_up, restored, destination: Path) -> None:
    images = [gt, noisy_up, restored, np.abs(gt - restored)]
    labels = ["Ground truth", "Degraded + bicubic", "Restored", "Absolute difference"]
    height, width = gt.shape
    header = 28
    canvas = Image.new("L", (width * 4, height + header), color=255)
    draw = ImageDraw.Draw(canvas)
    for index, (array, label) in enumerate(zip(images, labels)):
        if index == 3:
            array = np.clip(array * 4.0, 0, 1)
        tile = Image.fromarray(to_uint8(array), mode="L")
        canvas.paste(tile, (index * width, header))
        draw.text((index * width + 6, 7), label, fill=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate bicubic and a trained checkpoint.")
    parser.add_argument("--noisy-dir", required=True)
    parser.add_argument("--gt-dir", required=True)
    parser.add_argument("--model-path")
    parser.add_argument("--output-dir", default="results/generated")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--lpips", action="store_true")
    parser.add_argument("--visual-count", type=int, default=3)
    args = parser.parse_args()

    device = select_device(args.device)
    model = None
    evaluated_model_name = None
    if args.model_path:
        checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
        config = checkpoint["config"]
        model = build_model(config["model"], scale=int(config["scale"])).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        evaluated_model_name = (
            "range_aware_model"
            if bool(config["model"].get("range_aware", True))
            else "range_unaware_ablation"
        )
    lpips_metric = LPIPSMetric(device) if args.lpips else None
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    filenames = paired_filenames(args.noisy_dir, args.gt_dir)

    rows: list[dict] = []
    for file_index, filename in enumerate(filenames):
        noisy = load_grayscale_npy(Path(args.noisy_dir) / filename)
        gt = load_grayscale_npy(Path(args.gt_dir) / filename)
        tensor = torch.from_numpy(noisy)[None, None].to(device)
        synchronize(device)
        started = time.perf_counter()
        bicubic_tensor = F.interpolate(tensor.clamp(0, 1), scale_factor=2, mode="bicubic", align_corners=False)
        synchronize(device)
        bicubic_ms = (time.perf_counter() - started) * 1000
        bicubic = bicubic_tensor[0, 0].cpu().numpy().clip(0, 1)
        bicubic_row = {
            "filename": filename,
            "model": "bicubic",
            "psnr": psnr(bicubic, gt),
            "ssim": ssim(bicubic, gt),
            "lpips": lpips_metric(bicubic, gt) if lpips_metric else None,
            "model_ms": bicubic_ms,
        }
        rows.append(bicubic_row)

        restored = bicubic
        if model is not None:
            synchronize(device)
            started = time.perf_counter()
            with torch.inference_mode():
                prediction = model(tensor).clamp(0, 1)
            synchronize(device)
            model_ms = (time.perf_counter() - started) * 1000
            restored = prediction[0, 0].cpu().numpy()
            rows.append(
                {
                    "filename": filename,
                    "model": evaluated_model_name,
                    "psnr": psnr(restored, gt),
                    "ssim": ssim(restored, gt),
                    "lpips": lpips_metric(restored, gt) if lpips_metric else None,
                    "model_ms": model_ms,
                }
            )
        if file_index < args.visual_count:
            comparison_panel(gt, bicubic, restored, output_dir / "visuals" / f"{Path(filename).stem}.png")

    csv_path = output_dir / "per_image_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "model", "psnr", "ssim", "lpips", "model_ms"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "dataset": {
            "pairs": len(filenames),
            "noisy_dir": str(args.noisy_dir),
            "gt_dir": str(args.gt_dir),
            "scope": "Values describe only the explicitly supplied evaluation directories.",
        },
        "device": str(device),
        "lpips_status": "computed" if lpips_metric else "not_computed_optional_dependency",
        "models": {},
        "runtime_note": "Model-only timing after array load; CUDA synchronized; no warm-up exclusion in this evaluation script.",
    }
    for model_name in sorted({row["model"] for row in rows}):
        model_rows = [row for row in rows if row["model"] == model_name]
        summary["models"][model_name] = {
            "psnr_db_mean": mean_or_none([row["psnr"] for row in model_rows]),
            "ssim_mean": mean_or_none([row["ssim"] for row in model_rows]),
            "lpips_mean": mean_or_none([row["lpips"] for row in model_rows]),
            "model_ms_mean": mean_or_none([row["model_ms"] for row in model_rows]),
        }
    save_json(summary, output_dir / "metrics_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
