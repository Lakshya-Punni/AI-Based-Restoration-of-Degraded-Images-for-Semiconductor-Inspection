"""Evaluator-safe directory inference with model-only and end-to-end timing."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wafer_restore.io import load_grayscale_npy, save_prediction, save_preview
from wafer_restore.model import build_model
from wafer_restore.utils import select_device


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main() -> None:
    parser = argparse.ArgumentParser(description="Restore every .npy file in a directory.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--save-previews", action="store_true")
    parser.add_argument(
        "--preview-dir",
        help="Preview destination; defaults to a sibling of --output-dir.",
    )
    parser.add_argument(
        "--runtime-report",
        help="Runtime JSON path; defaults to a sibling of --output-dir.",
    )
    args = parser.parse_args()

    device = select_device(args.device)
    checkpoint = torch.load(args.model_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["model"], scale=int(config["scale"])).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    input_dir, output_dir = Path(args.input_dir), Path(args.output_dir)
    preview_dir = (
        Path(args.preview_dir)
        if args.preview_dir
        else output_dir.parent / f"{output_dir.name}_previews"
    )
    runtime_report = (
        Path(args.runtime_report)
        if args.runtime_report
        else output_dir.parent / f"{output_dir.name}_runtime.json"
    )
    files = sorted(input_dir.glob("*.npy"))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {input_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    first_shape = load_grayscale_npy(files[0]).shape
    warmup = torch.zeros((1, 1, *first_shape), device=device)
    with torch.inference_mode():
        for _ in range(3):
            model(warmup)
    synchronize(device)

    model_times, end_to_end_times = [], []
    with torch.inference_mode():
        for path in files:
            sample_started = time.perf_counter()
            array = load_grayscale_npy(path)
            tensor = torch.from_numpy(array)[None, None].to(device)
            synchronize(device)
            model_started = time.perf_counter()
            prediction = model(tensor).clamp(0, 1)
            synchronize(device)
            model_times.append(time.perf_counter() - model_started)
            restored = prediction[0, 0].cpu().numpy()
            save_prediction(restored, output_dir / path.name)
            if args.save_previews:
                save_preview(restored, preview_dir / f"{path.stem}.png")
            end_to_end_times.append(time.perf_counter() - sample_started)

    report = {
        "device": str(device),
        "images": len(files),
        "parameters": model.parameter_count,
        "model_ms_mean": float(np.mean(model_times) * 1000),
        "end_to_end_ms_mean": float(np.mean(end_to_end_times) * 1000),
        "images_per_second_end_to_end": float(1.0 / np.mean(end_to_end_times)),
        "prediction_dir": str(output_dir),
        "timing_note": (
            "Warm-up excluded; end-to-end includes load, transfer, model, clipping, "
            ".npy save" + (", and PNG preview save." if args.save_previews else ".")
        ),
    }
    runtime_report.parent.mkdir(parents=True, exist_ok=True)
    with runtime_report.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
