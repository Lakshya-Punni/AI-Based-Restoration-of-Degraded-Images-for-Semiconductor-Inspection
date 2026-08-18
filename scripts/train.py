"""Train WaferRangeRestore from the repository root."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wafer_restore.data import RestorationDataset, paired_filenames, split_filenames
from wafer_restore.losses import CompositeRestorationLoss
from wafer_restore.metrics import psnr, ssim
from wafer_restore.model import build_model
from wafer_restore.utils import (
    load_config,
    save_checkpoint_atomic,
    save_json,
    seed_everything,
    select_device,
)


@torch.inference_mode()
def validate(model, loader, device) -> tuple[float, float]:
    model.eval()
    psnr_values, ssim_values = [], []
    for noisy, gt, _ in loader:
        prediction = model(noisy.to(device)).clamp(0, 1).cpu().numpy()
        gt_array = gt.numpy()
        for index in range(prediction.shape[0]):
            psnr_values.append(psnr(prediction[index, 0], gt_array[index, 0]))
            ssim_values.append(ssim(prediction[index, 0], gt_array[index, 0]))
    return float(np.mean(psnr_values)), float(np.mean(ssim_values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the range-aware restoration network.")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--noisy-dir")
    parser.add_argument("--gt-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--resume", help="Checkpoint to resume from.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["seed"])
    seed_everything(seed)
    device = select_device(args.device)
    data_config = config["data"]
    training_config = config["training"]
    noisy_dir = Path(args.noisy_dir or data_config["train_noisy_dir"])
    gt_dir = Path(args.gt_dir or data_config["train_gt_dir"])
    output_dir = Path(args.output_dir or config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    filenames = paired_filenames(noisy_dir, gt_dir)
    train_names, val_names = split_filenames(
        filenames, float(data_config["val_fraction"]), seed
    )
    save_json({"seed": seed, "train": train_names, "validation": val_names}, output_dir / "split_manifest.json")
    save_json(config, output_dir / "resolved_config.json")

    train_dataset = RestorationDataset(
        noisy_dir,
        gt_dir,
        train_names,
        crop_lr=data_config.get("crop_lr"),
        scale=int(config["scale"]),
        augment=bool(data_config.get("augment", True)),
    )
    val_dataset = RestorationDataset(
        noisy_dir, gt_dir, val_names, crop_lr=None, scale=int(config["scale"]), augment=False
    )
    generator = torch.Generator().manual_seed(seed)
    loader_options = {
        "batch_size": int(training_config["batch_size"]),
        "num_workers": int(data_config.get("num_workers", 0)),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_dataset, shuffle=True, generator=generator, **loader_options)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    model = build_model(config["model"], scale=int(config["scale"])).to(device)
    criterion = CompositeRestorationLoss(config["loss"])
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    epochs = int(training_config["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    use_amp = bool(training_config.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_epoch, best_psnr = 1, float("-inf")

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_psnr = float(checkpoint.get("best_psnr", best_psnr))

    log_path = output_dir / "training_log.csv"
    write_header = not log_path.exists() or start_epoch == 1
    with log_path.open("a", newline="", encoding="utf-8") as log_handle:
        writer = csv.writer(log_handle)
        if write_header:
            writer.writerow(["epoch", "train_loss", "val_psnr", "val_ssim", "lr", "seconds"])
        for epoch in range(start_epoch, epochs + 1):
            started = time.perf_counter()
            model.train()
            losses = []
            for noisy, gt, _ in train_loader:
                noisy, gt = noisy.to(device), gt.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    prediction = model(noisy)
                    loss, _ = criterion(prediction, gt)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training_config["grad_clip"]))
                scaler.step(optimizer)
                scaler.update()
                losses.append(float(loss.detach()))
            scheduler.step()
            val_psnr, val_ssim = validate(model, val_loader, device)
            elapsed = time.perf_counter() - started
            train_loss = float(np.mean(losses))
            learning_rate = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, train_loss, val_psnr, val_ssim, learning_rate, elapsed])
            log_handle.flush()
            payload = {
                "epoch": epoch,
                "best_psnr": max(best_psnr, val_psnr),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "config": config,
                "val_psnr": val_psnr,
                "val_ssim": val_ssim,
            }
            save_checkpoint_atomic(payload, output_dir / "last.pt")
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_checkpoint_atomic(payload, output_dir / "best.pt")
            print(
                f"epoch={epoch:03d} loss={train_loss:.5f} val_psnr={val_psnr:.3f} "
                f"val_ssim={val_ssim:.4f} time={elapsed:.1f}s"
            )
    print(f"Best validation PSNR: {best_psnr:.3f} dB; checkpoint: {output_dir / 'best.pt'}")


if __name__ == "__main__":
    main()

