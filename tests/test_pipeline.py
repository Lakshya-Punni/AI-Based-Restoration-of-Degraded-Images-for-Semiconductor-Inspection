from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wafer_restore.data import RestorationDataset, paired_filenames, split_filenames
from wafer_restore.losses import CompositeRestorationLoss
from wafer_restore.metrics import psnr, ssim
from wafer_restore.model import RangeAwareRestorationNet
from wafer_restore.utils import save_checkpoint_atomic


def tiny_model(range_aware: bool = True):
    return RangeAwareRestorationNet(
        base_channels=8,
        shallow_blocks=1,
        deep_blocks=1,
        range_aware=range_aware,
    )


def test_forward_backward_and_range_encoding():
    model = tiny_model()
    noisy = torch.rand(2, 1, 16, 16) * 1.8 - 0.3
    target = torch.rand(2, 1, 32, 32)
    encoded = model.encode_range(noisy)
    assert encoded.shape == (2, 3, 16, 16)
    assert torch.allclose(encoded[:, 0], noisy[:, 0])
    prediction = model(noisy)
    assert prediction.shape == target.shape
    criterion = CompositeRestorationLoss(
        {"charbonnier": 1.0, "ssim": 0.1, "laplacian": 0.1, "range": 0.01}
    )
    loss, components = criterion(prediction, target)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(name in components for name in ("charbonnier", "ssim", "laplacian", "range"))
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_checkpoint_round_trip(tmp_path):
    model = tiny_model()
    checkpoint = tmp_path / "model.pt"
    save_checkpoint_atomic({"model_state_dict": model.state_dict()}, checkpoint)
    restored = tiny_model()
    restored.load_state_dict(torch.load(checkpoint, weights_only=False)["model_state_dict"])
    sample = torch.rand(1, 1, 12, 12)
    with torch.inference_mode():
        assert torch.allclose(model(sample), restored(sample))


def test_dataset_pairing_split_and_shapes(tmp_path):
    noisy_dir, gt_dir = tmp_path / "NoisyLR", tmp_path / "GT"
    noisy_dir.mkdir()
    gt_dir.mkdir()
    for index in range(4):
        np.save(noisy_dir / f"{index}.npy", np.zeros((8, 8), dtype=np.float32))
        np.save(gt_dir / f"{index}.npy", np.zeros((16, 16), dtype=np.float32))
    names = paired_filenames(noisy_dir, gt_dir)
    train, val = split_filenames(names, 0.25, 42)
    assert len(train) == 3 and len(val) == 1 and set(train).isdisjoint(val)
    dataset = RestorationDataset(noisy_dir, gt_dir, train, crop_lr=4, augment=True)
    noisy, gt, _ = dataset[0]
    assert noisy.shape == (1, 4, 4)
    assert gt.shape == (1, 8, 8)


def test_inference_cli_keeps_prediction_directory_clean(tmp_path):
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "predictions"
    input_dir.mkdir()
    np.save(input_dir / "sample.npy", np.zeros((8, 8), dtype=np.float32))

    config = {
        "scale": 2,
        "model": {
            "base_channels": 8,
            "shallow_blocks": 1,
            "deep_blocks": 1,
            "range_aware": True,
            "correction_scale": 0.5,
        },
    }
    model = tiny_model()
    checkpoint = tmp_path / "model.pt"
    save_checkpoint_atomic(
        {"config": config, "model_state_dict": model.state_dict()}, checkpoint
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "inference.py"),
            "--model-path",
            str(checkpoint),
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--device",
            "cpu",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    assert [path.name for path in output_dir.iterdir()] == ["sample.npy"]
    prediction = np.load(output_dir / "sample.npy", allow_pickle=False)
    assert prediction.dtype == np.float32
    assert prediction.shape == (16, 16)
    assert np.isfinite(prediction).all() and 0 <= prediction.min() <= prediction.max() <= 1
    assert (tmp_path / "predictions_runtime.json").is_file()


def test_metrics_reward_an_identical_image():
    target = np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16)
    degraded = np.zeros_like(target)
    with pytest.warns(RuntimeWarning, match="divide by zero"):
        assert np.isinf(psnr(target, target))
    assert ssim(target, target) == pytest.approx(1.0)
    assert psnr(degraded, target) < 10.0
    assert ssim(degraded, target) < 1.0
