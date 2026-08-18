# WaferRangeRestore

Range-aware joint denoising and 2x super-resolution for the SEMICON India
Hackathon 2026 KLA problem, **AI-Based Restoration of Degraded Images for
Semiconductor Inspection**.

**Team:** Lakshya and Ekansh

This repository is an independent implementation. Four public submissions were
audited as references; their code, weights, results, and authorship are not
claimed here. See [the technical comparison](docs/reference_comparison.md).

## Problem and motivation

The input is a degraded single-channel semiconductor inspection array, normally
128x128, affected by downsampling, Gaussian noise, and speckle-like noise. The
target is a 256x256 float array in `[0,1]`. Because NoisyLR can legitimately
extend outside `[0,1]`, naive division by 255 or early clipping destroys signal
and can invalidate metrics.

## Proposed solution

WaferRangeRestore supplies three lossless views to a lightweight network:

1. the raw NoisyLR array;
2. its displayable `[0,1]` component; and
3. the signed overflow removed by clipping.

A shallow efficient-residual path preserves local detail, a lower-resolution
multi-dilation path adds context, and a PixelShuffle head predicts a bounded
high-resolution correction over bicubic interpolation.

```mermaid
flowchart LR
    A[Degraded image] --> B[raw + clipped + overflow]
    B --> C[Efficient residual features]
    C --> D[Multi-scale context]
    D --> E[Skip fusion]
    E --> F[PixelShuffle residual]
    A --> G[Bicubic base]
    F --> H[Restored image]
    G --> H
    H --> I[Charbonnier + SSIM + Laplacian + range loss]
```

Full rationale: [docs/architecture.md](docs/architecture.md).

## Dataset and preprocessing

Place organizer-provided arrays under:

```text
data/train/NoisyLR/*.npy  # 128x128 float32; values may exceed [0,1]
data/train/GT/*.npy       # 256x256 float32 in [0,1]
data/test/NoisyLR/*.npy
```

Files are paired by exact filename. Training uses synchronized crops, horizontal
and vertical flips, and 90-degree rotations. The raw NoisyLR input is never
divided by 255 and never clipped before range encoding. The data are not
redistributed; follow the organizer's access and distribution terms.

Validate before training:

```bash
python scripts/validate_dataset.py --noisy-dir data/train/NoisyLR --gt-dir data/train/GT
```

The report checks file pairing, corruption, finite values, geometry, ranges, and
exact duplicates. Hashing does not detect near-duplicates.

## Training

Tested target environment: Python 3.12, PyTorch 2.6.0. On Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python scripts/train.py --config configs/default.json
```

The default model uses AdamW, cosine decay, automatic mixed precision on CUDA,
gradient clipping, a seeded split, and atomic `best.pt` / `last.pt` checkpoints.
The split filenames and resolved configuration are written beside the weights.

Resume without editing source paths:

```bash
python scripts/train.py --config configs/default.json --resume checkpoints/default/last.pt
```

## Evaluation and inference

```bash
python scripts/evaluate.py \
  --noisy-dir data/validation/NoisyLR \
  --gt-dir data/validation/GT \
  --model-path checkpoints/default/best.pt \
  --output-dir results/official

python scripts/inference.py \
  --model-path checkpoints/default/best.pt \
  --input-dir data/test/NoisyLR \
  --output-dir outputs/restored
```

Inference keeps the prediction directory evaluator-safe: it contains only
float32 `[0,1]` arrays with the same filenames as the inputs. A sibling
`restored_runtime.json` reports synchronized model-only and end-to-end time,
including load, transfer, postprocessing, and `.npy` save. Add
`--save-previews` only for human inspection; previews go to a separate sibling
directory. Both auxiliary paths can be overridden explicitly.

The CLI supports NVIDIA execution with `--device cuda`. It currently processes
one image at a time so mixed input sizes remain safe; batched same-size inference
is a future throughput optimization, not a correctness requirement.

The repository includes `checkpoints/trial_30/best.pt` only as a runnable
procedural-data checkpoint. It proves the inference contract but is **not** the
final official-data checkpoint. Replace it after training on the organizer data.

PSNR and SSIM are always available. LPIPS is opt-in because it needs an extra
package and pretrained AlexNet weights:

```bash
python -m pip install -r requirements-lpips.txt
python scripts/evaluate.py ... --lpips
```

LPIPS repeats grayscale to RGB and maps `[0,1]` to `[-1,1]`. If the dependency or
weights are unavailable, the metric is recorded as not computed rather than
filled with a placeholder.

External evaluation dependency disclosure: LPIPS 0.1.4 is the perceptual metric
implementation by Zhang et al. under its bundled BSD-style license; its
TorchVision AlexNet backbone uses ImageNet pretrained weights. No external
pretrained weights are used by the restoration network itself.

## Verified controlled trial

The repository includes a small deterministic procedural-data experiment used
to verify the complete engineering path. It is **not an official KLA result**.
Six held-out pairs were evaluated on CPU after equal-budget 30-epoch training:

| Model | PSNR (dB) | SSIM | LPIPS ↓ | Model ms/image | End-to-end ms/image |
|---|---:|---:|---:|---:|---:|
| Bicubic | 24.1505 | 0.4661 | 0.6237 | 2.64* | n/a |
| Range-unaware ablation | 25.2846 | **0.6464** | **0.5828** | 23.02 | 25.64 |
| **WaferRangeRestore** | **25.3190** | 0.6245 | 0.6006 | **20.69** | **23.14** |

`*` Bicubic interpolation was measured inside the evaluation loop and does not
use the inference CLI's warm-up protocol, so it is a quality baseline rather
than a directly comparable deployment-latency measurement.

The full model improves over bicubic by 1.1686 dB PSNR, 0.1583 SSIM, and
0.0230 LPIPS. Against the equal-budget ablation it gains 0.0344 dB PSNR but
loses 0.0219 SSIM and 0.0178 LPIPS, so the range encoder remains a hypothesis to
re-test on official data. See `results/trial_30/trial_report.md` for the allowed
reference checkpoint smoke run and timing caveats.

```bash
python scripts/generate_synthetic.py --train-count 20 --test-count 6
python scripts/validate_dataset.py --noisy-dir data/synthetic/train/NoisyLR --gt-dir data/synthetic/train/GT --output results/trial/dataset_validation.json
python scripts/train.py --config configs/trial_30.json
python scripts/train.py --config configs/trial_ablation_30.json
python scripts/evaluate.py --noisy-dir data/synthetic/test/NoisyLR --gt-dir data/synthetic/test/GT --model-path checkpoints/trial_30/best.pt --output-dir results/trial_30 --lpips
python scripts/inference.py --model-path checkpoints/trial_30/best.pt --input-dir data/synthetic/test/NoisyLR --output-dir outputs/trial_30
pytest -q
```

## Improvements and ablation

| Improvement | Problem addressed | Implementation | Expected test |
|---|---|---|---|
| Lossless range-aware input | Early clipping or `/255` removes meaningful excursions | Raw + clipped + signed overflow channels | Compare identical model/training with `range_aware=false` |
| Efficient two-scale context | Single-scale models trade receptive field for depth/cost | Depthwise residual blocks plus dilation 1/2/3 at half scale | Compare bicubic, ablation, and full model on one held-out manifest |

No quality claim is made until an experiment is run. Follow
[docs/experiment_protocol.md](docs/experiment_protocol.md) for an honest table.

## Repository structure

```text
configs/                 training configurations
data/README.md           official data placement contract
docs/                    architecture, reference audit, demo, checklist
scripts/                 train, evaluate, inference, validate, synthetic smoke data
src/wafer_restore/       original package implementation
tests/                   forward/backward/checkpoint/data tests
checkpoints/             provisional trial checkpoint; other generated weights ignored
outputs/                 ignored predictions (except placeholder)
results/                 measured reports and visual comparisons
```

## Limitations and future work

- The checked-in trial uses procedural patterns, not the official KLA data.
- LPIPS is optional and may require a one-time pretrained-weight download.
- The network currently supports the specified 2x scale only.
- The current inference CLI uses batch size 1; same-size batching remains an
  H100 throughput optimization.
- Exact hashes catch duplicates but not translated/cropped near-duplicates.
- Official H100 latency and final metrics must be measured on the organizer's
  environment; CPU trial timing must not be presented as H100 performance.

Next work: train on the official split, run the range-unaware ablation, tune the
loss weights without test-set feedback, and export an ONNX/TensorRT variant only
after numerical equivalence testing.

## References and attribution

Ideas were informed by, and differences checked against, these repositories:

- [Rahman-001 restoration submission](https://github.com/Rahman-001/AI-Based-Restoration-of-Degraded-Images-for-Semiconductor-Inspection/tree/main)
- [lords-coder semicon-restoration](https://github.com/lords-coder/semicon-restoration)
- [kirthick77 noizero](https://github.com/kirthick77/noizero)
- [Krish-sethi-1509 KLA restoration](https://github.com/Krish-sethi-1509/kla-image-restoration)

No explicit license file was visible in the inspected default branch of those
repositories on 18 August 2026. Therefore this project does not copy or
redistribute their source code or weights. `noizero` also identifies Villar et
al., *Deep Learning Architectural Designs for Super-Resolution of Noisy Images*
(arXiv:2102.05105), as the source of its pre-network/WDSR design.

## License

The independently authored WaferRangeRestore code is released under the MIT
License. Dataset, organizer materials, and referenced repositories retain their
own terms.
