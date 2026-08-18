# Controlled procedural trial - 18 August 2026

This is an engineering validation, not an official KLA result. Six deterministic
procedural test pairs were held out from 20 separate procedural training pairs.
Both WaferRangeRestore variants used the same 15/5 seeded train/validation split,
30 epochs, and CPU environment. LPIPS uses AlexNet with grayscale repeated to
three channels and `[0,1]` mapped to `[-1,1]`.

| Model | Parameters | PSNR (dB) | SSIM | LPIPS ↓ | Model ms/image CPU | End-to-end ms/image CPU |
|---|---:|---:|---:|---:|---:|---:|
| Bicubic | 0 | 24.1505 | 0.4661 | 0.6237 | 2.64* | n/a |
| Range-unaware ablation | 18,984 | 25.2846 | **0.6464** | **0.5828** | 23.02 | 25.64 |
| **WaferRangeRestore** | 19,200 | **25.3190** | 0.6245 | 0.6006 | **20.69** | **23.14** |
| Rahman reference checkpoint | 5,989,770 | 26.4397 | 0.6881 | 0.4389 | 966.68† | not reported |

`*` Bicubic interpolation was measured inside the evaluation loop without the
inference script's warm-up protocol. `†` The allowed reference script reports
forward-only CPU time; it does not include file I/O. The reference checkpoint
had prior full training, so it is a functional smoke baseline, not an equal-
budget training comparison.

## Measured differences

- WaferRangeRestore vs bicubic: **+1.1686 dB PSNR**, **+0.1583 SSIM**, and
  **-0.0230 LPIPS** (lower is better).
- Range-aware vs equal-budget range-unaware ablation: **+0.0344 dB PSNR**,
  **-0.0219 SSIM**, and **+0.0178 LPIPS**. The range encoder gives a small PSNR
  gain but loses structural/perceptual score in this tiny trial; official-data
  ablation is required before keeping it as the final checkpoint.
- The 19.2K-parameter trial model is about **312x smaller** and its measured CPU
  forward time is about **46.7x lower** than the 5.99M-parameter reference
  checkpoint, at lower restoration quality.

The official KLA dataset, H100 runtime, and leaderboard metrics were not
available locally and are not claimed.

## Failure-case analysis

`000004.npy` is the weakest perceptual example in this six-image trial: SSIM is
0.5213 and LPIPS is 0.6922. Its comparison image is saved as
`visuals/000004.png`. The restoration suppresses visible noise but also softens
several thin diagonal and rectangular structures; the absolute-difference panel
shows that these high-frequency details remain the main error source. This is a
procedural failure case and must be replaced or supplemented with an official-
data failure case before final submission.
