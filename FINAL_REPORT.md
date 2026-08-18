# WaferRangeRestore completion report

Date: 18 August 2026

Team: Lakshya and Ekansh

## 1. Reference repositories analyzed

The Rahman-001, lords-coder/semicon-restoration, kirthick77/noizero, and
Krish-sethi-1509/kla-image-restoration repositories were audited strictly as
references. Their dataset assumptions, preprocessing, models, losses, training,
metrics, inference, runtime handling, and reproducibility gaps are compared in
`docs/reference_comparison.md`. None exposed an explicit repository license on
its inspected default branch, so no reference code or weights are redistributed.

## 2. Baseline reproduced

The Rahman checkpoint was the most complete runnable reference baseline. On the
same six held-out procedural pairs used below, its out-of-domain smoke result was
26.4397 dB PSNR, 0.6881 SSIM, 0.4389 LPIPS, 5,989,770 parameters, and 966.68 ms
forward-only CPU time. Because it had prior full training, this is a functional
baseline, not an equal-budget comparison.

## 3. Problems and flaws identified

- One reference divides already-normalized NoisyLR and GT by 255, invalidating
  its reported approximately 74 dB training PSNR.
- Reference runtime methods omit I/O or CUDA synchronization, or are absent.
- Other observed gaps include hard-coded paths, missing checkpoint provenance,
  absent LPIPS, unsaved split manifests, incomplete validation, and a dependency
  dump containing a personal package path.
- The actual dataset bytes/splits are absent from the repositories, so identical
  KLA dataset versions and cross-repository metric comparability cannot be proven.

## 4. Original architecture designed

WaferRangeRestore independently implements a compact joint denoising and 2x
super-resolution network. It encodes raw, clipped, and signed-overflow input
views; extracts shallow depthwise-residual features; adds half-resolution
multi-dilation context; fuses a skip connection; and predicts a bounded
PixelShuffle correction over bicubic interpolation. The default network has
197,410 parameters; the equal-budget trial network has 19,200.

## 5. Improvements added

1. Lossless range-aware input addresses destructive early clipping and `/255`
   normalization. The controlled trial improved PSNR by 0.0344 dB versus an
   otherwise matched range-unaware model, but reduced SSIM by 0.0219 and worsened
   LPIPS by 0.0178; it remains an official-data hypothesis.
2. Efficient two-scale context plus a robust Charbonnier/SSIM/Laplacian/range
   objective addresses local-detail and receptive-field trade-offs without a
   heavy U-Net. The complete model beats bicubic on all three quality metrics in
   the procedural trial.

## 6. Dataset checks performed

The strict validator checked exact filename pairing, array readability, 2D
geometry, 128x128 to 256x256 scaling, finite values, data ranges, and exact
duplicate hashes. The generated trial had 20 valid training pairs and six valid
separate test pairs, with no exact duplicate groups. The official KLA dataset
was not available locally and was not redistributed.

## 7. Trial tests performed

Smoke tests cover dataset loading/splitting, one batch, forward pass, composite
loss, backward pass, PSNR/SSIM sanity, atomic checkpoint save/load, and full
inference. The clean-environment recheck passed 5/5 tests. Two 30-epoch variants used the same seeded 15/5
train/validation split, and six independently generated pairs were used only for
final trial evaluation. Side-by-side success and failure comparisons were
generated. A fresh evaluation reproduced every recorded PSNR, SSIM, and LPIPS
value to the precision stored in the result files.

## 8. Final evaluation metrics

All values below are experimentally measured on the six procedural test pairs,
not on official KLA data.

| Model | Parameters | PSNR (dB) | SSIM | LPIPS down |
|---|---:|---:|---:|---:|
| Bicubic | 0 | 24.1505 | 0.4661 | 0.6237 |
| Range-unaware ablation | 18,984 | 25.2846 | **0.6464** | **0.5828** |
| **WaferRangeRestore** | 19,200 | **25.3190** | 0.6245 | 0.6006 |

WaferRangeRestore versus bicubic: +1.1686 dB PSNR, +0.1583 SSIM, and -0.0230
LPIPS (lower LPIPS is better).

## 9. Runtime

Warmed CPU inference measured 20.69 ms/image model-only, 23.14 ms/image
end-to-end, and 43.21 images/second for WaferRangeRestore. The ablation measured
23.02 ms/image model-only and 25.64 ms/image end-to-end. Bicubic's 2.64 ms was
collected in the evaluation loop without the same warm-up protocol, so it is not
a directly comparable deployment-latency value. A fresh clean-environment run
measured 28.71 ms model-only and 31.44 ms end-to-end, illustrating normal CPU
timing variability while producing numerically identical outputs. H100 runtime
was not measured.

## 10. Files created and changed

The implementation includes configuration files, a seven-module Python package,
five CLI scripts, five tests, three requirements files, a provisional procedural
checkpoint, measured result tables and visuals, documentation, MIT license,
`.gitignore`, README, and this report.
`COMMIT_MANIFEST.txt` lists every file included in the clean repository package.

## 11. Repository structure

```text
WaferRangeRestore/
|-- configs/                  model and experiment JSON
|-- data/README.md            organizer-data placement contract
|-- docs/                     architecture, audit, protocol, demo, checklist
|-- scripts/                  train, evaluate, infer, validate, synthesize
|-- src/wafer_restore/        data, model, losses, metrics, I/O, utilities
|-- tests/                    smoke and evaluator-safe inference tests
|-- results/                  measured trial/ablation reports and visuals
|-- checkpoints/trial_30/    provisional procedural checkpoint
|-- outputs/.gitkeep         generated predictions ignored
|-- README.md, LICENSE, requirements*.txt, .gitignore
```

## 12. README status

The README documents the problem, motivation, original solution, architecture
diagram, data contract, preprocessing, model/loss, installation, training,
evaluation, inference, results, baseline comparison, improvements, structure,
limitations, future work, and attribution. Commands use relative paths.

## 13. Presentation status

A nine-slide PPTX and matching PDF were produced from the supplied Phase 1
template. Every slide/page was rendered and inspected; overflow and template-
fidelity checks passed. Lakshya and Ekansh are included on the team slide.
College, study year, contact number, and the final accessible GitHub URL remain
placeholders because those details were not provided.

## 14. GitHub status

A local Git repository was initialized, but GitHub was not authenticated and no
commit was created. Its 50 intended repository files are currently untracked and
listed exactly in `COMMIT_MANIFEST.txt`; generated data, checkpoints, outputs,
caches, and `.git` metadata are excluded from the package. No account was
selected, remote repository created, or push attempted. Visibility must follow
the current portal rule; it was not guessed. After filling the deck placeholders,
run:

```bash
git add .
git status --short
git commit -m "Initial WaferRangeRestore hackathon submission"
gh auth login
gh repo create wafer-range-restore --source=. --remote=origin --push --public
```

Use `--private` instead of `--public` only if the current portal explicitly
permits or requires it. Test the final URL from a signed-out browser.

## 15. Remaining limitations

- Official-dataset quality, H100 latency, and leaderboard performance remain
  unmeasured.
- The range-aware variant did not win every metric in the small synthetic trial.
- The model supports the stated 2x geometry only.
- Exact hashing does not detect translated/cropped near-duplicates.
- LPIPS needs the optional package and a one-time pretrained-backbone download.
- The included checkpoint is trained only on procedural data and must be
  replaced by the final official-data checkpoint.
- Inference currently uses batch size 1; GPU execution is supported, but H100
  batching and throughput remain unverified.

## 16. Exact reproduction commands

From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-lpips.txt
python scripts/generate_synthetic.py --train-count 20 --test-count 6
python scripts/validate_dataset.py --noisy-dir data/synthetic/train/NoisyLR --gt-dir data/synthetic/train/GT --output results/generated/train_validation.json
python scripts/validate_dataset.py --noisy-dir data/synthetic/test/NoisyLR --gt-dir data/synthetic/test/GT --output results/generated/test_validation.json
python scripts/train.py --config configs/trial_30.json
python scripts/train.py --config configs/trial_ablation_30.json
python scripts/evaluate.py --noisy-dir data/synthetic/test/NoisyLR --gt-dir data/synthetic/test/GT --model-path checkpoints/trial_30/best.pt --output-dir results/generated/range_aware --lpips
python scripts/evaluate.py --noisy-dir data/synthetic/test/NoisyLR --gt-dir data/synthetic/test/GT --model-path checkpoints/trial_ablation_30/best.pt --output-dir results/generated/range_unaware --lpips
python scripts/inference.py --model-path checkpoints/trial_30/best.pt --input-dir data/synthetic/test/NoisyLR --output-dir outputs/trial_30
pytest -q
```

For the official run, place organizer arrays as documented in `data/README.md`,
validate them, train `configs/default.json`, evaluate only a locked held-out
split, and replace procedural values in the deck only with measured results.

## 17. KLA requirement coverage

| Requirement | Status | Evidence / remaining work |
|---|---|---|
| Problem statement and semiconductor context | Satisfied | README, architecture document, and presentation slides 2-3 explain defect-sensitive restoration. |
| Noise and reduced spatial resolution | Satisfied | Pipeline handles NoisyLR directly; procedural validation uses speckle noise, additive Gaussian noise, and downsampling. |
| Expected output and workflow | Satisfied | Standalone inference accepts input/output directories and emits same-name float32 2x `.npy` arrays only. |
| Dataset structure and dimensions | Satisfied for documented contract | Paired loader and strict validator enforce filename pairing and 2x geometry; official data itself is still pending. |
| AI/ML approaches | Satisfied | Original residual, multi-scale, PixelShuffle architecture and alternative/reference analysis are documented. |
| PSNR, SSIM, and LPIPS | Satisfied on procedural trial | All three metrics were freshly recomputed and exactly reproduced; official metrics remain pending. |
| Performance and inference | Partially satisfied | CPU model/end-to-end timing and CUDA selection are implemented; common-H100 and batched throughput are unmeasured. |
| Knowledge-session clarifications | Satisfied in implementation | Out-of-range NoisyLR is preserved, outputs are clipped internally, full I/O timing is separated, and hidden test data is never used for training. |
| Phase 1 submission package | Partially satisfied | PPTX/PDF, code, config, provisional weight, dependencies, results, examples, failure analysis, and README exist; accessible GitHub URL, final official checkpoint/results, and missing team contact fields remain. |

## Output-correctness conclusion

The produced outputs are correct for the implemented KLA contract. Six inputs
produced six matching filenames, all arrays were 256x256 float32, finite, and
within `[0,1]`; the prediction directory contained no non-`.npy` files. The
fresh predictions had a maximum absolute difference of 0.0 versus the prior
verified outputs. Quality improves over bicubic on the procedural trial, but
visual inspection shows residual smoothing of thin structures, so official-data
quality cannot yet be declared complete.
