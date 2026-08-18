# Reference implementation audit

Audit date: 18 August 2026. The four repositories below were treated as ideas
and evidence, not as source code to copy. None exposed an explicit repository
license file in the inspected default branch, so their code and weights are not
redistributed by WaferRangeRestore.

| Repository | Data / preprocessing | Architecture and training | Evaluation / inference | Observed limitations |
|---|---|---|---|---|
| [Rahman-001](https://github.com/Rahman-001/AI-Based-Restoration-of-Degraded-Images-for-Semiconductor-Inspection/tree/main) | Paired 128x128 NoisyLR and 256x256 GT; preserves raw range; synchronized crop/flip/rotation; optional added Gaussian/speckle noise | Approx. 6M-parameter RRDB-lite, noise head, channel attention, PixelShuffle, bicubic residual; Charbonnier then Charbonnier + SSIM + Sobel + FFT; AdamW + cosine | Correct clipping/data range for PSNR and SSIM; grayscale repeated and mapped to `[-1,1]` for LPIPS; same-name `.npy` output | `requirements.txt` is a large machine dump with a personal local package path and implausible/unavailable pins; inference headline timing excludes I/O; preview flag cannot be disabled; no explicit license |
| [lords-coder / semicon-restoration](https://github.com/lords-coder/semicon-restoration) | Paired arrays but divides both NoisyLR and already-normalized GT by 255 | RestoreNet with residual blocks, channel attention, PixelShuffle; fresh model loop starts at epoch 300; hard-coded paths | Evaluation loads a checkpoint name absent from the tree, emits PNG only, and restore menu applies percentile stretching | Dividing GT `[0,1]` by 255 invalidates the reported ~74 dB training PSNR; no held-out metric pipeline; GPU timing lacks synchronization; fresh optimizer/model is not a true resume; no explicit license |
| [kirthick77 / noizero](https://github.com/kirthick77/noizero) | Correctly leaves arrays in float range; fixed 300-sample validation split; synchronized flips | ConvAutoencoder denoiser followed by WDSR; L1 + SSIM; Adam; 150 epochs | Same-name `.npy` output; README reports PSNR 27.03 and SSIM 0.7593, LPIPS not reported | Training paths/config are source constants; no scheduler or per-epoch validation; saves a checkpoint every epoch; architecture is explicitly adapted from Villar et al.; no runtime metric; no explicit license |
| [Krish-sethi-1509 / kla-image-restoration](https://github.com/Krish-sethi-1509/kla-image-restoration) | Paired arrays with a seeded 90/10 split; no range normalization | Approx. 7.9M U-Net with BatchNorm and PixelShuffle; L1 + 0.3(1-SSIM); Adam + ReduceLROnPlateau | Same-name `.npy` output; README reports 25.86 dB, 0.7607 SSIM and 15.5 ms on T4 | Heavier than needed for 128x128 grayscale input; no augmentation or LPIPS implementation; validation split is random but no manifest; the inspected weight object was not usable as ordinary Git content; no explicit license |

## Compatibility conclusion

All four implementations assume the same essential KLA geometry and filename
pairing: one-channel 128x128 degraded arrays mapped to 256x256 targets. Their
README descriptions are compatible with the organizer documentation, but the
actual dataset bytes and split manifests are not present in each repository, so
identical dataset versions or identical validation partitions cannot be proven.
Cross-repository headline metrics are therefore not directly comparable.

## Ideas retained and independently reimplemented

- Residual reconstruction over an interpolated base, because the output should
  preserve low-frequency structure while learning missing detail.
- Efficient 2x PixelShuffle reconstruction.
- Structural and edge-aware losses alongside a robust reconstruction loss.
- Exact same-filename `.npy` outputs and correct PSNR/SSIM data range.

WaferRangeRestore adds a lossless range-aware input representation, a compact
two-scale depthwise residual backbone, explicit split manifests, strict data
validation, atomic checkpoints, and separate model-only/end-to-end timing.

