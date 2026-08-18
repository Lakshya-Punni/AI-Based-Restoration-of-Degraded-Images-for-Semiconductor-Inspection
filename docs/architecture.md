# Architecture and design rationale

```mermaid
flowchart LR
    A[NoisyLR 1x128x128] --> B[Range encoder]
    B -->|raw + clipped + overflow| C[Shallow efficient residual blocks]
    C --> D[2x downsampled feature scale]
    D --> E[Multi-scale dilated context]
    E --> F[Upsample and fuse with shallow skip]
    F --> G[PixelShuffle 2x residual head]
    A --> H[Clipped bicubic base]
    G --> I[Base + bounded learned correction]
    H --> I
    I --> J[Restored 1x256x256]
    J --> K[Charbonnier + SSIM + Laplacian + range loss]
```

## Why these components

- **Range encoder:** `raw`, `clip(raw,0,1)`, and `raw-clip(raw,0,1)` preserve all
  measurements while explicitly separating displayable intensity from signed
  noise excursions. This avoids the two common destructive operations found in
  the references: `/255` on normalized arrays and early clipping.
- **Depthwise residual blocks:** spatial filtering is cheap; pointwise expansion
  supplies nonlinear channel mixing. GroupNorm is stable with small batches.
- **Two-scale context:** parallel dilation 1/2/3 filters cover narrow inspection
  edges and wider repetitive structures without a deep U-Net.
- **Bicubic residual path:** the network concentrates capacity on denoising and
  high-frequency correction rather than relearning the full image.
- **Bounded correction:** a `tanh` residual reduces unstable early predictions;
  the final evaluator clamp is applied only at output/metric time.

## Loss

`L = 1.0 L_charbonnier + 0.25 L_ssim + 0.15 L_laplacian + 0.02 L_range`

Charbonnier is robust to outliers, SSIM preserves local structure, Laplacian L1
penalizes missing/false edges, and the light range penalty discourages invalid
intensities without clipping gradients during training.

