# Two-minute demo flow

1. Show one raw `NoisyLR/*.npy` file and its out-of-range min/max.
2. Run `scripts/inference.py` with an input directory and output directory.
3. Open the generated same-name restored `.npy` preview.
4. Show the four-panel `Ground truth | Degraded+bicubic | Restored | Difference` image.
5. Open `metrics_summary.json` for PSNR, SSIM, and LPIPS status.
6. Open the sibling `<output-name>_runtime.json` and distinguish model-only from
   end-to-end time; confirm the prediction directory itself contains only `.npy`.

Do not use the procedural trial as if it were an official leaderboard result.
