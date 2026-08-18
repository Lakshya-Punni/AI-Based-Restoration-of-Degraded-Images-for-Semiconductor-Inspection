# Experiment and ablation protocol

1. Run `validate_dataset.py` and retain its JSON report.
2. Use the deterministic split manifest created by `train.py`; never select the
   best checkpoint on the test set.
3. Report bicubic, a range-unaware ablation (`"range_aware": false`), and the
   range-aware model on the identical held-out filenames.
4. Record PSNR and SSIM on clipped float outputs with `data_range=1.0`.
5. Compute LPIPS only after installing the optional dependency; repeat grayscale
   to three channels and map `[0,1]` to `[-1,1]`.
6. For CUDA timings, synchronize before and after the model. Report model-only
   and end-to-end boundaries separately, with warm-up excluded where stated.
7. Include device, checkpoint, pair count, and whether the data are official or
   procedural in every table.

The checked-in controlled trial proves pipeline execution, not performance on
the official KLA distribution. Official claims require re-running this protocol
after placing the organizer-provided data under `data/`.

