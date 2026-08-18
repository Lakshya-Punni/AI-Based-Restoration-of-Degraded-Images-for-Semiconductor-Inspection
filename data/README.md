# Dataset placement

Project team: Lakshya and Ekansh.

The KLA dataset is not redistributed here. Obtain it from the organizer-provided
dataset link and preserve the paired filenames:

```text
data/train/NoisyLR/000000.npy   # degraded 128 x 128 float32
data/train/GT/000000.npy        # target   256 x 256 float32 in [0, 1]
data/test/NoisyLR/000000.npy
```

NoisyLR values may fall outside `[0, 1]`; do not divide by 255 and do not clip
before the range-aware input encoder. Run `scripts/validate_dataset.py` before
training. The procedural dataset produced by `scripts/generate_synthetic.py` is
for engineering validation only and is not a substitute for official results.
