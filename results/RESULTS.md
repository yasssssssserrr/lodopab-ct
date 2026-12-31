# Results

All 3522 validation images, measured with the organizers' own measurements, 29 and 30 December 2026.

| Method | PSNR (dB) | SSIM | PSNR, range 1 (dB) | SSIM, range 1 |
|---|---|---|---|---|
| Filtered backprojection | 23.80 | 0.392 | 27.96 | 0.504 |
| Smoothed backprojection (Hann, the organizers' baseline) | 31.24 | 0.778 | 35.41 | 0.869 |
| Published DRUNet, never trained on CT | 33.78 | 0.827 | 37.95 | 0.903 |
| Stage 1 after 10,000 of 200,000 steps (about 1 hour) | 37.12 | 0.886 | 41.28 | 0.938 |
| Stage 1, finished (14.7 hours) | 37.36 | 0.891 | 41.52 | 0.940 |
| Stage 1, finished, 8 flips and turns averaged | 37.41 | 0.891 | 41.57 | 0.941 |

**These numbers cannot be compared directly with the leaderboard.** The challenge images are harder:

| On the challenge set | PSNR (dB) | SSIM | PSNR, range 1 (dB) | SSIM, range 1 |
|---|---|---|---|---|
| The same baseline ([Selig et al.](https://arxiv.org/abs/2403.03551), table 1) | 30.19 | 0.727 | 34.46 | 0.836 |
| U-Net of the organizers (same table) | 36.00 | 0.862 | 40.28 | 0.923 |
| huangbz, first place until 30 December 2026 | 36.60 | 0.87 | 40.87 | 0.93 |
| **Stage 1, 8 flips and turns averaged: first place, 30 December 2026** | **36.65** | **0.87** | **40.92** | **0.93** |

The submission ranks first in all four metrics ([leaderboard](https://lodopab.grand-challenge.org/evaluation/challenge/leaderboard/), seen on 31 December 2026). From validation to challenge it loses 0.76 dB; the baseline loses 1.05 dB.

Averaging 8 flips and turns adds 0.050 dB to stage 1 (standard error 0.0004, all 3522 images).

## Checks of the scanner model

On 16 validation images with the organizers' measurements:

| Check | Result | Ideal |
|---|---|---|
| Mean of measured minus expected photons, in standard deviations | 0.0000 | 0 |
| Its variance | 0.9992 | 1 |
| The same with the image transposed, which must fail | 1455 | |
| The same with the detector flipped, which must fail | 77.6 | |

## Speed

RTX 5060 Ti 16 GB. Training: mean step time with no other job on the GPU. While another job used it, steps took several times longer. Challenge set: best of 4.

| Work | Time | Memory |
|---|---|---|
| Training, 1 pass, batch 4 | 64 ms per image, 14 hours for 200,000 steps | 3.4 GB |
| Training, 4 passes, batch 2, `--save-memory` | 440 ms per image, 49 hours for 200,000 steps | 3.7 GB |
| Challenge set, 1 pass, 8 turns | 0.3 hours | |
| Challenge set, 4 passes, 8 turns | 1.6 hours | |
