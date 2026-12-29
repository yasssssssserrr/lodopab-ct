# Results

No network has been trained. These are methods that need no training, on **128 of the 3522 validation images** (the first file), so the means are preliminary. Measured with `src/evaluate.py` on the organizers' own measurements, 29 December 2026.

| Method | PSNR (dB) | SSIM | PSNR, range 1 (dB) | SSIM, range 1 |
|---|---|---|---|---|
| Filtered backprojection | 23.77 | 0.385 | 27.62 | 0.488 |
| Smoothed backprojection (Hann, the organizers' baseline) | 31.65 | 0.782 | 35.49 | 0.869 |
| Published DRUNet, never trained on CT | 33.97 | 0.832 | 37.81 | 0.902 |
| *First place on the challenge set, 29 December 2026* | *36.60* | *0.87* | *40.87* | *0.93* |

Averaging 8 flips and turns adds 0.051 dB to the untrained DRUNet (32 images).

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
