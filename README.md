# LoDoPaB-CT reconstruction

A pipeline for the [LoDoPaB-CT challenge](https://lodopab.grand-challenge.org/): turn low-dose CT measurements of the chest (1000 directions, 513 detector pixels, 4096 photons per pixel) into images of 362 × 362 pixels. **No network has been trained yet.** What has been measured so far is in [results/RESULTS.md](results/RESULTS.md).

## Method

1. **Scanner model** (`src/physics.py`). The organizers' simulation, on the GPU and with gradients. Checked against their real measurements: the leftover has exactly the spread of photon noise.
2. **Fresh noise at every step.** Training measurements are simulated from the images while training. The network never sees the same noise twice, and the 30 GB of training measurements are not needed.
3. **Unrolled network** (`src/model.py`). A denoiser (DRUNet, started from its published weights) cleans the filtered backprojection. The result is projected again and compared with the measured photons, and what does not fit goes into the next pass.
4. **Trained on the score.** The loss is PSNR plus SSIM as the challenge computes them.
5. **Averaging.** Averaged weights, 8 flips and turns that the scanner geometry allows exactly, and several networks.

Why this way: [ItNet](https://arxiv.org/abs/2206.07050) (36.47 dB) showed that repeated comparison with the measurement helps, and [Selig et al.](https://arxiv.org/abs/2403.03551) (36.43 dB) that a pretrained DRUNet alone gets almost as far. This combines the two. Whether it beats them is open until it is trained: Selig et al. trained for 528 epochs, and the commands below train for about 22 (one pass) and 11 (four passes). First place has 36.60 dB (29 December 2026).

## Setup

```powershell
py -3.10 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Run

Every command goes on where it stopped if you start it again. Training needs `--resume` for that.

```powershell
# 1. Data: about 25 GB of traffic, 17 GB on disk
.venv\Scripts\python src\data.py fetch weights
.venv\Scripts\python src\data.py fetch gt_train
.venv\Scripts\python src\data.py fetch gt_validation
.venv\Scripts\python src\data.py fetch obs_validation
.venv\Scripts\python src\data.py fetch obs_challenge

# 2. One pass: about 14 hours on an idle RTX 5060 Ti
.venv\Scripts\python src\train.py stage1 --passes 1

# 3. Four passes: about 2 days
.venv\Scripts\python src\train.py stage2 --passes 4 --init results\stage1.pt --batch 2 --lr 5e-5 --save-memory

# 4. Score on validation images, compared image by image
.venv\Scripts\python src\evaluate.py results\eval_stage1.csv --weights results\stage1.pt
.venv\Scripts\python src\evaluate.py results\eval_stage2.csv --weights results\stage2.pt --against results\eval_stage1.csv

# 5. Submission: about 1.6 hours per four-pass network, checked before it is called finished
.venv\Scripts\python src\submit.py first --weights results\stage2.pt
```

The zip is in `results\submissions\`. You upload it yourself. The challenge allows 3 submissions per day.

Both times assume that nothing else uses the GPU. Training starts only when the data is complete, so that a run never silently learns from a part of it.

To train in pieces, add `--minutes 480` and go on later with the same command plus `--resume`. For several networks, train again with another `--seed` and give all files to `--weights`.

## Viewer

```powershell
.venv\Scripts\python viewer\build_assets.py --model "Stage 2=results\stage2.pt"
.venv\Scripts\python viewer\serve.py
```

Then open http://127.0.0.1:4330. It compares any two methods or the ground truth (divider, side by side, difference in HU), shows the measurement and what the image leaves unexplained in it, and links every pixel to its place in the measurement. Without `--model` it shows the methods that need no training.

## Tests

```powershell
.venv\Scripts\python -m pytest -q tests
node --test viewer/test_viewer.mjs
```

## Rules this project keeps

- Validation images are never trained on. `--splits train test` adds the public test images for a final network. Its scores on the test images mean nothing then.
- No LIDC-IDRI data and no weights trained on it. The challenge images come from that collection, so its originals contain the answers.
