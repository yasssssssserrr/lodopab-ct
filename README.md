# LoDoPaB-CT reconstruction

A pipeline for the [LoDoPaB-CT challenge](https://lodopab.grand-challenge.org/): turn low-dose CT measurements of the chest (1000 directions, 513 detector pixels, 4096 photons per pixel) into images of 362 × 362 pixels. The final network is stage 1 (pass 1 alone), first on the challenge leaderboard on 31 December 2026 with 36.65 dB. Stage 2 (passes 2 to 4) is built and tested but was not trained. What has been measured so far is in [results/RESULTS.md](results/RESULTS.md).

**[Open the viewer](https://yasssssssserrr.github.io/lodopab-ct/)**: compare the reconstructions with the ground truth and the measurement in the browser.

## Method

![Architecture: scanner physics and a pretrained denoiser, unrolled over four passes](figures/architecture.png)

*Architecture. **The winning submission uses pass 1 only**; passes 2 to 4 were not trained. (a) The photon counts give a first image x₀ (filtered backprojection) and a map σ of its expected noise. Pass 1 cleans the image; passes 2 to 4 compare it with the measurement and correct it. (b) A later pass projects the image with the scanner model A, and feeds the difference to the measurement back in two ways: filtered (FBP) and weighted by the photon counts (g). h are the features before the last layer. (c) The denoiser, [DRUNet](https://arxiv.org/abs/2008.13751). SSIM₁ is the SSIM with data range 1; σ includes a factor of 1.5; the networks see the 362 × 362 image with a mirrored border of 3 pixels. The images are validation image 0, with x₁ from the finished stage 1. Data: [LoDoPaB-CT](https://doi.org/10.5281/zenodo.3384092), CC BY 4.0. Vector version: [architecture.pdf](figures/architecture.pdf).*

1. **Scanner model** (`src/physics.py`). The organizers' simulation, on the GPU and with gradients. Checked against their real measurements: the leftover has exactly the spread of photon noise.
2. **Fresh noise at every step.** Training measurements are simulated from the images while training. The network never sees the same noise twice, and the 30 GB of training measurements are not needed.
3. **Unrolled network** (`src/model.py`). A denoiser (DRUNet, started from its published weights) cleans the filtered backprojection. The result is projected again and compared with the measured photons, and what does not fit goes into the next pass.
4. **Trained on the score.** The loss is PSNR plus SSIM as the challenge computes them.
5. **Averaging.** Averaged weights, and 8 flips and turns that the scanner geometry allows exactly. Several networks can be averaged too; the winning submission used one.

Why this way: [ItNet](https://arxiv.org/abs/2206.07050) (36.47 dB) showed that repeated comparison with the measurement helps, and [Selig et al.](https://arxiv.org/abs/2403.03551) (36.43 dB) that a pretrained DRUNet alone gets almost as far. The design combines the two. Pass 1 alone reached 36.65 dB on the challenge set after about 22 epochs of training; Selig et al. trained for 528. What passes 2 to 4 would add was not measured.

## Setup

```powershell
py -3.10 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Run

The downloads, training and the submission go on where they stopped if you start them again. Training needs `--resume` for that. Scoring starts from the beginning and never overwrites a file.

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

# 5. Submission: about 0.3 hours for one pass, 1.6 hours for four, checked before it is called finished
.venv\Scripts\python src\submit.py stage1 --weights results\stage1.pt
```

The zip is in `results\submissions\`. You upload it yourself. The challenge allows 3 submissions per day.

Both times assume that nothing else uses the GPU. Training starts only when the data is complete, so that a run never silently learns from a part of it.

To train in pieces, add `--minutes 480` and go on later with the same command plus `--resume`. For several networks, train again with another `--seed` and give all files to `--weights`.

## Viewer

```powershell
.venv\Scripts\python viewer\build_assets.py --model "Stage 1=results\stage1.pt" --score-images 256
.venv\Scripts\python viewer\serve.py
```

Then open http://127.0.0.1:4330. It compares any two methods or the ground truth (divider, side by side, difference in HU), shows the measurement and what the image leaves unexplained in it, and links every pixel to its place in the measurement. Without `--model` it shows the methods that need no training. The website is a copy of the finished folder `viewer/dist` on the branch `gh-pages`. A push to `main` does not change it. To update it, build the images as above, then:

```powershell
# only the first time
git clone --depth 1 --branch gh-pages https://github.com/yasssssssserrr/lodopab-ct.git ..\lodopab-site

robocopy viewer\dist ..\lodopab-site /MIR /XD .git assets.tmp assets.old /XF .nojekyll
git -C ..\lodopab-site add -A
git -C ..\lodopab-site commit -m "docs: update the website"
git -C ..\lodopab-site push
```

## Tests

```powershell
.venv\Scripts\python -m pytest -q tests
node --test viewer/test_viewer.mjs
```

## Rules this project keeps

- Validation images are never trained on. `--splits train test` adds the public test images for a final network. Its scores on the test images mean nothing then.
- No LIDC-IDRI data and no weights trained on it. The challenge images come from that collection, so its originals contain the answers.

## Licence and credits

The code is under the [MIT licence](LICENSE). The denoiser and its published weights come from [KAIR](https://github.com/cszn/KAIR) (Kai Zhang, MIT). The CT data are [LoDoPaB-CT](https://doi.org/10.5281/zenodo.3384092) and its [challenge set](https://doi.org/10.5281/zenodo.3874937) (Leuschner et al., CC BY 4.0). They are not in this repository, apart from the small images in the figure.

This is research on a public benchmark, not a medical device.
