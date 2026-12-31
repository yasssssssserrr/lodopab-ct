"""Real images for figures/architecture.tex, computed with the model itself: python figures/images.py results/stage1.pt [image]"""
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import physics as p  # noqa: E402
from data import MU_MAX, Images  # noqa: E402
from model import NOISE_LEVEL, load  # noqa: E402


def png(name, a, low, high):
    a = np.clip((a - low) / (high - low), 0, 1)
    Image.fromarray((a * 255).astype(np.uint8)).save(os.path.join(HERE, "img", name + ".png"))


def window(x):  # -1000 to 400 HU, stored transposed
    return ((x[0].float().cpu().numpy().T * MU_MAX - 20) / 19.98) * 1000, -1000, 400


with torch.no_grad():
    i = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    n = torch.from_numpy(Images("obs_validation")[i].astype(np.float32))[None].cuda()
    net = load(sys.argv[1])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        x1 = net(n)
    y, std = p.post_log(n), NOISE_LEVEL * p.noise_std(n)
    s = lambda t: t[0].cpu().numpy().T
    png("counts", s(n), 0, 4300)
    png("fbp", *window(p.fbp(y)))
    png("std", s(std), float(std.min()), float(std.max()))
    png("x1", *window(x1))
    png("truth", *window(torch.from_numpy(Images("gt_validation")[i] / 65535.0)[None]))
