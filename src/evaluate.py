"""Leaderboard metrics on public images, per image.

  python src/evaluate.py OUT.csv --weights fbp | A.pt [B.pt ...] [--no-tta] [--split validation] [--images 256] [--against OTHER.csv]

--against compares image by image, which shows differences far smaller than the spread between images. Its standard error
treats images as independent. Neighbouring slices of a patient are not, so the true one is larger.
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

import physics
from data import Images
from metrics import NAMES, metrics
from predict import Predictor


def read(path):
    with open(path, newline="") as f:
        return {int(r["image"]): {k: float(r[k]) for k in NAMES} for r in csv.DictReader(f)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--images", type=int, default=0, help="evenly spaced subset (0: all on disk)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--against")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        sys.exit(f"{a.out} exists: choose another name or delete it")
    gt, obs = Images("gt_" + a.split), Images("obs_" + a.split)
    index = sorted(set(gt.index) & set(obs.index))  # only the organizers' own measurements count here
    if not index:
        sys.exit(f"fetch gt_{a.split} and obs_{a.split} first")
    if a.images and a.images < len(index):
        index = [index[int(i)] for i in np.linspace(0, len(index) - 1, a.images)]
    predictor, rows = Predictor(a.weights, not a.no_tta), []
    for b in range(0, len(index), a.batch):
        part = index[b : b + a.batch]
        x = predictor(torch.from_numpy(np.stack([obs[i] for i in part]).astype(np.float32)).cuda())
        m = metrics(x, torch.from_numpy(np.stack([gt[i] for i in part]) / 65535.0).cuda())
        rows += [{"image": i, **{k: m[k][j].item() for k in NAMES}} for j, i in enumerate(part)]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} {a.split} images" + ("" if gt.complete and obs.complete and not a.images else " (not the whole split)"))
    other = read(a.against) if a.against else {}
    for k in NAMES:
        v = np.array([r[k] for r in rows])
        line = f"{k:7s} {v.mean():8.4f} +- {v.std():.4f}"
        both = [(r[k], other[r["image"]][k]) for r in rows if r["image"] in other]
        if len(both) > 1:
            d = np.array([p - q for p, q in both])
            line += f"   difference {d.mean():+.4f} +- {d.std(ddof=1) / len(d) ** 0.5:.4f} (standard error, {len(d)} images)"
        print(line)


if __name__ == "__main__":
    main()
