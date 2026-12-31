"""Compute everything the viewer shows, from the data on disk.

  python viewer/build_assets.py [--model "Label=results/a.pt,results/b.pt" ...] [--validation 12] [--challenge 4]

Without --model it shows the two filtered backprojections and the published denoiser that no training has touched.
Images are stored upright (the dataset stores them transposed), as little-endian uint16.
"""
import argparse
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import physics  # noqa: E402
import predict  # noqa: E402
from data import DRUNET, MU_MAX, ROOT, Images  # noqa: E402
from metrics import NAMES, metrics  # noqa: E402
from model import Unrolled  # noqa: E402

ASSETS = os.path.join(HERE, "dist", "assets")
Z_STEPS = 16  # stored steps per standard deviation of the photon noise


def untrained():
    net = Unrolled(1)
    net.load_denoiser(torch.load(DRUNET, map_location="cpu", weights_only=True))
    net.cuda().eval()

    def run(counts):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return net(counts).clamp(0, 1)

    return run


def method_list(models):
    out = [
        ("fbp", "Filtered backprojection", "No smoothing", lambda c: physics.fbp(physics.post_log(c)).clamp(0, 1)),
        ("fbp_hann", "Smoothed backprojection", "The organizers' baseline", lambda c: predict.fbp_hann(c).clamp(0, 1)),
    ]
    if os.path.exists(DRUNET):
        out.append(("drunet", "Published denoiser", "Never trained on CT", untrained()))
    for i, spec in enumerate(models):
        label, _, paths = spec.partition("=")
        if not paths:
            sys.exit(f'--model needs "Label=file.pt", got {spec!r}')
        files = paths.split(",")
        out.append((f"model{i}", label, f"{len(files)} trained network{'s' * (len(files) > 1)}, 8 turns averaged", predict.Predictor(files)))
    return out


def spread(index, count):
    return [index[int(i)] for i in np.linspace(0, len(index) - 1, min(count, len(index)))]


def counts_of(obs, i):
    return torch.from_numpy(obs[i].astype(np.float32))[None].cuda()


def noise_residual(x, counts):
    """Measured minus expected photons, in standard deviations, and its variance (1: only photon noise is left)."""
    lam = physics.expected_counts(x)
    z = (counts - lam) / lam.clamp(min=0.25).sqrt()
    return z, z[lam > 5].var().item()


def write(folder, name, a):
    a.astype(a.dtype.newbyteorder("<")).tofile(os.path.join(folder, name))


def image16(x):
    return np.rint(x.clamp(0, 1).cpu().numpy() * 65535).astype(np.uint16).T


@torch.no_grad()
def build_case(tmp, split, i, gt, obs, methods):
    case = {"id": f"{split}-{i}", "split": split, "image": i, "methods": {}}
    folder = os.path.join(tmp, case["id"])
    os.makedirs(folder)
    counts = counts_of(obs, i)
    write(folder, "counts.bin", obs[i])
    truth = None
    if gt is not None:
        truth = torch.from_numpy(gt[i] / 65535.0).float()[None].cuda()
        write(folder, "truth.bin", gt[i].T)
    for key, _, _, run in methods:
        x = run(counts)
        z, agreement = noise_residual(x, counts)
        write(folder, f"{key}.bin", image16(x[0]))
        write(folder, f"{key}_z.bin", (z[0] * Z_STEPS).round().clamp(-127, 127).cpu().numpy().astype(np.int8))
        case["methods"][key] = {"agreement": round(agreement, 4)}
        if truth is not None:
            case["methods"][key].update({k: round(v.item(), 5) for k, v in metrics(x, truth).items()})
    # thumbnails in a lung window, -1350 to 150 HU
    best = image16((truth if truth is not None else x)[0]) / 65535.0 * MU_MAX
    hu = (best - 20) / (20 - 0.02) * 1000
    thumb = Image.fromarray((np.clip((hu + 1350) / 1500, 0, 1) * 255).astype(np.uint8)).resize((112, 112), Image.LANCZOS)
    thumb.save(os.path.join(folder, "thumb.png"))
    return case


@torch.no_grad()
def build_scores(gt, obs, methods, index):
    rows = {key: [] for key, *_ in methods}
    for i in index:
        counts, truth = counts_of(obs, i), torch.from_numpy(gt[i] / 65535.0).float()[None].cuda()
        for key, _, _, run in methods:
            rows[key].append({"image": i, **{k: round(v.item(), 5) for k, v in metrics(run(counts), truth).items()}})
    return {key: {"mean": {k: float(np.mean([r[k] for r in v])) for k in NAMES}, "images": v} for key, v in rows.items()}


def training_curves():
    curves = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "*.csv"))):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if rows and {"step", "hours", *NAMES} <= set(rows[0]):  # evaluate.py writes other tables next to these
            curves[os.path.basename(path)[:-4]] = [{k: float(r[k]) for k in ("step", "hours", *NAMES)} for r in rows]
    return curves


def swap(new, folder):
    """Put the folder `new` in the place of `folder`. An open file stops this on Windows before anything is lost."""
    old = folder + ".old"
    shutil.rmtree(old, ignore_errors=True)
    if os.path.exists(folder):
        os.rename(folder, old)
    os.rename(new, folder)
    shutil.rmtree(old, ignore_errors=True)


def main(argv=None, assets=ASSETS):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], metavar="LABEL=FILE[,FILE]")
    ap.add_argument("--validation", type=int, default=12)
    ap.add_argument("--challenge", type=int, default=4)
    ap.add_argument("--score-images", type=int, default=128)
    a = ap.parse_args(argv)
    gt, obs, blind = Images("gt_validation"), Images("obs_validation"), Images("obs_challenge")
    both = sorted(set(gt.index) & set(obs.index))
    if not both:
        sys.exit("fetch gt_validation and obs_validation first (src/data.py)")
    methods = method_list(a.model)
    tmp = assets + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    cases = [build_case(tmp, "validation", i, gt, obs, methods) for i in spread(both, a.validation)]
    if len(blind):
        cases += [build_case(tmp, "challenge", i, None, blind, methods) for i in spread(blind.index, a.challenge)]
    scored = spread(both, a.score_images)
    manifest = {
        "methods": [{"id": k, "label": label, "note": note} for k, label, note, _ in methods],
        "cases": cases,
        "scores": build_scores(gt, obs, methods, scored),
        "scored": len(scored),
        "validation_size": 3522,
        "training": training_curves(),
        "z_steps": Z_STEPS,
        "mu_max": MU_MAX,
    }
    shutil.copy(os.path.join(ROOT, "figures", "architecture.png"), os.path.join(HERE, "dist"))
    with open(os.path.join(tmp, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    swap(tmp, assets)
    size = sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(assets) for n in names)
    print(f"{len(cases)} cases, {len(methods)} methods, {len(scored)} scored images, {size / 1e6:.0f} MB in {assets}")


if __name__ == "__main__":
    main()
