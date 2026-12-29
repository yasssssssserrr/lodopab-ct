"""Reconstruct the challenge set and pack the zip for the website. You upload it yourself.

  python src/submit.py NAME --weights A.pt [B.pt ...] [--no-tta] [--batch 2]

Writes results/submissions/NAME/reco_000.hdf5 ... reco_028.hdf5 and NAME.zip. After a stop, the same command goes on
with the missing files.
"""
import argparse
import hashlib
import io
import json
import os
import sys
import zipfile

import h5py
import numpy as np
import torch

from data import IMAGE_SHAPE, LEN, PER_FILE, ROOT, Images, atomic_write
from predict import Predictor

COUNT = LEN["challenge"]


def file_shapes():
    return {f"reco_{i:03d}.hdf5": (min(PER_FILE, COUNT - i * PER_FILE), *IMAGE_SHAPE) for i in range(-(-COUNT // PER_FILE))}


def write_file(path, a):
    a = np.rint(a * 65536) / 65536  # steps of 1.5e-5 change no score, and the zip gets much smaller

    def write(f):
        with h5py.File(f, "w") as h:
            h.create_dataset("data", data=a.astype(np.float32))

    atomic_write(path, write)


def check(zip_path):
    """Read the finished zip back the way the website does. Raises on anything that it would reject or score wrongly."""
    want = file_shapes()
    with zipfile.ZipFile(zip_path) as z:
        if z.namelist() != list(want):
            raise ValueError(f"wrong files in the zip: {z.namelist()}")
        for name, shape in want.items():
            with h5py.File(io.BytesIO(z.read(name)), "r") as f:
                d = f["data"]
                if d.shape != shape or d.dtype != np.float32:
                    raise ValueError(f"{name}: {d.shape} {d.dtype}, expected {shape} float32")
                a = d[:]
            if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                raise ValueError(f"{name}: values outside [0, 1] or not finite")
            if (a.std((1, 2)) == 0).any():
                raise ValueError(f"{name}: an empty image")


def pack(folder, zip_path):
    with zipfile.ZipFile(zip_path + ".tmp", "w", zipfile.ZIP_DEFLATED) as z:
        for name in file_shapes():
            z.write(os.path.join(folder, name), name)
    check(zip_path + ".tmp")
    os.replace(zip_path + ".tmp", zip_path)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("--weights", nargs="+", required=True, help="files of train.py, or fbp for the baseline")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--batch", type=int, default=2)
    a = ap.parse_args(argv)
    obs = Images("obs_challenge")
    if not obs.complete:
        sys.exit(f"{len(obs)} of {COUNT} challenge measurements on disk: run src/data.py fetch obs_challenge")
    folder = os.path.join(ROOT, "results", "submissions", a.name)
    os.makedirs(folder, exist_ok=True)
    made_by = {"weights": [w if w == "fbp" else digest(w) for w in a.weights], "tta": not a.no_tta}
    note = os.path.join(folder, "made_by.json")
    if os.path.exists(note):
        with open(note) as f:
            if json.load(f) != made_by:
                sys.exit(f"{folder} holds files of other weights or settings: choose another name")
    with open(note, "w") as f:
        json.dump(made_by, f)
    predictor = None
    for i, (name, shape) in enumerate(file_shapes().items()):
        path = os.path.join(folder, name)
        if os.path.exists(path):
            continue
        predictor = predictor or Predictor(a.weights, not a.no_tta)
        out = np.empty(shape, np.float32)
        for b in range(0, shape[0], a.batch):
            idx = range(i * PER_FILE + b, i * PER_FILE + min(b + a.batch, shape[0]))
            out[b : b + a.batch] = predictor(torch.from_numpy(np.stack([obs[j] for j in idx]).astype(np.float32)).cuda()).cpu().numpy()
        write_file(path, out)
        print(name, flush=True)
    pack(folder, folder + ".zip")
    print(f"checked: {folder}.zip ({os.path.getsize(folder + '.zip') / 1e6:.0f} MB, {COUNT} images). Upload it on the challenge website.")


if __name__ == "__main__":
    main()
