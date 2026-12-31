"""LoDoPaB-CT data: download without storing the zips, and read access.

  python src/data.py fetch SPLIT [--files N] [--jobs 2]     SPLIT: see SOURCES, or 'weights'
  python src/data.py status

Zip members are read one by one over HTTP and stored as .npy, so the disk never holds a zip next to its copy.
Images are uint16 (x * 65535). Measurements are uint16 photon counts, which is what the organizers sampled: the
published post-log values are only their logarithm, so nothing is lost. Run again after an interruption.
"""
import argparse
import hashlib
import http.client
import io
import os
import shutil
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import truststore

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DATA = os.path.join(ROOT, "data")
PER_FILE = 128
IMAGE_SHAPE = (362, 362)
SINO_SHAPE = (1000, 513)
PHOTONS = 4096
ZERO_COUNT = 0.1  # the organizers replace a count of zero by this before the logarithm
MU_MAX = 3071 * (20 - 0.02) / 1000 + 20  # 1/m, the attenuation that an image value of 1 stands for
LEN = {"train": 35820, "validation": 3522, "test": 3553, "challenge": 3678}
SOURCES = {
    "gt_train": (3384092, "ground_truth_train"),
    "gt_validation": (3384092, "ground_truth_validation"),
    "gt_test": (3384092, "ground_truth_test"),
    "obs_validation": (3384092, "observation_validation"),
    "obs_test": (3384092, "observation_test"),
    "obs_challenge": (3874937, "observation_challenge"),
}
DRUNET_URL = "https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth"
DRUNET = os.path.join(DATA, "drunet_gray.pth")
DRUNET_SHA256 = "e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4"
KEEP_FREE = 5e9  # bytes of disk that a download never uses


def http_get(url, method="GET", first=None, last=None, tries=8):
    """Headers and body, optionally of a byte range. Waits as long as the server asks when it has had enough requests."""
    headers = {} if first is None else {"Range": f"bytes={first}-{last}"}
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers, method=method), timeout=120) as r:
                if headers and r.status != 206:
                    raise OSError(f"server ignored the byte range (status {r.status})")
                return r.headers, r.read()
        except (OSError, http.client.HTTPException) as e:
            code = getattr(e, "code", None)
            if attempt == tries - 1 or (code and code < 500 and code != 429):
                raise
            asked = e.headers.get("Retry-After", "") if code else ""
            wait = int(asked) + 1 if asked.isdigit() else (60 if code == 429 else 5) * (attempt + 1)
            print(f"{e}: next try in {wait} s", flush=True)
            time.sleep(wait)


class RemoteFile(io.RawIOBase):
    """Read-only file over HTTP ranges, enough for zipfile."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(http_get(url, "HEAD")[0]["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def readinto(self, buf):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(buf)) - 1
        chunk = http_get(self.url, first=self.pos, last=end)[1]
        buf[: len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def to_counts(post_log):
    """Post-log measurements -> photon counts. Refuses data that does not hold integer counts."""
    n = np.exp(-post_log.astype(np.float64) * MU_MAX) * PHOTONS
    counts = np.rint(n)
    off = np.abs(n - counts)[counts > 0]
    if off.size and off.max() > 0.05:
        raise ValueError(f"measurements are not integer photon counts (off by {off.max():.3f})")
    return counts.astype(np.uint16)


def to_uint16(image):
    if image.min() < 0 or image.max() > 1:
        raise ValueError(f"image values outside [0, 1]: {image.min()} .. {image.max()}")
    return np.rint(image * 65535.0).astype(np.uint16)


def part_path(split, i):
    return os.path.join(DATA, split, f"{i:03d}.npy")


def n_parts(split):
    return -(-LEN[split.split("_")[1]] // PER_FILE)


def atomic_write(path, write, wait=60):
    """Write a file so that a crash or a power loss leaves the old one or the new one, never half of it."""
    with open(path + ".tmp", "w+b") as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    end = time.time() + wait
    while True:
        try:
            return os.replace(path + ".tmp", path)
        except PermissionError:  # Windows: another program is reading the old file at this moment
            if time.time() > end:
                raise
            time.sleep(0.5)


def save_npy(path, a):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write(path, lambda f: np.save(f, a))


def zip_url(split):
    record, name = SOURCES[split]
    return f"https://zenodo.org/records/{record}/files/{name}.zip"


def zip_directory(split):
    with zipfile.ZipFile(io.BufferedReader(RemoteFile(zip_url(split)), 1 << 20)) as z:
        return {m.filename: m for m in z.infolist()}


def read_member(url, m):
    """One file of a remote zip with a single request."""
    spare = 4096  # the header in front of the data can be longer than in the directory
    raw = http_get(url, first=m.header_offset, last=m.header_offset + 30 + len(m.filename) + spare + m.compress_size)[1]
    begin = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
    packed = raw[begin : begin + m.compress_size]
    out = zlib.decompress(packed, -15) if m.compress_type == zipfile.ZIP_DEFLATED else packed
    if len(out) != m.file_size or zlib.crc32(out) != m.CRC:
        raise OSError(f"{m.filename} arrived damaged")
    return out


def fetch_part(split, i, members):
    path = part_path(split, i)
    if shutil.disk_usage(ROOT).free < KEEP_FREE:
        raise SystemExit(f"stopped: less than {KEEP_FREE / 1e9:.0f} GB free on this disk")
    raw = read_member(zip_url(split), members[f"{SOURCES[split][1]}_{i:03d}.hdf5"])
    count = min(PER_FILE, LEN[split.split("_")[1]] - i * PER_FILE)
    with h5py.File(io.BytesIO(raw), "r") as f:
        a = f["data"][:count]
    save_npy(path, (to_uint16 if split.startswith("gt") else to_counts)(a))
    return f"{split} {i:03d} {a.shape}"


def fetch(split, files=None, jobs=2):
    todo = [i for i in range(min(files or n_parts(split), n_parts(split))) if not os.path.exists(part_path(split, i))]
    if not todo:
        print(split, "is already there")
        return
    members = zip_directory(split)
    with ThreadPoolExecutor(jobs) as ex:
        for msg in ex.map(lambda i: fetch_part(split, i, members), todo):
            print(msg, flush=True)


def fetch_weights():
    if os.path.exists(DRUNET):
        return
    os.makedirs(DATA, exist_ok=True)
    with urllib.request.urlopen(DRUNET_URL, timeout=120) as r, open(DRUNET + ".tmp", "wb") as f:
        shutil.copyfileobj(r, f)
    with open(DRUNET + ".tmp", "rb") as f:
        found = hashlib.sha256(f.read()).hexdigest()
    if found != DRUNET_SHA256:
        raise SystemExit(f"drunet_gray.pth arrived incomplete or changed (sha256 {found}): try again")
    os.replace(DRUNET + ".tmp", DRUNET)


class Images:
    """The stored slices of one split ('gt_train', 'obs_challenge', ...), as uint16 arrays by global index."""

    def __init__(self, split):
        self.split, self.parts = split, {}
        for i in range(n_parts(split)):
            if os.path.exists(part_path(split, i)):
                self.parts[i] = np.load(part_path(split, i), mmap_mode="r")
        self.index = [i * PER_FILE + k for i, p in self.parts.items() for k in range(len(p))]
        self.complete = len(self.index) == LEN[split.split("_")[1]]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        return np.array(self.parts[idx // PER_FILE][idx % PER_FILE])


def status():
    for split in SOURCES:
        s = Images(split)
        print(f"{split:16s} {len(s):6d} of {LEN[split.split('_')[1]]:6d}" + ("  complete" if s.complete else ""))
    print(f"{'drunet_gray.pth':16s} {'there' if os.path.exists(DRUNET) else 'missing'}")
    print(f"free disk {shutil.disk_usage(ROOT).free / 1e9:.1f} GB")


if __name__ == "__main__":
    truststore.inject_into_ssl()  # use the certificates of the operating system
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("split", choices=[*SOURCES, "weights"])
    f.add_argument("--files", type=int, help="only the first N files of the split")
    f.add_argument("--jobs", type=int, default=2)
    sub.add_parser("status")
    a = ap.parse_args()
    if a.cmd == "status":
        status()
    elif a.split == "weights":
        fetch_weights()
    else:
        fetch(a.split, a.files, a.jobs)
