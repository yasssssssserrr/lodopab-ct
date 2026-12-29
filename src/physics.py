"""The LoDoPaB-CT scanner in PyTorch: projection, filtered backprojection (FBP) and the noise simulation.

Batched 2D parallel beam: images (B, 362, 362) with values in [0, 1], sinograms (B, 1000, 513) of line integrals in
metres, the scale of the published measurements. ASTRA works directly on the GPU memory of the tensors; each image of
a batch is one slice of a 3D volume. Everything here runs in float32.
"""
import functools
import math

import astra
import numpy as np
import torch
import torch.nn.functional as F

from data import MU_MAX, PHOTONS, SINO_SHAPE, ZERO_COUNT

SIZE = 0.26  # metres, width of the image
N = 362
N_SIM = 1000  # the organizers project a 1000 x 1000 upsampling of the image
ANGLES, DETS = SINO_SHAPE
DET = SIZE * math.sqrt(2) / DETS  # metres, detector pixel


@functools.lru_cache(maxsize=64)
def _geometry(batch, n):
    """ODL's convention: image[i, j] lies at x_i, y_j, and detector s = x cos(t) + y sin(t), t = (k + 0.5) pi / 1000."""
    vol = astra.create_vol_geom(n, n, batch)
    t = (np.arange(ANGLES) + 0.5) * np.pi / ANGLES
    c, s, o = np.cos(t), np.sin(t), np.zeros(ANGLES)
    d = DET * n / SIZE  # in image pixels, the length unit of the volume
    # ASTRA axes: X is the last image axis (y_j), Y the first one (x_i). Columns: ray, detector centre, u, v.
    vec = np.stack([c, -s, o, o, o, o, d * s, d * c, o, o, o, o + 1], 1)
    return vol, astra.create_proj_geom("parallel3d_vec", batch, DETS, vec)


def _run(kind, vol, sino):
    """ASTRA projection ('FP3D_CUDA', writes sino) or its adjoint ('BP3D_CUDA', writes vol)."""
    vg, pg = _geometry(vol.shape[0], vol.shape[-1])
    links = [astra.data3d.GPULink(t.data_ptr(), t.shape[2], t.shape[1], t.shape[0], t.shape[2] * 4) for t in (vol, sino)]
    torch.cuda.synchronize()  # ASTRA uses its own stream
    ids = [astra.data3d.link("-vol", vg, links[0]), astra.data3d.link("-sino", pg, links[1])]
    cfg = astra.astra_dict(kind)
    if kind.startswith("FP"):
        cfg["VolumeDataId"] = ids[0]
    else:
        cfg["ReconstructionDataId"] = ids[0]
    cfg["ProjectionDataId"] = ids[1]
    alg = astra.algorithm.create(cfg)
    try:
        astra.algorithm.run(alg)
    finally:
        astra.algorithm.delete(alg)
        astra.data3d.delete(ids)


def _prepare(x):
    return x.detach().float().contiguous()


def _forward(x):
    x = _prepare(x)
    out = torch.zeros(x.shape[0], ANGLES, DETS, device=x.device)
    _run("FP3D_CUDA", x, out)
    return out * (SIZE / x.shape[-1])


def _backward(y, n=N):
    y = _prepare(y)
    out = torch.zeros(y.shape[0], n, n, device=y.device)
    _run("BP3D_CUDA", out, y)
    return out * (SIZE / n)


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.n = x.shape[-1]
        return _forward(x)

    @staticmethod
    def backward(ctx, g):
        return _backward(g, ctx.n)


class _Backproject(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y):
        return _backward(y)

    @staticmethod
    def backward(ctx, g):
        return _forward(g)


project = _Project.apply  # A
backproject = _Backproject.apply  # A^T


@functools.lru_cache(maxsize=None)
def _ramp(window, scale, device):
    """Frequency response of the ramp filter, zero padded, built from its exact samples in space (no offset error)."""
    n = 2 ** math.ceil(math.log2(2 * DETS))
    k = torch.fft.fftfreq(n, 1 / n, dtype=torch.float64)
    h = torch.where(k == 0, 0.25, torch.where(k % 2 == 1, -1 / (math.pi * torch.where(k == 0, 1.0, k)) ** 2, 0.0))
    f = torch.fft.rfft(h).real / DET
    w = torch.fft.rfftfreq(n, dtype=torch.float64) * 2 / scale  # 1 at the cut-off
    if window == "hann":
        f = f * torch.where(w <= 1, 0.5 + 0.5 * torch.cos(math.pi * w), 0.0)
    elif window != "ramlak":
        raise ValueError(window)
    return n, f.float().to(device)


def _filter(y, window, scale):
    n, f = _ramp(window, scale, y.device)
    return torch.fft.irfft(torch.fft.rfft(y.float(), n) * f, n)[..., :DETS]


# backproject() integrates over the area that a pixel shadows; FBP needs the plain sum over the angles times pi / 1000
_FBP = math.pi / ANGLES * DET / (SIZE / N) ** 2
# Backprojection interpolates between detector pixels, which averages part of the ramp-filtered noise away. Measured
# on 16 validation images as the ratio of the real noise to the formula without it (tests/test_physics.py checks it).
_INTERPOLATION = 0.705


def fbp(y, window="ramlak", scale=1.0):
    return backproject(_filter(y, window, scale)) * _FBP


def post_log(counts):
    """Photon counts -> line integrals in metres / MU_MAX units, as published."""
    return -torch.log(counts.float().clamp(min=ZERO_COUNT) / PHOTONS) / MU_MAX


def noise_std(counts):
    """Expected standard deviation of the noise in fbp(post_log(counts)), per image pixel."""
    n, f = _ramp("ramlak", 1.0, counts.device)
    h2 = torch.fft.rfft(torch.fft.irfft(f, n) ** 2)
    var = 1 / (counts.float().clamp(min=1) * MU_MAX**2)
    var = torch.fft.irfft(torch.fft.rfft(var, n) * h2, n)[..., :DETS]
    return (backproject(var) * _FBP * math.pi / ANGLES).clamp(min=0).sqrt() * _INTERPOLATION


def expected_counts(x):
    """Noise-free photon counts of images, as in the organizers' create_dataset.py."""
    # half-pixel centres, like skimage.transform.resize(order=1)
    up = F.interpolate(x[:, None].float(), size=(N_SIM, N_SIM), mode="bilinear", align_corners=False)[:, 0]
    return PHOTONS * torch.exp(-MU_MAX * project(up))


def transform(x, k):
    """The k-th of the 8 flips and rotations of images (B, N, N): bit 0 flips axis 1, bit 1 axis 2, bit 2 transposes."""
    dims = [d for b, d in ((1, 1), (2, 2)) if k & b]
    x = x.flip(dims) if dims else x
    return x.transpose(1, 2) if k & 4 else x


def untransform(x, k):
    x = x.transpose(1, 2) if k & 4 else x
    dims = [d for b, d in ((1, 1), (2, 2)) if k & b]
    return x.flip(dims) if dims else x


def transform_sino(y, k):
    """The measurement of transform(x, k), from that of x. Exact: the 1000 angles map onto each other."""
    if k & 1:  # x -> -x: angle t -> pi - t
        y = y.flip(1)
    if k & 2:  # y -> -y: the same, seen from the other side
        y = y.flip((1, 2))
    if k & 4:  # x <-> y: angle t -> pi / 2 - t, and past 0 the ray is seen from the other side
        h = ANGLES // 2
        y = torch.cat([y[:, :h].flip(1), y[:, h:].flip((1, 2))], 1)
    return y


def simulate(x, generator=None):
    """A fresh low-dose measurement of images: Poisson photon counts."""
    with torch.no_grad():
        return torch.poisson(expected_counts(x), generator=generator)
