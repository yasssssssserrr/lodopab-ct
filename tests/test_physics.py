"""The scanner model against the organizers' real measurements (needs the first validation files, see README)."""
import math

import numpy as np
import pytest
import torch

import physics as p
from data import Images

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.fixture(scope="module")
def pair():
    gt, obs = Images("gt_validation"), Images("obs_validation")
    if len(gt) < 16 or len(obs) < 16:
        pytest.skip("validation sample not downloaded")
    x = torch.from_numpy(np.stack([gt[i] for i in range(16)]) / 65535.0).float().cuda()
    n = torch.from_numpy(np.stack([obs[i] for i in range(16)]).astype("f4")).cuda()
    return x, n


def z_score(x, n):
    lam = p.expected_counts(x)
    return ((n - lam) / lam.sqrt()), lam > 5


def test_real_measurements_are_poisson_around_the_simulated_counts(pair):
    z, ok = z_score(*pair)
    assert abs(z[ok].mean()) < 0.002 and abs(z[ok].var() - 1) < 0.01
    assert z.mean((0, 2)).abs().max() < 0.06  # no angle stands out (about 5 standard errors)
    assert (z.var((0, 2)) - 1).abs().max() < 0.12


@pytest.mark.parametrize("wrong", [lambda x: x.transpose(1, 2), lambda x: x.flip(1), lambda x: x.roll(1, 1)])
def test_the_poisson_check_notices_a_wrong_geometry(pair, wrong):
    x, n = pair
    z, ok = z_score(wrong(x), n)
    assert z[ok].var() > 1.05


def test_simulated_noise_has_the_statistics_of_the_real_one(pair):
    x, n = pair
    z, ok = z_score(x, p.simulate(x))
    assert abs(z[ok].mean()) < 0.002 and abs(z[ok].var() - 1) < 0.01


def test_backprojection_is_the_adjoint_of_the_projection():
    x, y = torch.rand(3, p.N, p.N).cuda(), torch.rand(3, p.ANGLES, p.DETS).cuda()
    a, b = (p.project(x) * y).sum(), (x * p.backproject(y)).sum()
    assert abs(a / b - 1) < 1e-3


def test_gradient_of_the_projection():
    x = torch.rand(1, p.N, p.N).cuda().requires_grad_()
    y = torch.rand(1, p.ANGLES, p.DETS).cuda()
    ((p.project(x) - y) ** 2).sum().backward()
    d = torch.randn_like(x)
    f = lambda t: ((p.project(x.detach() + t * d).double() - y) ** 2).sum()
    assert abs((f(1.0) - f(-1.0)) / 2 / (x.grad * d).sum() - 1) < 0.05


def test_fbp_inverts_the_projection(pair):
    x, _ = pair
    err = (p.fbp(p.project(x)) - x).pow(2).mean().sqrt()
    assert err < 0.01


def test_noise_map_matches_the_real_noise(pair):
    x, n = pair
    noise = p.fbp(p.post_log(n)) - p.fbp(-torch.log(p.expected_counts(x) / p.PHOTONS) / p.MU_MAX)
    c = slice(60, 300)
    ratio = p.noise_std(n)[:, c, c].pow(2).mean((1, 2)).sqrt() / noise[:, c, c].pow(2).mean((1, 2)).sqrt()
    assert (ratio - 1).abs().max() < 0.1


@pytest.mark.parametrize("k", range(8))
def test_flips_and_rotations_are_exact_in_the_measurement(k):
    x = torch.rand(2, p.N, p.N).cuda()
    assert torch.equal(p.untransform(p.transform(x, k), k), x)
    y = p.project(x)
    assert (p.project(p.transform(x, k)) - p.transform_sino(y, k)).abs().max() < 1e-3 * y.max()


def test_zero_counts_get_the_published_floor():
    assert p.post_log(torch.zeros(1)).item() == pytest.approx(math.log(4096 / 0.1) / p.MU_MAX, rel=1e-5)
