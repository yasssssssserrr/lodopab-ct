import os

import numpy as np
import pytest
import torch

from data import DRUNET, Images
from metrics import metrics
from model import Unrolled
import physics as p

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not os.path.exists(DRUNET), reason="needs a GPU and drunet_gray.pth")


@pytest.fixture(scope="module")
def start():
    return torch.load(DRUNET, map_location="cpu", weights_only=True)


@pytest.fixture(scope="module")
def pair():
    gt = Images("gt_validation")
    if len(gt) < 4:
        pytest.skip("validation sample not downloaded")
    x = torch.from_numpy(np.stack([gt[i] for i in range(4)]) / 65535.0).float().cuda()
    torch.manual_seed(0)
    return x, p.simulate(x)


def test_published_weights_load_and_denoise_ct(start, pair):
    x, n = pair
    net = Unrolled(1)
    net.load_denoiser(start)
    with torch.no_grad():
        out = net.cuda()(n)
    assert metrics(out, x)["psnr"].mean() > metrics(p.fbp(p.post_log(n)), x)["psnr"].mean() + 5


def test_added_passes_start_from_the_smaller_model(start, pair):
    one = Unrolled(1)
    one.load_denoiser(start)
    three = Unrolled(3)
    three.grow_from(one.state_dict())
    five = Unrolled(5)
    five.grow_from(three.state_dict())
    for net in (*(q.net for q in three.later), *(q.net for q in five.later)):
        assert torch.equal(net.m_tail.weight, one.first.m_tail.weight)
    x, n = pair
    with torch.no_grad():
        a, b = (metrics(net.cuda()(n), x)["psnr"].mean() for net in (one, three))
    assert b > a - 1.0


def test_gradients_reach_every_parameter_and_memory_saving_changes_nothing(start, pair):
    x, n = pair
    grads = []
    for save in (False, True):
        net = Unrolled(2, save_memory=save)
        net.load_denoiser(start)
        net.cuda()
        ((net(n[:1]) - x[:1]) ** 2).mean().backward()
        assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters())
        assert net.first.m_head.weight.grad.abs().max() > 0
        assert net.later[0].physics_in.weight.grad.abs().max() > 0 and net.later[0].carry.weight.grad.abs().max() > 0
        grads.append(net.first.m_head.weight.grad)
    assert torch.allclose(grads[0], grads[1], rtol=1e-2, atol=1e-7)


def test_images_are_not_rounded_to_16_bits(start, pair):
    """bfloat16 in the last layer puts every value on steps of 4 to 8 HU."""
    net = Unrolled(1)
    net.load_denoiser(start)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net.cuda()(pair[1])
    v = out[(out > 0.125) & (out < 0.25)]
    assert out.dtype == torch.float32 and ((v * 1024) % 1 == 0).float().mean() < 0.01
