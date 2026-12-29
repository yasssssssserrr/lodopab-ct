"""Unrolled reconstruction: a pretrained denoiser, repeated, with the measurement compared after every pass.

Pass 1 cleans up the filtered backprojection. Each further pass projects the current image, compares it with the
measured photon counts and gives the network what is still unexplained. A new network starts as the plain denoiser in
every pass: all parts that the denoiser does not have start at zero.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import physics

NC = (64, 128, 256, 512)
NB = 4
# DRUNet learned white noise. Noise after filtered backprojection is correlated and needs a higher level: best of
# 1, 1.25, 1.5, 1.75, 2 for the published weights on 16 validation images (31.4, 33.3, 34.1, 33.9, 33.5 dB).
NOISE_LEVEL = 1.5


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.res = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.ReLU(True), nn.Conv2d(c, c, 3, 1, 1, bias=False))

    def forward(self, x):
        return x + self.res(x)


class DRUNet(nn.Module):
    """The network of Zhang et al., "Plug-and-Play Image Restoration with Deep Denoiser Prior"; same parameter names
    as KAIR's UNetRes, so its weights load. Returns the image and the features before the last layer."""

    def __init__(self):
        super().__init__()
        blocks = lambda c: [ResBlock(c) for _ in range(NB)]
        down = lambda a, b: nn.Sequential(*blocks(a), nn.Conv2d(a, b, 2, 2, bias=False))
        up = lambda a, b: nn.Sequential(nn.ConvTranspose2d(a, b, 2, 2, bias=False), *blocks(b))
        self.m_head = nn.Conv2d(2, NC[0], 3, 1, 1, bias=False)
        self.m_down1, self.m_down2, self.m_down3 = down(NC[0], NC[1]), down(NC[1], NC[2]), down(NC[2], NC[3])
        self.m_body = nn.Sequential(*blocks(NC[3]))
        self.m_up3, self.m_up2, self.m_up1 = up(NC[3], NC[2]), up(NC[2], NC[1]), up(NC[1], NC[0])
        self.m_tail = nn.Conv2d(NC[0], 1, 3, 1, 1, bias=False)

    def forward(self, x, extra=None):
        # bfloat16 has 8 significant bits, steps of 4 to 8 HU: too coarse for the image itself, going in or out
        with torch.autocast(x.device.type, enabled=False):
            x1 = self.m_head(x.float())
        if extra is not None:
            x1 = x1 + extra
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        x = self.m_up3(self.m_body(x4) + x4)
        x = self.m_up2(x + x3)
        feat = self.m_up1(x + x2) + x1
        with torch.autocast(x.device.type, enabled=False):
            return self.m_tail(feat.float()), feat


class Pass(nn.Module):
    """One later pass: the denoiser plus zero-initialized entrances for the physics and the previous features."""

    def __init__(self):
        super().__init__()
        self.net = DRUNet()
        self.step = nn.Parameter(torch.ones(()))
        self.physics_in = nn.Conv2d(2, NC[0], 3, 1, 1)
        self.carry = nn.Conv2d(NC[0], NC[0], 1)
        for m in (self.physics_in, self.carry):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, std, back, grad, feat):
        extra = self.physics_in(torch.cat([x, grad], 1)) + self.carry(feat)
        return self.net(torch.cat([x + self.step * back, std], 1), extra)


def pad(x):
    return F.pad(x[:, None], (3, 3, 3, 3), mode="reflect")  # 362 -> 368, a multiple of 8


def crop(x):
    return x[:, 0, 3:-3, 3:-3]


class Unrolled(nn.Module):
    def __init__(self, passes=1, save_memory=False):
        super().__init__()
        self.first = DRUNet()
        self.later = nn.ModuleList(Pass() for _ in range(passes - 1))
        self.save_memory = save_memory
        self.to(memory_format=torch.channels_last)  # twice as fast in training on an RTX 5060 Ti

    def load_denoiser(self, state):
        """KAIR's DRUNet weights into every pass."""
        for net in (self.first, *(p.net for p in self.later)):
            net.load_state_dict(state)

    def grow_from(self, state):
        """Weights of a model with fewer passes; the added passes start from its last denoiser."""
        have = 1 + len({k.split(".")[1] for k in state if k.startswith("later.")})
        if have > 1 + len(self.later):
            raise ValueError(f"the weights have {have} passes, the model only {1 + len(self.later)}")
        last = "first." if have == 1 else f"later.{have - 2}.net."
        full = self.state_dict()
        for i in range(have - 1, len(self.later)):
            full.update({f"later.{i}.net.{k[len(last):]}": v for k, v in state.items() if k.startswith(last)})
        full.update(state)
        self.load_state_dict(full)

    def _call(self, net, *args):
        if self.save_memory and torch.is_grad_enabled():
            return checkpoint(net, *args, use_reentrant=False)
        return net(*args)

    def forward(self, counts):
        """Photon counts (B, 1000, 513) -> images (B, 362, 362)."""
        # the physics stays in float32; only the networks run under autocast
        with torch.autocast(counts.device.type, enabled=False), torch.no_grad():
            y = physics.post_log(counts)
            std = pad(NOISE_LEVEL * physics.noise_std(counts))
            x0 = pad(physics.fbp(y))
            if self.later:  # curvature of the photon-weighted data term, for its gradient step
                paths = physics.project(torch.ones(1, physics.N, physics.N, device=counts.device))
                curvature = physics.backproject(counts * paths).clamp(min=1e-6)
        x, feat = self._call(self.first, torch.cat([x0, std], 1))
        for p in self.later:
            with torch.autocast(counts.device.type, enabled=False):
                rest = y - physics.project(crop(x).float())
                back = pad(physics.fbp(rest))
                grad = pad(physics.backproject(counts * rest) / curvature)
            x, feat = self._call(p, x, std, back, grad, feat)
        return crop(x).float()


def passes_of(state):
    return 1 + len({k.split(".")[1] for k in state if k.startswith("later.")})


def load(path, device="cuda"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    net = Unrolled(passes_of(state))
    net.load_state_dict(state)
    return net.to(device).eval()
