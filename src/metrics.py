"""The four leaderboard metrics, per image and differentiable. Equal to the organizers' (dival, skimage defaults)."""
import torch
import torch.nn.functional as F

NAMES = ("psnr", "ssim", "psnr_1", "ssim_1")  # _1: data_range 1 instead of max - min of the ground truth
WIN = 7


def _ssim(x, y, data_range):
    """skimage.metrics.structural_similarity: 7 x 7 mean filter, sample covariance, border left out."""
    x, y = x[:, None], y[:, None]
    mean = lambda a: F.avg_pool2d(a, WIN, 1)
    # the variances are tiny differences of large squares; removing a common offset first keeps float32 exact enough
    off = y.mean((2, 3), keepdim=True)
    a, b = x - off, y - off
    ma, mb = mean(a), mean(b)
    n = WIN * WIN / (WIN * WIN - 1)
    va, vb, cov = n * (mean(a * a) - ma * ma), n * (mean(b * b) - mb * mb), n * (mean(a * b) - ma * mb)
    mx, my = ma + off, mb + off
    r = data_range.view(-1, 1, 1, 1)
    c1, c2 = (0.01 * r) ** 2, (0.03 * r) ** 2
    s = (2 * mx * my + c1) * (2 * cov + c2) / ((mx * mx + my * my + c1) * (va + vb + c2))
    return s.mean((1, 2, 3))


def metrics(x, gt):
    """Reconstructions and ground truth (B, H, W) -> dict of (B,) tensors."""
    x, gt = x.float(), gt.float()
    full = gt.amax((1, 2)) - gt.amin((1, 2))
    one = torch.ones_like(full)
    mse = ((x - gt) ** 2).mean((1, 2)).clamp(min=1e-10)
    psnr = lambda r: 20 * torch.log10(r) - 10 * torch.log10(mse)
    return {"psnr": psnr(full), "ssim": _ssim(x, gt, full), "psnr_1": psnr(one), "ssim_1": _ssim(x, gt, one)}


def score(m, ssim_w):
    """One number to maximize, in dB: PSNR as the leaderboard averages it, plus ssim_w dB per 1.0 of mean SSIM."""
    return m["psnr"] + ssim_w * 0.5 * (m["ssim"] + m["ssim_1"])
