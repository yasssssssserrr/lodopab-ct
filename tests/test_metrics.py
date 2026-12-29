import numpy as np
import torch
from skimage.metrics import structural_similarity

from metrics import metrics


def test_equal_to_dival():
    """dival.measure: PSNR and skimage SSIM, with the range of the ground truth and with 1."""
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[:362, :362] / 362
    gt = np.stack([0.4 * (np.hypot(xx - 0.5, yy - c) < 0.3) + 0.02 * rng.random((362, 362)) for c in (0.4, 0.6)]).astype("f4")
    x = np.clip(gt + rng.normal(0, 0.01, gt.shape), 0, 1).astype("f4")
    m = metrics(torch.from_numpy(x), torch.from_numpy(gt))
    for i in range(2):
        for suffix, r in (("", gt[i].max() - gt[i].min()), ("_1", 1.0)):
            psnr = 20 * np.log10(r) - 10 * np.log10(np.mean((x[i].astype("f8") - gt[i]) ** 2))
            ssim = structural_similarity(x[i].astype("f8"), gt[i].astype("f8"), data_range=float(r))
            assert abs(m["psnr" + suffix][i].item() - psnr) < 1e-3
            assert abs(m["ssim" + suffix][i].item() - ssim) < 1e-4
