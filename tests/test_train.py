"""Smoke tests on a few validation images. The weights are thrown away."""
import os

import pytest
import torch

import train
from data import DRUNET, Images

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not os.path.exists(DRUNET) or len(Images("gt_validation")) < 16,
                                reason="needs a GPU, drunet_gray.pth and the validation sample")


@pytest.fixture
def small(monkeypatch, tmp_path):
    """Trains on 16 validation images and writes to a temporary folder."""

    class Few(train.Batches):
        def __init__(self, splits, batch, seed):
            super().__init__(["validation"], batch, seed)
            self.items = self.items[:16]

    monkeypatch.setattr(train, "Batches", Few)
    monkeypatch.setattr(train, "RESULTS", str(tmp_path))
    return tmp_path


def state(folder, name):
    return torch.load(folder / f"{name}_state.pt", map_location="cpu", weights_only=True)


def test_an_interrupted_run_continues_exactly(small, monkeypatch):
    common = ["--passes", "2", "--batch", "1", "--steps", "6", "--warmup", "2", "--eval-every", "6", "--save-every", "3", "--val-images", "2"]
    train.main(["whole", *common])

    save = train.atomic_save

    def crash_after_step_3(obj, path):
        save(obj, path)
        if "step" in obj and obj["step"] == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(train, "atomic_save", crash_after_step_3)
    with pytest.raises(KeyboardInterrupt):
        train.main(["cut", *common])
    monkeypatch.setattr(train, "atomic_save", save)
    assert state(small, "cut")["step"] == 3
    train.main(["cut", *common, "--resume"])

    a, b = state(small, "whole"), state(small, "cut")
    assert a["step"] == b["step"] == 6
    start = train.Unrolled(2)
    start.load_denoiser(torch.load(DRUNET, map_location="cpu", weights_only=True))
    start = start.state_dict()
    # GPU sums are not bit-exact. Measured, relative to the training so far: the same run twice 0.033, an interrupted
    # one 0.031, one that resumes with other batches 0.080, one that forgets the optimizer 0.310.
    for part in ("net", "ema"):
        off = sum((a[part][k] - b[part][k]).pow(2).sum() for k in start)
        way = sum((a[part][k] - start[k]).pow(2).sum() for k in start)
        assert 0 < way and (off / way).sqrt() < 0.055, part


def test_resume_refuses_other_settings_and_a_new_run_refuses_an_old_name(small):
    common = ["--batch", "1", "--steps", "1", "--warmup", "1", "--val-images", "1"]
    train.main(["run", *common])
    with pytest.raises(SystemExit, match="settings changed"):
        train.main(["run", *common, "--lr", "1e-5", "--resume"])
    with pytest.raises(SystemExit, match="exists"):
        train.main(["run", *common])


def test_every_epoch_visits_each_image_once(small):
    b = train.Batches(["train"], 4, 0)
    b.items = [(0, i) for i in range(16)]
    b.sets = [{i: torch.full((1,), i).numpy() for i in range(16)}]
    epochs = [[int(v) for s in range(1 + 4 * e, 5 + 4 * e) for v in b(s)[0][:, 0]] for e in range(2)]
    assert all(sorted(e) == list(range(16)) for e in epochs) and epochs[0] != epochs[1]


def test_a_few_steps_improve_the_images_they_see(small):
    train.main(["fit", "--batch", "4", "--steps", "12", "--warmup", "2", "--ema", "0.5", "--eval-every", "12", "--val-images", "4"])
    rows = (small / "fit.csv").read_text().splitlines()
    psnr = [float(r.split(",")[2]) for r in rows[1:]]
    assert psnr[-1] > psnr[0] + 0.2, psnr
