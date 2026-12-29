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
        def __init__(self, splits, batch, seed, partial):
            super().__init__(["validation"], batch, seed, partial)
            self.items = self.items[:16]

    monkeypatch.setattr(train, "Batches", Few)
    monkeypatch.setattr(train, "RESULTS", str(tmp_path))
    return tmp_path


def state(folder, name):
    return torch.load(folder / f"{name}_state.pt", map_location="cpu", weights_only=True)


class Tiny(torch.nn.Module):
    """Small enough that the GPU repeats every sum exactly, which the real network does not."""

    def __init__(self, passes, save_memory=False):
        super().__init__()
        self.conv = torch.nn.Conv2d(1, 1, 3, padding=1)

    def load_denoiser(self, state):
        torch.nn.init.dirac_(self.conv.weight)

    def forward(self, counts):
        return self.conv(train.physics.fbp(train.physics.post_log(counts))[:, None])[:, 0].float()


def test_an_interrupted_run_continues_exactly(small, monkeypatch):
    monkeypatch.setattr(train, "Unrolled", Tiny)
    monkeypatch.setattr(torch.backends.cudnn, "deterministic", True)
    common = ["--batch", "2", "--steps", "20", "--warmup", "4", "--lr", "1e-2", "--eval-every", "20", "--save-every", "7", "--val-images", "2", "--partial"]
    train.main(["whole", *common])

    save = train.atomic_save

    def crash_after_step_7(obj, path):
        save(obj, path)
        if obj.get("step") == 7:
            raise KeyboardInterrupt

    monkeypatch.setattr(train, "atomic_save", crash_after_step_7)
    with pytest.raises(KeyboardInterrupt):
        train.main(["cut", *common])
    monkeypatch.setattr(train, "atomic_save", save)
    assert state(small, "cut")["step"] == 7
    middle = state(small, "cut")["net"]
    train.main(["cut", *common, "--resume"])

    a, b = state(small, "whole"), state(small, "cut")
    assert a["step"] == b["step"] == 20 and not torch.equal(middle["conv.weight"], b["net"]["conv.weight"])
    for part in ("net", "ema"):
        assert all(torch.equal(a[part][k], b[part][k]) for k in a[part]), part
    assert a["best"] == b["best"]


def test_resume_refuses_other_settings_and_a_new_run_refuses_an_old_name(small):
    common = ["--batch", "1", "--steps", "1", "--warmup", "1", "--val-images", "1", "--partial"]
    train.main(["run", *common])
    with pytest.raises(SystemExit, match="settings changed"):
        train.main(["run", *common, "--lr", "1e-5", "--resume"])
    with pytest.raises(SystemExit, match="exists"):
        train.main(["run", *common])


def test_every_epoch_visits_each_image_once(small):
    b = train.Batches(["train"], 4, 0, True)
    b.items = [(0, i) for i in range(16)]
    b.sets = [{i: torch.full((1,), i).numpy() for i in range(16)}]
    epochs = [[int(v) for s in range(1 + 4 * e, 5 + 4 * e) for v in b(s)[0][:, 0]] for e in range(2)]
    assert all(sorted(e) == list(range(16)) for e in epochs) and epochs[0] != epochs[1]


def test_a_few_steps_improve_the_images_they_see(small):
    train.main(["fit", "--batch", "4", "--steps", "12", "--warmup", "2", "--ema", "0.5", "--eval-every", "12", "--val-images", "4", "--partial"])
    rows = (small / "fit.csv").read_text().splitlines()
    psnr = [float(r.split(",")[2]) for r in rows[1:]]
    assert psnr[-1] > psnr[0] + 0.2, psnr


def test_a_crash_during_the_last_evaluation_does_not_lose_it(small, monkeypatch):
    common = ["last", "--batch", "1", "--steps", "2", "--warmup", "1", "--eval-every", "10", "--val-images", "1", "--partial"]
    check = train.Validation.__call__
    calls = []

    def crash(self, *args):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return check(self, *args)

    monkeypatch.setattr(train.Validation, "__call__", crash)
    with pytest.raises(KeyboardInterrupt):
        train.main(common)
    assert (state(small, "last")["step"], state(small, "last")["evaluated"]) == (2, 0)
    train.main([*common, "--resume"])
    assert state(small, "last")["evaluated"] == 2 and len(calls) == 3
    assert [r.split(",")[0] for r in (small / "last.csv").read_text().splitlines()] == ["step", "0", "2"]
    train.main([*common, "--resume"])
    assert len(calls) == 3


def test_a_run_refuses_incomplete_data_and_data_that_changed(small, monkeypatch):
    common = ["data", "--batch", "1", "--steps", "1", "--warmup", "1", "--val-images", "1"]
    if not Images("gt_validation").complete:
        with pytest.raises(SystemExit, match="not complete"):
            train.main(common)
    train.main([*common, "--partial"])
    few = train.Batches

    class Fewer(few):
        def __init__(self, *args):
            super().__init__(*args)
            self.items = self.items[:15]

    monkeypatch.setattr(train, "Batches", Fewer)
    with pytest.raises(SystemExit, match="train_images"):
        train.main([*common, "--partial", "--resume"])
