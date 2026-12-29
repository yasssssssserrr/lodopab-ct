import json
import zipfile

import numpy as np
import pytest
import torch

import data
import physics
import predict
import submit


class FakeObs:
    complete = True

    def __getitem__(self, i):
        return np.full(data.SINO_SHAPE, i + 1, np.uint16)


class FakePredictor:
    """Every image encodes the index of its measurement."""

    made = 0

    def __init__(self, weights, tta=True):
        FakePredictor.made += 1

    def __call__(self, counts):
        x = (counts[:, 0, 0] / 1000).view(-1, 1, 1).expand(-1, *data.IMAGE_SHAPE).clone()
        x[:, 0, 0] = 0
        return x


@pytest.fixture
def few(monkeypatch, tmp_path):
    monkeypatch.setattr(submit, "COUNT", 130)
    monkeypatch.setattr(submit, "ROOT", str(tmp_path))
    monkeypatch.setattr(submit, "Images", lambda split: FakeObs())
    monkeypatch.setattr(submit, "Predictor", FakePredictor)
    return tmp_path / "results" / "submissions"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_order_shapes_and_continuing(few):
    submit.main(["s", "--weights", "fbp", "--batch", "3"])
    with zipfile.ZipFile(few / "s.zip") as z:
        assert z.namelist() == ["reco_000.hdf5", "reco_001.hdf5"]
        import h5py
        import io
        values = np.concatenate([h5py.File(io.BytesIO(z.read(n)), "r")["data"][:, 5, 5] for n in z.namelist()])
    assert np.allclose(values, (np.arange(130) + 1) / 1000, atol=1e-5)
    (few / "s" / "reco_001.hdf5").unlink()
    before = (few / "s" / "reco_000.hdf5").stat().st_mtime_ns
    submit.main(["s", "--weights", "fbp", "--batch", "3"])
    assert (few / "s" / "reco_000.hdf5").stat().st_mtime_ns == before and (few / "s" / "reco_001.hdf5").exists()
    with pytest.raises(SystemExit, match="other weights or settings"):
        submit.main(["s", "--weights", "fbp", "--no-tta"])
    assert json.loads((few / "s" / "made_by.json").read_text())["tta"]


def test_the_check_rejects_bad_files(few):
    folder = few / "bad"
    folder.mkdir(parents=True)
    good = np.tile(np.linspace(0.1, 0.9, 362, dtype=np.float32), (128, 362, 1))
    submit.write_file(str(folder / "reco_001.hdf5"), good[:2])
    for a in (np.where(np.arange(362) == 3, np.nan, good), good[:127], good * 1.5, good * (np.arange(128) != 9)[:, None, None]):
        submit.write_file(str(folder / "reco_000.hdf5"), a)
        with pytest.raises(ValueError):
            submit.pack(str(folder), str(few / "bad.zip"))
        assert not (few / "bad.zip").exists()


def test_the_real_challenge_set_has_29_files_and_94_images_in_the_last():
    shapes = list(submit.file_shapes().values())
    assert len(shapes) == 29 and shapes[-1] == (94, 362, 362) and sum(s[0] for s in shapes) == 3678


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_averaging_undoes_every_turn(monkeypatch):
    """With a predictor that is itself symmetric, averaging the 8 turns must change nothing."""
    p = predict.Predictor(["fbp"])
    x = torch.rand(1, 362, 362).cuda() * 0.3
    counts = physics.expected_counts(x)
    once = p(counts)
    p.turns = range(8)
    assert (p(counts) - once).abs().max() < 2e-3
