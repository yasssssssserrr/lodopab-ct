import numpy as np
import pytest
import torch

import evaluate

TRUTH = np.random.default_rng(0).integers(10000, 50000, (4, 362, 362)).astype(np.uint16)


class FakeImages:
    index, complete = [0, 1, 2, 3], True

    def __init__(self, split):
        self.split = split

    def __getitem__(self, i):
        return TRUTH[i] if self.split.startswith("gt") else np.full((2, 2), i, np.uint16)


class FakePredictor:
    """The truth of the measured image plus the error that the name of the weights gives."""

    def __init__(self, weights, tta):
        self.error = float(weights[0])

    def __call__(self, counts):
        truth = TRUTH[counts[:, 0, 0].long().cpu().numpy()] / 65535.0
        return torch.from_numpy(truth + self.error).float().cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_half_the_error_is_6_dB_better_and_no_file_is_overwritten(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evaluate, "Images", FakeImages)
    monkeypatch.setattr(evaluate, "Predictor", FakePredictor)
    worse, better = str(tmp_path / "worse.csv"), str(tmp_path / "better.csv")
    with pytest.raises(FileNotFoundError):
        evaluate.main([worse, "--weights", "0.02", "--against", better])
    assert not (tmp_path / "worse.csv").exists()  # a wrong name stops before the scoring
    evaluate.main([worse, "--weights", "0.02", "--batch", "3"])
    evaluate.main([better, "--weights", "0.01", "--batch", "3", "--against", worse])
    assert "difference +6.02" in capsys.readouterr().out
    rows = evaluate.read(better)
    assert list(rows) == [0, 1, 2, 3] and all(abs(r["psnr_1"] - 40) < 0.01 for r in rows.values())
    with pytest.raises(SystemExit, match="exists"):
        evaluate.main([worse, "--weights", "0.01"])
    assert abs(evaluate.read(worse)[0]["psnr_1"] - 33.98) < 0.01
