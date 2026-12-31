import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

import physics
from data import ROOT, Images

sys.path.insert(0, f"{ROOT}/viewer")
import build_assets  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def test_the_page_draws_rays_where_the_scanner_measures_them():
    """math.js against physics.py, on upright images as the page shows them."""
    points = [(60, 200), (300, 90), (181, 181)]
    for col, row in points:
        x = torch.zeros(1, 362, 362).cuda()
        x[0, col, row] = 1  # the dataset is transposed: its first index is the upright column
        y = physics.project(x)[0]
        ks = [0, 170, 500, 830, 999]
        weights = torch.arange(513.0).cuda()
        real = [((y[k] * weights).sum() / y[k].sum()).item() for k in ks]
        code = f"import('./viewer/dist/math.js').then(m => console.log(JSON.stringify({ks}.map(k => m.detectorOf({col}, {row}, k)))))"
        page = json.loads(subprocess.run(["node", "-e", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
        assert np.allclose(real, page, atol=0.51)


def test_new_viewer_files_replace_the_old_ones_or_leave_them_whole(tmp_path):
    folder, new = tmp_path / "assets", tmp_path / "assets.tmp"

    def make(path, text):
        path.mkdir()
        for name in "ab":
            (path / name).write_text(text)

    make(folder, "old")
    make(new, "new")
    if os.name == "nt":
        with open(folder / "a"), pytest.raises(OSError):
            build_assets.swap(str(new), str(folder))
        assert [p.read_text() for p in folder.iterdir()] == ["old", "old"]
    build_assets.swap(str(new), str(folder))
    assert [p.read_text() for p in folder.iterdir()] == ["new", "new"]
    assert [p.name for p in tmp_path.iterdir()] == ["assets"]


def test_build_writes_every_file_the_page_reads(tmp_path):
    if len(Images("obs_validation")) < 4 or not len(Images("obs_challenge")):
        pytest.skip("sample not downloaded")
    out = tmp_path / "assets"
    build_assets.main(["--validation", "2", "--challenge", "1", "--score-images", "3"], str(out))
    m = json.loads((out / "manifest.json").read_text())
    assert [c["split"] for c in m["cases"]] == ["validation", "validation", "challenge"]
    for c in m["cases"]:
        sizes = {p.name: p.stat().st_size for p in (out / c["id"]).iterdir()}
        assert sizes["counts.bin"] == 1000 * 513 * 2
        for key in m["methods"]:
            assert sizes[key["id"] + ".bin"] == 362 * 362 * 2 and sizes[key["id"] + "_z.bin"] == 1000 * 513
        assert ("truth.bin" in sizes) == ("psnr" in c["methods"]["fbp"]) == (c["split"] == "validation")
    first = m["cases"][0]
    truth = np.fromfile(out / first["id"] / "truth.bin", "<u2").reshape(362, 362)
    assert np.array_equal(truth, Images("gt_validation")[first["image"]].T)
