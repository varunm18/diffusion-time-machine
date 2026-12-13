"""Unit tests for ``scripts/nsc/score_dense.py`` (dense NSC and our renders scored on the same held-out photos).

Covered:

* ``load``: RGB in [0, 1] at 512 x 512 (resized, grayscale converted), and the right half for ``region="right"``;
* ``summary``: the photo count, and the mean and standard error (ddof 1) of PSNR, SSIM and LPIPS, 0 for one photo;
* ``main`` on a hand-built evaluation folder: the scored targets of every set (unscored ones ignored), the
  ground truth taken from the first set that scores a photo, our renders averaged over seeds within a set and
  then over the sets that score the photo, the per-cell lists (cell = the set name's first part), NSC's
  ``t<j>.png`` in ``test_rows.json`` order (left out without ``--nsc``), ``--region right``, the JSON written and
  its default location.

The metric libraries are not needed: ``lpips`` and ``skimage.metrics`` are stubbed only while the script is
imported (when they are missing, as in ``.venv``), and every test replaces the three metrics by simple
stand-ins (PSNR from the mean squared error, SSIM = 1 - mean absolute error, LPIPS = mean absolute error), so
no LPIPS weights are downloaded. Runs in the project environment (``.venv``), on the CPU.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tests.helpers import load_script


def _load_with_metric_stubs() -> ModuleType:
    """Import the script with placeholder ``lpips`` / ``skimage.metrics`` modules if they are not installed."""
    stubs = {}
    if importlib.util.find_spec("lpips") is None:
        stubs["lpips"] = ModuleType("lpips")
    if importlib.util.find_spec("skimage") is None:
        stubs["skimage"], stubs["skimage.metrics"] = ModuleType("skimage"), ModuleType("skimage.metrics")
        stubs["skimage.metrics"].peak_signal_noise_ratio = stubs["skimage.metrics"].structural_similarity = None
    added = [name for name in stubs if name not in sys.modules]
    sys.modules.update({name: stubs[name] for name in added})
    try:
        return load_script("nsc/score_dense")
    finally:
        for name in added:
            sys.modules.pop(name, None)


score_dense = _load_with_metric_stubs()

# --------------------------------------------------------------------------------------------------------------
# load, summary
# --------------------------------------------------------------------------------------------------------------


def test_load_gives_a_512_square_rgb_image_in_the_unit_range(tmp_path):
    Image.new("L", (300, 200), 51).save(tmp_path / "a.png")
    image = score_dense.load(tmp_path / "a.png", "full")
    assert image.shape == (512, 512, 3) and image.dtype == np.float32
    np.testing.assert_allclose(image, 0.2, atol=1e-6)


def test_load_of_the_right_region_keeps_the_right_half_as_a_contiguous_array(tmp_path):
    pixels = np.zeros((512, 512, 3), dtype=np.uint8)
    pixels[:, 256:] = 255
    Image.fromarray(pixels).save(tmp_path / "a.png")
    right = score_dense.load(tmp_path / "a.png", "right")
    assert right.shape == (512, 256, 3) and right.flags.c_contiguous
    assert right.min() == 1.0


def test_summary_counts_photos_and_gives_mean_and_standard_error():
    values = [{"psnr": 20.0, "ssim": 0.5, "lpips": 0.1}, {"psnr": 24.0, "ssim": 0.7, "lpips": 0.3}]
    out = score_dense.summary(values)
    assert out["photos"] == 2
    assert out["psnr"] == (pytest.approx(22.0), pytest.approx(2.0))       # std (ddof 1) 2.83 / sqrt(2)
    assert out["ssim"][0] == pytest.approx(0.6) and out["lpips"][1] == pytest.approx(0.1)


def test_summary_of_one_photo_has_zero_standard_error():
    out = score_dense.summary([{"psnr": 20.0, "ssim": 0.5, "lpips": 0.1}])
    assert out == {"photos": 1, "psnr": (20.0, 0.0), "ssim": (0.5, 0.0), "lpips": (pytest.approx(0.1), 0.0)}


# --------------------------------------------------------------------------------------------------------------
# main, on a hand-built evaluation folder
# --------------------------------------------------------------------------------------------------------------


def _psnr(gt, pred, data_range):
    return float(10 * np.log10(data_range ** 2 / np.mean((gt - pred) ** 2)))


def _ssim(gt, pred, channel_axis, data_range):
    assert channel_axis == -1 and data_range == 1.0
    return float(1 - np.abs(gt - pred).mean())


class FakeLPIPS:
    """Mean absolute difference, in [0, 1] units, of two (1, 3, H, W) images given in [-1, 1]."""

    def __init__(self, net, verbose):
        assert net == "alex"

    def to(self, device):
        return self

    def __call__(self, a, b):
        assert a.shape[:2] == (1, 3) and a.min() >= -1 and a.max() <= 1
        return (a - b).abs().mean() / 2


def _save(path, value, left=None):
    """A 512 px uniform gray image (PNG bytes, whatever the extension), optionally another value on the left."""
    pixels = np.full((512, 512, 3), value, dtype=np.uint8)
    if left is not None:
        pixels[:, :256] = left
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path, format="PNG")


GT = 100
# photo 20: scored by set A (view 3) and set B (view 3); photo 22: by set B (view 4); photo 21 is never scored
SETS = [{"name": "old_to_modern/set_000", "n_ref": 3, "rows": [10, 11, 12, 20, 21], "scored": [True, False]},
        {"name": "modern_to_modern/set_001", "n_ref": 3, "rows": [13, 14, 15, 20, 22], "scored": [True, True]}]
A, B = "old_to_modern_set_000", "modern_to_modern_set_001"
RENDERS = {
    f"{A}/real_view3.jpg": GT, f"{A}/real_view4.jpg": 0,
    f"{A}/own_true_seed0_view3.jpg": GT + 10, f"{A}/own_true_seed1_view3.jpg": GT + 30,
    f"{A}/references_true_seed0_view3.jpg": GT + 50,
    f"{A}/own_true_seed0_view4.jpg": 0, f"{A}/references_true_seed0_view4.jpg": 0,      # photo 21: unscored
    f"{B}/real_view3.jpg": 250, f"{B}/real_view4.jpg": GT,       # photo 20's ground truth comes from set A
    f"{B}/own_true_seed0_view3.jpg": GT + 60, f"{B}/references_true_seed0_view3.jpg": GT + 70,
    f"{B}/own_true_seed0_view4.jpg": GT + 20, f"{B}/references_true_seed0_view4.jpg": GT + 40,
}
NSC = {"t0.png": GT + 5, "t1.png": GT + 15}                     # photo 20, photo 22


def _lpips(diff):
    return pytest.approx(diff / 255, abs=1e-6)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Write the evaluation folder and NSC renders; returns a runner of ``main`` giving the written JSON."""
    eval_dir, nsc = tmp_path / "eval", tmp_path / "nsc"
    for name, value in RENDERS.items():
        _save(eval_dir / "renders" / name, value)
    for name, value in NSC.items():
        _save(nsc / name, value)
    (eval_dir / "results.json").write_text(json.dumps({"sets": SETS}))
    rows = tmp_path / "test_rows.json"
    rows.write_text(json.dumps({"n_train": 983, "test_rows": [20, 22]}))
    monkeypatch.setattr(score_dense, "lpips", SimpleNamespace(LPIPS=FakeLPIPS))
    monkeypatch.setattr(score_dense, "peak_signal_noise_ratio", _psnr)
    monkeypatch.setattr(score_dense, "structural_similarity", _ssim)

    def _run(*extra: str, with_nsc=True, out=None):
        argv = ["score_dense.py", "--eval-dir", str(eval_dir), "--rows", str(rows), *extra]
        argv += ["--nsc", str(nsc)] if with_nsc else []
        argv += ["--out", str(out)] if out else []
        monkeypatch.setattr(sys, "argv", argv)
        score_dense.main()
        region = "full" if "full" in extra else "right"
        written = out or (nsc if with_nsc else eval_dir) / f"dense_scores_{region}.json"
        return json.loads(written.read_text())

    _run.eval_dir, _run.nsc, _run.tmp = eval_dir, nsc, tmp_path
    return _run


def test_main_averages_our_renders_over_seeds_then_over_the_sets_scoring_the_photo(run):
    result = run()
    # set A: seeds differ by 10 and 30 -> 20; set B: 60; photo 20 -> (20 + 60) / 2, not (10 + 30 + 60) / 3
    assert result["per_photo"]["ours_own_look"]["20"]["lpips"] == _lpips(40)


def test_main_scores_each_look_condition_from_its_own_renders(run):
    result = run()
    assert result["per_photo"]["ours_refs_look"]["20"]["lpips"] == _lpips((50 + 70) / 2)
    assert result["per_photo"]["ours_refs_look"]["22"]["lpips"] == _lpips(40)


def test_main_takes_a_photos_ground_truth_from_the_first_set_that_scores_it(run):
    result = run()
    assert result["per_photo"]["nsc_dense"]["20"]["lpips"] == _lpips(5)      # against set A's real_view3 (100)


def test_main_computes_psnr_and_ssim_against_the_same_ground_truth(run):
    metrics = run()["per_photo"]["nsc_dense"]["22"]
    assert metrics["psnr"] == pytest.approx(10 * np.log10(1 / (15 / 255) ** 2), abs=1e-3)
    assert metrics["ssim"] == pytest.approx(1 - 15 / 255, abs=1e-6)


def test_main_scores_nsc_renders_in_test_rows_order(run):
    result = run()
    assert result["per_photo"]["nsc_dense"]["22"]["lpips"] == _lpips(15)    # t1.png


def test_main_ignores_targets_the_evaluation_did_not_score(run):
    result = run()
    assert set(result["per_photo"]["ours_own_look"]) == {"20", "22"}
    assert result["cells"]["ours_own_look|old_to_modern"]["photos"] == 1


def test_main_lists_each_set_under_its_cell_with_that_sets_renders_only(run):
    cells = run()["cells"]
    assert cells["ours_own_look|old_to_modern"]["lpips"][0] == _lpips(20)
    assert cells["ours_own_look|modern_to_modern"]["photos"] == 2
    assert cells["ours_own_look|modern_to_modern"]["lpips"][0] == _lpips((60 + 20) / 2)


def test_main_counts_an_nsc_render_once_per_set_that_scores_its_photo(run):
    cells = run()["cells"]
    assert cells["nsc_dense|old_to_modern"]["photos"] == 1
    assert cells["nsc_dense|modern_to_modern"]["photos"] == 2


def test_main_summarizes_every_method_over_all_photos(run):
    result = run()
    assert set(result["all"]) == {"ours_own_look", "ours_refs_look", "nsc_dense"}
    assert result["all"]["nsc_dense"]["photos"] == 2
    assert result["all"]["nsc_dense"]["lpips"][0] == _lpips(10)


def test_main_writes_the_json_next_to_the_nsc_renders_by_default(run):
    result = run()
    assert result["region"] == "right"
    assert (run.nsc / "dense_scores_right.json").is_file()


def test_main_scores_only_our_renders_without_nsc_and_writes_into_the_eval_folder(run):
    result = run(with_nsc=False)
    assert "nsc_dense" not in result["all"] and not any(k.startswith("nsc_dense") for k in result["cells"])
    assert (run.eval_dir / "dense_scores_right.json").is_file()


def test_main_writes_to_the_given_output_file(run):
    out = run.tmp / "scores.json"
    assert run(out=out)["region"] == "right"


def test_main_with_the_right_region_ignores_differences_in_the_left_half(run):
    _save(run.nsc / "t0.png", GT + 2, left=0)                         # off by 100 on the left, by 2 on the right
    assert run()["per_photo"]["nsc_dense"]["20"]["lpips"] == _lpips(2)
    assert run("--region", "full")["per_photo"]["nsc_dense"]["20"]["lpips"] == _lpips((GT + 2) / 2)


def test_main_rejects_an_unknown_region(run):
    with pytest.raises(SystemExit):
        run("--region", "left")


def test_main_scores_on_the_cpu_when_no_gpu_is_present(run, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert run()["all"]["ours_own_look"]["photos"] == 2
