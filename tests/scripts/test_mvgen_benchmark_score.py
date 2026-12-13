"""Unit tests for ``scripts/mvgen/benchmark_score.py``: PSNR, SSIM and LPIPS of the benchmark's renders.

Covered: ``load`` (any image as float32 RGB in [0, 1] at 512 x 512) and ``crop`` (the whole frame, its right or its
left half); and ``main`` on a hand-made benchmark root: the metrics of a target against its real photo (PSNR to the
known value, SSIM, LPIPS on images scaled to [-1, 1]); every seed of a target scored and averaged, ``t<j>.png`` for a
deterministic method; unscored targets skipped; a missing render refused; the mean and standard error over targets
(0 for a single target) overall, per direction (only the directions present) and per set; the ``per_target`` record;
``--region``; ``--sets``; ``--out-dir`` (default: the root); and the printed tables.

LPIPS is a stand-in (the mean absolute difference of its inputs) that records how it is built and called: AlexNet's
weights are never loaded. Images are small solid colours, so PSNR has a closed form. Runs in MVGenMaster's
environment (from its checkout), which has lpips and scikit-image.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("lpips", reason="runs in MVGenMaster's environment (lpips, scikit-image)")
pytest.importorskip("skimage", reason="runs in MVGenMaster's environment (lpips, scikit-image)")

from tests.helpers import load_script  # noqa: E402

script = load_script("mvgen/benchmark_score")
GT = 128                    # grey level of every real target


class FakeLPIPS:
    """lpips.LPIPS's interface: built with ``net=``, moved with ``.to``, called on two [1, 3, H, W] images in
    [-1, 1]; returns their mean absolute difference. Records its settings and inputs."""

    built: list = []

    def __init__(self, net, verbose=True):
        self.net, self.verbose, self.device, self.calls = net, verbose, None, []
        FakeLPIPS.built.append(self)

    def to(self, device):
        self.device = device
        return self

    def __call__(self, a, b):
        self.calls.append((a.shape, float(a.min()), float(a.max())))
        return (a - b).abs().mean()


@pytest.fixture(autouse=True)
def lpips_stand_in(monkeypatch):
    FakeLPIPS.built = []
    monkeypatch.setattr(script.lpips, "LPIPS", FakeLPIPS)


def solid(path: Path, value) -> None:
    """A small square image of one grey level, or a 512 x 512 one (not resized when loaded) of one grey level on the
    left half and another on the right."""
    path.parent.mkdir(parents=True, exist_ok=True)
    size = 512 if isinstance(value, tuple) else 16
    left, right = value if isinstance(value, tuple) else (value, value)
    pixels = np.empty((size, size, 3), dtype=np.uint8)
    pixels[:, : size // 2], pixels[:, size // 2:] = left, right
    Image.fromarray(pixels).save(path)


SETS = [{"name": "131955_model0/p0", "scored": [True, False, True], "direction": "inputs_after"},
        {"name": "25512_model0_v2/modern_after_1", "scored": [True], "direction": "inputs_before"}]


def write_root(root: Path, sets=SETS, renders=None) -> Path:
    """A benchmark root with sets.json and real targets; ``renders``: {(method, set name, file): grey level}."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "sets.json").write_text(json.dumps(sets))
    for s in sets:
        for j in range(len(s["scored"])):
            solid(root / "gt" / s["name"].replace("/", "__") / f"t{j}.png", GT)
    for (method, name, file), value in (renders or {}).items():
        solid(root / method / name.replace("/", "__") / file, value)
    return root


def psnr_of(difference: float) -> float:
    """PSNR of two images that differ by ``difference`` grey levels everywhere."""
    return 20 * np.log10(255 / difference)


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_score.py", *map(str, argv)])
    script.main()


def scores(root: Path, region: str = "full") -> dict:
    return json.loads((root / f"scores_{region}.json").read_text())


def all_renders(method: str, value, seeded: bool = True) -> dict:
    """Renders of every scored target of SETS at one grey level."""
    out = {}
    for s in SETS:
        for j, scored in enumerate(s["scored"]):
            if scored:
                out[(method, s["name"], f"s0_t{j}.png" if seeded else f"t{j}.png")] = value
    return out


# ----------------------------------------------------------------------------- load, crop
def test_load_gives_float_rgb_in_the_unit_range_at_512(tmp_path):
    Image.fromarray(np.full((20, 30), 51, dtype=np.uint8), mode="L").save(tmp_path / "grey.png")
    image = script.load(tmp_path / "grey.png")
    assert image.shape == (512, 512, 3) and image.dtype == np.float32
    np.testing.assert_allclose(image, 0.2, atol=1e-6)


def test_load_drops_an_alpha_channel(tmp_path):
    Image.new("RGBA", (8, 8), (255, 0, 0, 10)).save(tmp_path / "rgba.png")
    image = script.load(tmp_path / "rgba.png")
    assert image.shape == (512, 512, 3) and image[0, 0].tolist() == [1.0, 0.0, 0.0]


def test_crop_full_is_the_whole_frame():
    image = np.random.default_rng(0).random((4, 6, 3)).astype(np.float32)
    assert script.crop(image, "full") is image


def test_crop_right_and_left_are_the_two_halves_in_contiguous_memory():
    image = np.arange(4 * 6 * 3, dtype=np.float32).reshape(4, 6, 3)
    right, left = script.crop(image, "right"), script.crop(image, "left")
    np.testing.assert_array_equal(right, image[:, 3:])
    np.testing.assert_array_equal(left, image[:, :3])
    assert right.flags["C_CONTIGUOUS"] and left.flags["C_CONTIGUOUS"]


# ----------------------------------------------------------------------------- main: metrics per target
def test_a_target_is_scored_against_its_real_photo(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench", renders=all_renders("ours", GT + 10))
    run(monkeypatch, "--root", root, "--methods", "ours")
    target = scores(root)["ours"]["per_target"]["131955_model0/p0|0"]
    assert target["psnr"] == pytest.approx(psnr_of(10), rel=1e-6)
    a, b, c1 = GT / 255, (GT + 10) / 255, 0.01 ** 2
    assert target["ssim"] == pytest.approx((2 * a * b + c1) / (a * a + b * b + c1), rel=1e-5)  # constant: luminance only
    assert target["lpips"] == pytest.approx(2 * 10 / 255, rel=1e-5)     # mean |a - b| in [-1, 1]


def test_lpips_is_alexnet_and_gets_whole_frames_in_minus_one_to_one(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench", renders=all_renders("ours", 255))
    run(monkeypatch, "--root", root, "--methods", "ours")
    (net,) = FakeLPIPS.built
    assert (net.net, net.verbose, net.device) == ("alex", False, "cuda" if torch.cuda.is_available() else "cpu")
    assert net.calls == [((1, 3, 512, 512), 1.0, 1.0)] * 3                 # the renders: white everywhere


def test_every_seed_of_a_target_is_scored_and_averaged(tmp_path, monkeypatch):
    renders = all_renders("ours", GT + 10)
    renders[("ours", SETS[1]["name"], "s1_t0.png")] = GT + 20
    root = write_root(tmp_path / "bench", renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours")
    target = scores(root)["ours"]["per_target"]["25512_model0_v2/modern_after_1|0"]
    assert target["psnr"] == pytest.approx((psnr_of(10) + psnr_of(20)) / 2, rel=1e-6)
    assert target["lpips"] == pytest.approx(2 * 15 / 255, rel=1e-5)


def test_a_deterministic_method_is_read_from_renders_without_a_seed(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench", renders=all_renders("nsc", GT - 5, seeded=False))
    run(monkeypatch, "--root", root, "--methods", "nsc")
    assert scores(root)["nsc"]["all"]["psnr"][0] == pytest.approx(psnr_of(5), rel=1e-6)


def test_seeded_renders_are_used_before_an_unseeded_one(tmp_path, monkeypatch):
    renders = all_renders("ours", GT + 10)
    renders.update({k[:2] + (k[2][3:],): GT + 100 for k in all_renders("ours", 0)})      # t<j>.png, far off
    root = write_root(tmp_path / "bench", renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours")
    assert scores(root)["ours"]["all"]["psnr"][0] == pytest.approx(psnr_of(10), rel=1e-6)


def test_unscored_targets_are_skipped_and_need_no_render(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench", renders=all_renders("ours", GT + 10))
    run(monkeypatch, "--root", root, "--methods", "ours")
    result = scores(root)["ours"]
    assert sorted(result["per_target"]) == ["131955_model0/p0|0", "131955_model0/p0|2",
                                            "25512_model0_v2/modern_after_1|0"]
    assert result["all"]["targets"] == 3


def test_a_missing_render_of_a_scored_target_is_refused(tmp_path, monkeypatch):
    renders = all_renders("ours", GT + 10)
    del renders[("ours", SETS[0]["name"], "s0_t2.png")]
    root = write_root(tmp_path / "bench", renders=renders)
    with pytest.raises(SystemExit, match="ours: no render of 131955_model0/p0 target 2"):
        run(monkeypatch, "--root", root, "--methods", "ours")


# ----------------------------------------------------------------------------- main: summaries
def test_the_overall_summary_is_the_mean_and_standard_error_over_targets(tmp_path, monkeypatch):
    renders = all_renders("ours", GT + 10)
    renders[("ours", SETS[0]["name"], "s0_t2.png")] = GT + 20
    renders[("ours", SETS[1]["name"], "s0_t0.png")] = GT + 40
    root = write_root(tmp_path / "bench", renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours")
    values = np.array([psnr_of(10), psnr_of(20), psnr_of(40)])
    mean, se = scores(root)["ours"]["all"]["psnr"]
    assert mean == pytest.approx(values.mean()) and se == pytest.approx(values.std(ddof=1) / np.sqrt(3))


def test_directions_are_summarised_separately_and_one_target_has_no_error(tmp_path, monkeypatch):
    renders = all_renders("ours", GT + 10)
    renders[("ours", SETS[0]["name"], "s0_t2.png")] = GT + 20
    root = write_root(tmp_path / "bench", renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours")
    result = scores(root)["ours"]
    assert result["inputs_after"]["targets"] == 2 and result["inputs_after"]["psnr"][1] > 0
    assert result["inputs_before"]["targets"] == 1
    assert result["inputs_before"]["psnr"] == [pytest.approx(psnr_of(10)), 0.0]


def test_a_direction_without_targets_is_left_out(tmp_path, monkeypatch):
    sets = [SETS[0]]
    renders = {k: v for k, v in all_renders("ours", GT + 10).items() if k[1] == SETS[0]["name"]}
    root = write_root(tmp_path / "bench", sets=sets, renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours")
    assert "inputs_before" not in scores(root)["ours"] and "inputs_after" in scores(root)["ours"]


def test_sets_are_summarised_one_by_one_in_their_order(tmp_path, monkeypatch):
    renders = all_renders("ours", GT + 10)
    renders[("ours", SETS[1]["name"], "s0_t0.png")] = GT + 40
    root = write_root(tmp_path / "bench", renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours")
    per_set = scores(root)["ours"]["per_set"]
    assert list(per_set) == [SETS[0]["name"], SETS[1]["name"]]
    assert per_set[SETS[0]["name"]]["targets"] == 2 and per_set[SETS[0]["name"]]["psnr"][1] == pytest.approx(0.0)
    assert per_set[SETS[1]["name"]]["psnr"][0] == pytest.approx(psnr_of(40))


def test_each_method_is_scored_on_its_own_renders(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench", renders={**all_renders("ours", GT + 10), **all_renders("released", GT + 30)})
    run(monkeypatch, "--root", root, "--methods", "released", "ours")
    result = scores(root)
    assert list(result) == ["released", "ours"]
    assert result["released"]["all"]["psnr"][0] == pytest.approx(psnr_of(30))
    assert result["ours"]["all"]["psnr"][0] == pytest.approx(psnr_of(10))


# ----------------------------------------------------------------------------- main: options
@pytest.mark.parametrize("region, difference", [("right", 20), ("left", 10)])
def test_a_region_scores_only_that_half_of_every_frame(tmp_path, monkeypatch, region, difference):
    renders = {k: (GT + 10, GT + 20) for k in all_renders("ours", 0)}       # 10 levels off on the left, 20 on the right
    root = write_root(tmp_path / "bench", renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours", "--region", region)
    assert scores(root, region)["ours"]["all"]["psnr"][0] == pytest.approx(psnr_of(difference), rel=1e-4)
    assert not (root / "scores_full.json").exists()


def test_the_full_region_scores_both_halves(tmp_path, monkeypatch):
    renders = {k: (GT + 10, GT + 20) for k in all_renders("ours", 0)}
    root = write_root(tmp_path / "bench", renders=renders)
    run(monkeypatch, "--root", root, "--methods", "ours")
    mse = ((10 / 255) ** 2 + (20 / 255) ** 2) / 2
    assert scores(root)["ours"]["all"]["psnr"][0] == pytest.approx(-10 * np.log10(mse), rel=1e-3)


def test_sets_option_reads_another_sets_file(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench", renders=all_renders("ours", GT + 10))
    only = tmp_path / "only.json"
    only.write_text(json.dumps([SETS[1]]))
    run(monkeypatch, "--root", root, "--methods", "ours", "--sets", only)
    assert list(scores(root)["ours"]["per_set"]) == [SETS[1]["name"]]


def test_out_dir_option_writes_the_scores_elsewhere_and_creates_the_folder(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench", renders=all_renders("ours", GT + 10))
    out = tmp_path / "scores" / "nested"
    run(monkeypatch, "--root", root, "--methods", "ours", "--out-dir", out)
    assert (out / "scores_full.json").exists() and not (root / "scores_full.json").exists()


def test_main_prints_markdown_tables_per_direction_and_per_set(tmp_path, monkeypatch, capsys):
    root = write_root(tmp_path / "bench", renders={**all_renders("ours", GT + 10), **all_renders("released", GT + 30)})
    run(monkeypatch, "--root", root, "--methods", "released", "ours")
    printed = capsys.readouterr().out
    assert printed.startswith("region: full")
    assert f"| ours | {psnr_of(10):.2f} ± 0.00 |" in printed and f"| released | {psnr_of(30):.2f} ± 0.00 |" in printed
    for part in ("all", "inputs_before", "inputs_after"):
        assert f"\n{part}: PSNR (dB) up | SSIM up | LPIPS down" in printed
    assert f"| {SETS[1]['name']} | {psnr_of(30):.2f} | {psnr_of(10):.2f} |" in printed
