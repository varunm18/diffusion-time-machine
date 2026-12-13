"""Unit tests for ``scripts/mvgen/benchmark_grids.py``: the benchmark's comparison sheets, one per view set.

Covered: which render file stands for a target (``render_of``: a seeded render before a deterministic one, none
when neither exists); the sheet's layout (one row each for the inputs, the real targets and every method; its size
from ``--thumb``; a title line unless ``--no-title``); what is pasted where (inputs, targets, renders, and an empty
row for a method without renders); the captions (capture years, "(not scored)" for targets the scores leave out);
the row labels (known methods by their long names, others capitalised, ``--gt-label``); and the options that choose
sets and the output folder (``--sets``, ``--out``, default ``<root>/figures``).

The benchmark root is a hand-made folder of solid-colour thumbnails in ``tmp_path``. Needs only numpy and PIL: runs
in the core environment (``.venv``, from the repository root) and in MVGenMaster's (from its checkout). The DejaVu
fonts the script names are replaced by PIL's default font where they are not installed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from tests.helpers import load_script

script = load_script("mvgen/benchmark_grids")

SET = {"name": "131955_model0/p1", "n_ref": 2, "dates": [2015.4, 2016.6, 1890.2, 1910.7], "scored": [True, False],
       "direction": "inputs_after"}
OTHER = {"name": "1752_model0/p0", "n_ref": 2, "dates": [1900.0, 1905.0, 2015.0, 2016.0], "scored": [True, True],
         "direction": "inputs_before"}
INPUT_RGB, GT_RGB, OURS_RGB, NSC_RGB = (200, 30, 30), (30, 200, 30), (30, 30, 200), (200, 200, 30)


@pytest.fixture(autouse=True)
def fonts(monkeypatch):
    """PIL's default font in place of font files that are not installed (the DejaVu files the script names)."""
    real = ImageFont.truetype

    def truetype(font=None, size=10, *args, **kwargs):
        if isinstance(font, (str, Path)) and not Path(font).exists():
            return ImageFont.load_default(size)         # which calls truetype again, with the font's bytes
        return real(font, size, *args, **kwargs)

    monkeypatch.setattr(ImageFont, "truetype", truetype)


@pytest.fixture
def texts(monkeypatch) -> list[tuple[tuple, str, object]]:
    """Every text drawn on a sheet: (position, text, fill)."""
    seen, real = [], ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        seen.append((tuple(xy), text, kwargs.get("fill")))
        return real(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    return seen


def solid(path: Path, rgb: tuple[int, int, int], size: int = 24) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), rgb).save(path)
    return path


def write_root(root: Path, sets=(SET,)) -> Path:
    """A benchmark root: sets.json, inputs and real targets, ``ours`` seeded renders and ``nsc`` deterministic ones."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "sets.json").write_text(json.dumps(list(sets)))
    for s in sets:
        key = s["name"].replace("/", "__")
        n_targets = len(s["dates"]) - s["n_ref"]
        for j in range(s["n_ref"]):
            solid(root / "inputs" / key / f"r{j}.png", INPUT_RGB)
        for j in range(n_targets):
            solid(root / "gt" / key / f"t{j}.png", GT_RGB)
            solid(root / "ours" / key / f"s0_t{j}.png", OURS_RGB)
            solid(root / "nsc" / key / f"t{j}.png", NSC_RGB)
    return root


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["benchmark_grids.py", *map(str, argv)])
    script.main()


def thumb_centre(row: int, column: int, thumb: int = 170, title: bool = True) -> tuple[int, int]:
    """Pixel at the centre of a row's thumbnail, by the script's layout (scaled from 170 px thumbnails)."""
    z = thumb / 170
    left, cap, gap = round(195 * z), round(18 * z), round(4 * z)
    top = round((34 if title else 6) * z)
    y = top + row * (thumb + cap) + cap - round(2 * z)
    return left + column * (thumb + gap) + thumb // 2, y + thumb // 2


def near(pixel, rgb, tol: int = 12) -> bool:
    return all(abs(int(a) - int(b)) <= tol for a, b in zip(pixel, rgb))


# ----------------------------------------------------------------------------- render_of
def test_render_of_prefers_the_seed_0_render_over_a_deterministic_one(tmp_path):
    seeded = solid(tmp_path / "ours" / "k" / "s0_t1.png", OURS_RGB)
    solid(tmp_path / "ours" / "k" / "t1.png", NSC_RGB)
    assert script.render_of(tmp_path, "ours", "k", 1) == seeded


def test_render_of_falls_back_to_a_deterministic_render_without_seed(tmp_path):
    plain = solid(tmp_path / "nsc" / "k" / "t0.png", NSC_RGB)
    assert script.render_of(tmp_path, "nsc", "k", 0) == plain


def test_render_of_ignores_renders_of_other_seeds_and_targets(tmp_path):
    solid(tmp_path / "ours" / "k" / "s1_t0.png", OURS_RGB)
    solid(tmp_path / "ours" / "k" / "s0_t1.png", OURS_RGB)
    assert script.render_of(tmp_path, "ours", "k", 0) is None


def test_render_of_is_none_for_a_method_without_folder(tmp_path):
    assert script.render_of(tmp_path, "missing", "k", 0) is None


# ----------------------------------------------------------------------------- sheets
def test_one_sheet_per_set_goes_to_figures_named_after_the_set(tmp_path, monkeypatch, capsys):
    root = write_root(tmp_path / "bench", sets=(SET, OTHER))
    run(monkeypatch, "--root", root, "--methods", "ours", "nsc")
    assert sorted(p.name for p in (root / "figures").iterdir()) == ["131955_model0__p1.jpg", "1752_model0__p0.jpg"]
    assert f"2 sheets in {root / 'figures'}" in capsys.readouterr().out


def test_the_sheet_has_a_row_for_inputs_targets_and_each_method_at_the_default_thumb_size(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root, "--methods", "ours", "nsc")
    sheet = Image.open(root / "figures" / "131955_model0__p1.jpg")
    # 195 px of labels and two 170 px targets 4 px apart; a 34 px title and four rows of 18 px captions + 170 px
    assert sheet.size == (195 + 2 * (170 + 4), 34 + 4 * (170 + 18))


def test_the_layout_scales_with_the_thumbnails(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root, "--methods", "ours", "--thumb", "85")
    sheet = Image.open(root / "figures" / "131955_model0__p1.jpg")
    assert sheet.size == (round(97.5) + 2 * (85 + 2), 17 + 3 * (85 + 9))


def test_no_title_leaves_out_the_title_line_and_its_space(tmp_path, monkeypatch, texts):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root, "--methods", "ours", "--no-title")
    sheet = Image.open(root / "figures" / "131955_model0__p1.jpg")
    assert sheet.size[1] == 6 + 3 * (170 + 18)
    assert not any("131955_model0/p1" in text for _, text, _ in texts)


def test_the_title_names_the_scene_the_direction_and_the_set(tmp_path, monkeypatch, texts):
    root = write_root(tmp_path / "bench", sets=(SET, OTHER))
    run(monkeypatch, "--root", root, "--methods", "ours")
    titles = [text for xy, text, _ in texts if xy == (6, 8)]
    assert titles == ["Great Sphinx · inputs AFTER targets · 131955_model0/p1",
                      "Sydney Harbour Bridge · inputs BEFORE targets · 1752_model0/p0"]


def test_an_unknown_scene_is_titled_by_its_set_name(tmp_path, monkeypatch, texts):
    unknown = {**OTHER, "name": "99_model0/p2"}
    root = write_root(tmp_path / "bench", sets=(unknown,))
    run(monkeypatch, "--root", root, "--methods", "ours")
    assert [text for xy, text, _ in texts if xy == (6, 8)] == ["99_model0/p2 · inputs BEFORE targets · 99_model0/p2"]


def test_captions_give_the_years_and_mark_targets_that_are_not_scored(tmp_path, monkeypatch, texts):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root, "--methods", "ours")
    drawn = [text for _, text, _ in texts]
    assert drawn.count("2015") == 1 and "2017" in drawn            # the inputs: 2015.4 and 2016.6, rounded
    assert "1890" in drawn and "1911 (not scored)" in drawn         # the targets: scored, then left out
    inputs_fill = {fill for _, text, fill in texts if text in ("2015", "2017")}
    target_fill = {fill for _, text, fill in texts if text in ("1890", "1911 (not scored)")}
    assert inputs_fill == {(160, 60, 0)} and target_fill == {(0, 90, 160)}


def test_method_rows_carry_no_captions(tmp_path, monkeypatch, texts):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root, "--methods", "ours", "nsc", "--no-title")
    captions = [text for _, text, _ in texts if text[:4].isdigit()]
    assert len(captions) == 2 + 2                                   # two inputs and two targets, nothing more


def test_rows_are_labelled_with_the_long_method_names_and_others_capitalised(tmp_path, monkeypatch, texts):
    root = write_root(tmp_path / "bench")
    solid(root / "baseline_x" / "131955_model0__p1" / "t0.png", NSC_RGB)
    run(monkeypatch, "--root", root, "--methods", "ours", "nsc", "baseline_x", "--gt-label", "Real photos")
    drawn = [text for _, text, _ in texts]
    assert {"Inputs", "Real photos", "Ours (inputs' appearance)", "NSC (target's embedding)", "Baseline_x"} <= set(drawn)
    assert "Ground truth" not in drawn


def test_inputs_targets_and_renders_are_pasted_in_their_rows(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root, "--methods", "ours", "nsc")
    sheet = np.asarray(Image.open(root / "figures" / "131955_model0__p1.jpg"))
    for row, rgb in enumerate((INPUT_RGB, GT_RGB, OURS_RGB, NSC_RGB)):
        for column in range(2):
            x, y = thumb_centre(row, column)
            assert near(sheet[y, x], rgb), (row, column, sheet[y, x])


def test_a_method_without_renders_gets_an_empty_row(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root, "--methods", "released", "ours")
    sheet = np.asarray(Image.open(root / "figures" / "131955_model0__p1.jpg"))
    for column in range(2):
        x, y = thumb_centre(2, column)
        assert near(sheet[y, x], (255, 255, 255), tol=3)            # "released": nothing rendered
        x, y = thumb_centre(3, column)
        assert near(sheet[y, x], OURS_RGB)


def test_a_missing_target_render_leaves_only_its_cell_empty(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench")
    (root / "ours" / "131955_model0__p1" / "s0_t1.png").unlink()
    run(monkeypatch, "--root", root, "--methods", "ours")
    sheet = np.asarray(Image.open(root / "figures" / "131955_model0__p1.jpg"))
    assert near(sheet[thumb_centre(2, 0)[::-1]], OURS_RGB)
    assert near(sheet[thumb_centre(2, 1)[::-1]], (255, 255, 255), tol=3)


def test_sets_option_draws_only_the_named_sets(tmp_path, monkeypatch, capsys):
    root = write_root(tmp_path / "bench", sets=(SET, OTHER))
    run(monkeypatch, "--root", root, "--methods", "ours", "--sets", "1752_model0/p0")
    assert [p.name for p in (root / "figures").iterdir()] == ["1752_model0__p0.jpg"]
    assert "1 sheets" in capsys.readouterr().out


def test_out_option_writes_the_sheets_to_another_folder_and_creates_it(tmp_path, monkeypatch):
    root = write_root(tmp_path / "bench")
    out = tmp_path / "slides" / "deep"
    run(monkeypatch, "--root", root, "--methods", "ours", "--out", out)
    assert [p.name for p in out.iterdir()] == ["131955_model0__p1.jpg"]
    assert not (root / "figures").exists()


def test_the_default_methods_are_the_four_of_the_benchmark(tmp_path, monkeypatch, texts):
    root = write_root(tmp_path / "bench")
    run(monkeypatch, "--root", root)
    labels = {text for _, text, _ in texts}
    assert {"Released MVGenMaster", "Ours (inputs' appearance)", "Ours (target's appearance)",
            "NSC (target's embedding)"} <= labels
    assert Image.open(root / "figures" / "131955_model0__p1.jpg").size[1] == 34 + 6 * (170 + 18)
