"""Unit tests of ``scripts/seva/seva_vs_mvgen_figure.py``, the plain-SEVA vs plain-MVGenMaster comparison sheet.

Covered, one behaviour per test: the sheet's size (a label column, one tile column per target, four rows, all
scaled by ``--thumb``); the rows in order (inputs, ground truth, SEVA, MVGenMaster) and which file each tile shows
(``view_j.png`` of the sample, ``seed<s>_view<j>.png`` of SEVA, ``label0_seed<s>_view<j>.png`` of MVGenMaster);
``--targets`` choosing and ordering the targets, ``--seed`` the renders, ``--seva-dir`` / ``--mvgen-dir`` where
they are read; the row labels; the capture-year captions (rounded, orange for inputs, blue for ground truth, none
for generated rows); a missing render refused; the output folder created; the required arguments.

Every file is a solid-colour PNG whose colour says which file it is, so a tile's centre pixel names its source.
The sample folder constant points at ``tmp_path`` and the font at matplotlib's bundled DejaVu Sans (the script's
system path does not exist on every machine). Runs in the core environment::

    .venv/bin/python -m pytest tests/scripts/test_seva_seva_vs_mvgen_figure.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest
from PIL import Image, ImageDraw

from tests.helpers import load_script

figure = load_script("seva/seva_vs_mvgen_figure")

SET = "old_from_modern"
YEARS = [1887.6, 1901.2, 1925.0, 2012.4, 2013.5, 2014.0, 2015.9, 2016.1]   # views 0-2 inputs, 3-7 targets
FONT = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"


def sample_colour(j):
    return (20 * j + 10, 200, 40)


def seva_colour(j, seed=0):
    return (40, 20 * j + 10, 200 - 50 * seed)


def mvgen_colour(j, seed=0):
    return (200 - 50 * seed, 40, 20 * j + 10)


def solid(path: Path, colour, side: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((side, side, 3), colour, dtype=np.uint8)).save(path)


@pytest.fixture
def dirs(tmp_path, monkeypatch) -> SimpleNamespace:
    """A sample set (3 inputs, 5 targets) and SEVA / MVGenMaster renders of its targets for seeds 0 and 1."""
    samples, seva, mvgen = tmp_path / "samples", tmp_path / "seva", tmp_path / "mvgen"
    views = [{"is_input": j < 3, "year": y} for j, y in enumerate(YEARS)]
    (samples / SET).mkdir(parents=True)
    (samples / SET / "sample.json").write_text(json.dumps({"size": 12, "views": views}))
    for j in range(8):
        solid(samples / SET / f"view_{j}.png", sample_colour(j))
    for seed in (0, 1):
        for j in range(3, 8):
            solid(seva / SET / f"seed{seed}_view{j}.png", seva_colour(j, seed))
            solid(mvgen / SET / f"label0_seed{seed}_view{j}.png", mvgen_colour(j, seed))
    monkeypatch.setattr(figure, "SAMPLES", samples)
    monkeypatch.setattr(figure, "FONT", str(FONT))
    return SimpleNamespace(samples=samples, seva=seva, mvgen=mvgen, out=tmp_path / "figures" / "sheet.png")


@pytest.fixture
def texts(monkeypatch) -> list:
    """Every ``draw.text(xy, text, fill=...)`` call, as ``(xy, text, fill)`` (still drawn for real)."""
    calls = []

    class RecordingDraw:
        def __init__(self, image):
            self.draw = ImageDraw.Draw(image)

        def text(self, xy, text, **kwargs):
            calls.append((xy, text, kwargs.get("fill")))
            return self.draw.text(xy, text, **kwargs)

    monkeypatch.setattr(figure, "ImageDraw", SimpleNamespace(Draw=RecordingDraw))
    return calls


def run_main(monkeypatch, dirs, *args) -> Image.Image:
    """Run with 170-pixel thumbnails (zoom 1: round numbers) unless ``args`` give another ``--thumb``."""
    monkeypatch.setattr(sys, "argv", ["seva_vs_mvgen_figure.py", "--set", SET, "--seva-dir", str(dirs.seva),
                                      "--mvgen-dir", str(dirs.mvgen), "--out", str(dirs.out), "--thumb", "170", *args])
    figure.main()
    return Image.open(dirs.out).convert("RGB")


def tile_centre(sheet: Image.Image, row: int, col: int) -> tuple:
    """The centre pixel of a tile at zoom 1: label column 150, top margin 6, caption 18, gap 4, tiles 170."""
    x = 150 + col * (170 + 4) + 85
    y = 6 + row * (170 + 18) + 18 - 2 + 85
    return sheet.getpixel((x, y))


# ----------------------------------------------------------------------------- layout
def test_the_sheet_has_a_label_column_five_target_columns_and_four_rows(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs)
    assert sheet.size == (150 + 5 * (170 + 4), 6 + 4 * (170 + 18))


def test_every_dimension_scales_with_the_thumbnail_size(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs, "--thumb", "340")                 # zoom 2
    assert sheet.size == (300 + 5 * (340 + 8), 12 + 4 * (340 + 36))


def test_thumbnails_are_300_pixels_by_default_with_every_length_rounded(dirs, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["seva_vs_mvgen_figure.py", "--set", SET, "--seva-dir", str(dirs.seva),
                                      "--mvgen-dir", str(dirs.mvgen), "--out", str(dirs.out)])
    figure.main()
    assert Image.open(dirs.out).size == (265 + 5 * (300 + 7), 11 + 4 * (300 + 32))   # zoom 300 / 170


def test_with_fewer_targets_than_inputs_the_inputs_set_the_column_count(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs, "--targets", "6", "4")
    assert sheet.size == (150 + 3 * 174, 6 + 4 * 188)


# ----------------------------------------------------------------------------- which file each tile shows
def test_the_first_row_shows_the_inputs_in_order(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs)
    assert [tile_centre(sheet, 0, c) for c in range(3)] == [sample_colour(j) for j in range(3)]


def test_the_second_row_shows_the_real_targets(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs)
    assert [tile_centre(sheet, 1, c) for c in range(5)] == [sample_colour(j) for j in range(3, 8)]


def test_the_third_row_shows_sevas_renders_and_the_fourth_mvgenmasters(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs)
    assert [tile_centre(sheet, 2, c) for c in range(5)] == [seva_colour(j) for j in range(3, 8)]
    assert [tile_centre(sheet, 3, c) for c in range(5)] == [mvgen_colour(j) for j in range(3, 8)]


def test_the_input_row_leaves_the_columns_past_the_inputs_white(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs)
    assert tile_centre(sheet, 0, 3) == tile_centre(sheet, 0, 4) == (255, 255, 255)


def test_targets_choose_and_order_the_columns_of_every_target_row(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs, "--targets", "6", "4")
    assert [tile_centre(sheet, 1, c) for c in range(2)] == [sample_colour(6), sample_colour(4)]
    assert [tile_centre(sheet, 2, c) for c in range(2)] == [seva_colour(6), seva_colour(4)]
    assert [tile_centre(sheet, 3, c) for c in range(2)] == [mvgen_colour(6), mvgen_colour(4)]


def test_the_seed_chooses_which_renders_are_shown(dirs, monkeypatch):
    sheet = run_main(monkeypatch, dirs, "--seed", "1")
    assert tile_centre(sheet, 2, 0) == seva_colour(3, seed=1)
    assert tile_centre(sheet, 3, 0) == mvgen_colour(3, seed=1)


def test_a_missing_render_is_refused(dirs, monkeypatch, tmp_path):
    with pytest.raises(FileNotFoundError, match="label0_seed0_view3.png"):
        run_main(monkeypatch, dirs, "--mvgen-dir", str(tmp_path / "no_renders"))


# ----------------------------------------------------------------------------- labels and captions
def test_each_row_is_labelled_on_the_left(dirs, monkeypatch, texts):
    run_main(monkeypatch, dirs)
    labels = [(xy, text) for xy, text, _ in texts if xy[0] == 6]
    assert [text for _, text in labels] == ["Inputs", "Ground truth", "SEVA", "MVGenMaster"]
    assert [xy[1] for xy, _ in labels] == [6 + r * 188 + 18 + 85 - 8 for r in range(4)]


def test_inputs_and_real_targets_are_captioned_with_their_rounded_years(dirs, monkeypatch, texts):
    run_main(monkeypatch, dirs)
    captions = [text for xy, text, _ in texts if xy[0] != 6]
    assert captions == ["1888", "1901", "1925", "2012", "2014", "2014", "2016", "2016"]


def test_input_captions_are_orange_and_target_captions_blue(dirs, monkeypatch, texts):
    run_main(monkeypatch, dirs)
    fills = [fill for xy, _, fill in texts if xy[0] != 6]
    assert fills == [(160, 60, 0)] * 3 + [(0, 90, 160)] * 5


def test_captions_sit_above_their_tiles_and_generated_rows_have_none(dirs, monkeypatch, texts):
    run_main(monkeypatch, dirs, "--targets", "7", "3")
    caption_xy = [xy for xy, _, _ in texts if xy[0] != 6]
    assert caption_xy == [(150 + c * 174 + 2, 6) for c in range(3)] + [(150 + c * 174 + 2, 6 + 188) for c in range(2)]


def test_the_ground_truth_captions_follow_the_chosen_targets(dirs, monkeypatch, texts):
    run_main(monkeypatch, dirs, "--targets", "7", "3")
    assert [text for xy, text, _ in texts if xy[0] != 6][3:] == ["2016", "2012"]


# ----------------------------------------------------------------------------- output and arguments
def test_the_output_folder_is_created_and_the_path_printed(dirs, monkeypatch, capsys):
    run_main(monkeypatch, dirs)
    assert dirs.out.is_file()
    assert capsys.readouterr().out.strip() == f"wrote {dirs.out}"


@pytest.mark.parametrize("missing", ["--set", "--out"])
def test_the_set_and_the_output_path_are_required(missing, monkeypatch, capsys):
    argv = {"--set": SET, "--out": "x.jpg"}
    argv.pop(missing)
    monkeypatch.setattr(sys, "argv", ["seva_vs_mvgen_figure.py", *[x for kv in argv.items() for x in kv]])
    with pytest.raises(SystemExit) as exit_info:
        figure.main()
    assert exit_info.value.code == 2 and missing.lstrip("-") in capsys.readouterr().err
