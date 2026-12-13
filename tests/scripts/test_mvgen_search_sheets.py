"""Unit tests for ``scripts/mvgen/search_sheets.py``: contact sheets of the best camera-path candidates.

Covered: the steadiness filter (candidates above the ``--max-flicker`` quantile of flicker are left out); the
ranking (by ``change``, the best candidate of every scene first, then the rest) and ``ranking.json``; how many
sheets are written (``--sheets``, ``--per-sheet``, none past the last candidate) and their size; what a candidate's
three rows show (its three inputs, then four frames spread over the path for each of its two dates); and the
labels.

The search folder is hand-made in ``tmp_path``: ``scores.json`` and, per candidate, solid-colour inputs and frames
whose colour encodes which frame they are. Needs only numpy and PIL: runs in the core environment (``.venv``, from
the repository root) and in MVGenMaster's (from its checkout). The DejaVu font the script names is replaced by PIL's
default font where it is not installed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from tests.helpers import load_script

script = load_script("mvgen/search_sheets")
T = 40                      # thumbnail side used by the tests (--thumb)
FRAMES = 13


@pytest.fixture(autouse=True)
def fonts(monkeypatch):
    """PIL's default font in place of font files that are not installed (the DejaVu file the script names)."""
    real = ImageFont.truetype

    def truetype(font=None, size=10, *args, **kwargs):
        if isinstance(font, (str, Path)) and not Path(font).exists():
            return ImageFont.load_default(size)         # which calls truetype again, with the font's bytes
        return real(font, size, *args, **kwargs)

    monkeypatch.setattr(ImageFont, "truetype", truetype)


@pytest.fixture
def texts(monkeypatch) -> list[str]:
    """Every text drawn on a sheet."""
    seen, real = [], ImageDraw.ImageDraw.text

    def record(self, xy, text, *args, **kwargs):
        seen.append(text)
        return real(self, xy, text, *args, **kwargs)

    monkeypatch.setattr(ImageDraw.ImageDraw, "text", record)
    return seen


def frame_colour(date_index: int, frame: int) -> tuple[int, int, int]:
    return (15 * frame, 120 * date_index + 40, 200)


def candidate(search: Path, name: str, scene: str, change: float, flicker: float, years=(1900.0, 2015.0)) -> dict:
    """One candidate's folder (inputs and frames of two dates) and its record in scores.json."""
    folder = search / name
    folder.mkdir(parents=True)
    for j in range(3):
        Image.new("RGB", (16, 16), (250, 10 + 80 * j, 10)).save(folder / f"input{j}.jpg", quality=95)
    for d, year in enumerate(years):
        (folder / f"{year:.0f}").mkdir()
        for f in range(FRAMES):
            Image.new("RGB", (16, 16), frame_colour(d, f)).save(folder / f"{year:.0f}" / f"f{f:02d}.jpg", quality=95)
    return {"scene": scene, "direction": "future", "mode": "orbit", "input_dates": [1890.5, 1891.0, 1895.25],
            "dates": [{"year": y, "look": "inputs"} for y in years],
            "score": {"change": change, "colour": 0.0, "flicker": flicker, "sharp": 1.0}}


def write_search(search: Path, specs: list[tuple[str, str, float, float]]) -> Path:
    search.mkdir(parents=True, exist_ok=True)
    scores = {name: candidate(search, name, scene, change, flicker) for name, scene, change, flicker in specs}
    (search / "scores.json").write_text(json.dumps(scores))
    return search


# name, scene, change, flicker
SPECS = [("a__1", "/d/a", 0.9, 0.10), ("a__2", "/d/a", 0.8, 0.20), ("b__1", "/d/b", 0.5, 0.15),
         ("a__3", "/d/a", 0.95, 0.90), ("c__1", "/d/c", 0.3, 0.12)]


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["search_sheets.py", *map(str, argv)])
    script.main()


def ranking(search: Path) -> list[str]:
    return json.loads((search / "ranking.json").read_text())


def near(pixel, rgb, tol: int = 14) -> bool:
    return all(abs(int(a) - int(b)) <= tol for a, b in zip(pixel, rgb))


# ----------------------------------------------------------------------------- ranking
def test_candidates_above_the_flicker_quantile_are_left_out(tmp_path, monkeypatch, capsys):
    search = write_search(tmp_path / "search", SPECS)
    run(monkeypatch, "--search", search, "--thumb", T)
    assert "a__3" not in ranking(search)                    # the most changed, but the least steady
    assert "5 candidates, 4 steady enough" in capsys.readouterr().out


def test_the_best_candidate_of_every_scene_comes_first_then_the_rest_by_change(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS)
    run(monkeypatch, "--search", search, "--thumb", T)
    assert ranking(search) == ["a__1", "b__1", "c__1", "a__2"]


def test_a_flicker_quantile_of_one_keeps_every_candidate(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS)
    run(monkeypatch, "--search", search, "--thumb", T, "--max-flicker", 1.0)
    assert ranking(search) == ["a__3", "b__1", "c__1", "a__1", "a__2"]


def test_a_flicker_quantile_of_zero_keeps_only_the_steadiest(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS)
    run(monkeypatch, "--search", search, "--thumb", T, "--max-flicker", 0.0)
    assert ranking(search) == ["a__1"]


# ----------------------------------------------------------------------------- sheets
def test_sheets_hold_per_sheet_candidates_and_stop_after_the_last(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS)
    run(monkeypatch, "--search", search, "--thumb", T, "--per-sheet", 3, "--sheets", 5)
    assert sorted(p.name for p in search.glob("sheet_*.jpg")) == ["sheet_0.jpg", "sheet_1.jpg"]
    assert Image.open(search / "sheet_0.jpg").size == (4 * T, 3 * 3 * T)        # three candidates, three rows each
    assert Image.open(search / "sheet_1.jpg").size == (4 * T, 1 * 3 * T)        # the one left over


def test_the_sheets_option_caps_the_number_of_sheets(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS)
    run(monkeypatch, "--search", search, "--thumb", T, "--per-sheet", 1, "--sheets", 2)
    assert sorted(p.name for p in search.glob("sheet_*.jpg")) == ["sheet_0.jpg", "sheet_1.jpg"]


def test_a_candidate_shows_its_three_inputs_on_its_first_row(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS[:1])
    run(monkeypatch, "--search", search, "--thumb", T, "--max-flicker", 1.0)
    sheet = np.asarray(Image.open(search / "sheet_0.jpg"))
    for j in range(3):
        assert near(sheet[T // 2, j * T + T // 2], (250, 10 + 80 * j, 10))


def test_each_date_row_shows_four_frames_spread_from_the_first_to_the_last(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS[:1])
    run(monkeypatch, "--search", search, "--thumb", T, "--max-flicker", 1.0)
    sheet = np.asarray(Image.open(search / "sheet_0.jpg"))
    picked = np.linspace(0, FRAMES - 1, 4).round().astype(int)
    assert picked.tolist() == [0, 4, 8, 12]
    for d in range(2):
        for c, frame in enumerate(picked):
            # bottom-right part of the cell, away from the year label in its top-left corner
            assert near(sheet[(d + 1) * T + 3 * T // 4, c * T + 3 * T // 4], frame_colour(d, frame)), (d, c)


def test_labels_give_rank_scene_direction_mode_change_inputs_and_years(tmp_path, monkeypatch, texts):
    search = write_search(tmp_path / "search", SPECS[:2])
    run(monkeypatch, "--search", search, "--thumb", T, "--max-flicker", 1.0)
    assert "#0 a future orbit chg 0.90" in texts and "#1 a future orbit chg 0.80" in texts
    assert texts.count("1900") == 2 and texts.count("2015") == 2
    assert "inputs [1890.5, 1891.0, 1895.25]" in texts


def test_long_labels_are_cut_to_forty_characters(tmp_path, monkeypatch, texts):
    name = "a_scene_with_a_very_long_folder_name_model0__future__1-2-3__orbit__g3"
    search = write_search(tmp_path / "search", [(name, "/d/a", 0.5, 0.1)])
    run(monkeypatch, "--search", search, "--thumb", T)
    label = next(t for t in texts if t.startswith("#0 "))
    assert len(label) == 40 and label.startswith("#0 a_scene_with_a_very_long_folder_name_")


def test_ranking_is_written_even_when_no_sheet_is_asked_for(tmp_path, monkeypatch):
    search = write_search(tmp_path / "search", SPECS)
    run(monkeypatch, "--search", search, "--thumb", T, "--sheets", 0)
    assert not list(search.glob("sheet_*.jpg")) and ranking(search) == ["a__1", "b__1", "c__1", "a__2"]
