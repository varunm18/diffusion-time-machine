"""Unit tests for ``scripts/mvgen/dataset_stats.py``: the multi-scene dataset's statistics as one JSON file.

Covered: ``folder_id`` (the scene id in a folder name); ``scene_stats`` on hand-built scene folders (views, usable
views, usable views with reliable depth; the old / 1970-1999 / 2000-on counts and the oldest, newest and median
dates of usable views only; monochrome counts with missing flags read as colour; the decade histogram, clipped
at both ends; the mean date confidence; a scene without usable views); and ``main`` (one entry per scene of the
training and held-out lists, in order, with its split; names and places from the selection table, missing values
as null; a scene that the table does not list; dated events without construction, at most six).

``PLAN`` (``data/multiscene_plan`` in the repository) is pointed at a folder in ``tmp_path``, so nothing under
``data/`` is read. Needs only numpy and pandas (with pyarrow): runs in the core environment (``.venv``, from the
repository root) and in MVGenMaster's (from its checkout).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.helpers import load_script

script = load_script("mvgen/dataset_stats")


def write_scene(folder: Path, dates, usable=None, mono=None, confidence=None, depth_ok=None) -> Path:
    """A scene folder with only what the statistics read: ``views.parquet`` and ``depth_stats.parquet``."""
    n = len(dates)
    folder.mkdir(parents=True)
    pd.DataFrame({"file_key": [f"v{i}.jpg" for i in range(n)], "date_mid": np.asarray(dates, dtype=float),
                  "usable": [True] * n if usable is None else usable,
                  "is_monochrome": [False] * n if mono is None else mono,
                  "date_confidence": [1.0] * n if confidence is None else confidence}).to_parquet(
        folder / "views.parquet", index=False)
    ok = [True] * n if depth_ok is None else depth_ok
    pd.DataFrame({"row": np.arange(n), "ok": ok}).to_parquet(folder / "depth_stats.parquet", index=False)
    return folder


# ----------------------------------------------------------------------------- folder_id
@pytest.mark.parametrize("name, sid", [("25512_model0_v2", 25512), ("131955_model0", 131955), ("7", 7)])
def test_folder_id_is_the_number_before_the_first_underscore(name, sid):
    assert script.folder_id(Path("/x") / name) == sid


# ----------------------------------------------------------------------------- scene_stats
def test_views_usable_and_depth_ok_are_counted_and_depth_only_among_usable_views(tmp_path):
    folder = write_scene(tmp_path / "1_model0", [1900, 1950, 2010, 2015],
                         usable=[True, True, True, False], depth_ok=[True, False, True, True])
    stats = script.scene_stats(folder)
    assert (stats["views"], stats["usable"], stats["depth_ok"]) == (4, 3, 2)
    assert stats["folder"] == str(folder)


def test_periods_and_date_range_are_of_usable_views_only(tmp_path):
    folder = write_scene(tmp_path / "1_model0", [1850, 1969.9, 1970, 1999.9, 2000, 2020, 1800],
                         usable=[True, True, True, True, True, True, False])
    stats = script.scene_stats(folder)
    assert (stats["old"], stats["y1970_1999"], stats["y2000"]) == (2, 2, 2)
    assert (stats["oldest"], stats["newest"]) == (1850.0, 2020.0)       # not the unusable 1800
    assert stats["median_year"] == pytest.approx(1984.95)


def test_monochrome_counts_read_a_missing_flag_as_colour_and_split_out_modern_prints(tmp_path):
    folder = write_scene(tmp_path / "1_model0", [1900, 1990, 2010, 2015, 1920],
                         mono=[True, True, None, False, True], usable=[True, True, True, True, False])
    stats = script.scene_stats(folder)
    assert stats["monochrome"] == 2                     # 1900 and 1990; the unusable 1920 print is not counted
    assert stats["monochrome_modern"] == 1              # 1990: dated after the old period


def test_decades_count_usable_views_and_clip_dates_outside_the_range(tmp_path):
    folder = write_scene(tmp_path / "1_model0", [1820.0, 1845.5, 1849.9, 2025.0, 2041.0, 1900.0],
                         usable=[True, True, True, True, True, False])
    decades = script.scene_stats(folder)["decades"]
    assert list(decades) == [str(d) for d in range(1840, 2030, 10)]
    assert decades["1840"] == 3                         # 1820 clipped up, 1845.5, 1849.9
    assert decades["2020"] == 2                         # 2025, and 2041 clipped down
    assert decades["1900"] == 0 and sum(decades.values()) == 5


def test_date_confidence_is_averaged_over_usable_views(tmp_path):
    folder = write_scene(tmp_path / "1_model0", [1900, 1950, 2000], confidence=[0.2, 0.6, 0.0],
                         usable=[True, True, False])
    assert script.scene_stats(folder)["date_conf_mean"] == pytest.approx(0.4)


def test_a_scene_without_usable_views_has_no_date_range(tmp_path):
    folder = write_scene(tmp_path / "1_model0", [1900, 2000], usable=[False, False])
    with pytest.warns(RuntimeWarning):                  # the mean confidence of no views
        stats = script.scene_stats(folder)
    assert (stats["usable"], stats["old"], stats["y2000"], stats["monochrome"]) == (0, 0, 0, 0)
    assert stats["oldest"] is None and stats["newest"] is None and stats["median_year"] is None
    assert math.isnan(stats["date_conf_mean"])


def test_depth_stats_rows_that_are_not_ok_do_not_count(tmp_path):
    folder = write_scene(tmp_path / "1_model0", [1900, 2000, 2010], depth_ok=[False, False, False])
    assert script.scene_stats(folder)["depth_ok"] == 0


# ----------------------------------------------------------------------------- main
SELECTION = pd.DataFrame({
    "scene_id": [101, 202], "scene": ["Stari_Most", "Forth_Bridge"], "role": ["train", "heldout"],
    "country": ["Bosnia", "UK"], "continent": ["Europe", "Europe"], "city": ["Mostar", np.nan],
    "type": ["bridge", "bridge"], "known_change": ["1993 destroyed", np.nan], "lat": [43.3, 56.0],
    "lon": [17.8, -3.4], "top_source": ["commons", "commons"]})
EVENTS = pd.DataFrame({
    "scene_id": [101, 101, 101, 202] + [202] * 7,
    "year": [1566, 1993, np.nan, 1890] + [1900 + i for i in range(7)],
    "event": ["built", "destroyed", "undated", "opened"] + [f"event {i}" for i in range(7)],
    "kind": ["construction/extension", "destruction", "other", "opening"] + ["other"] * 7})


@pytest.fixture
def plan(tmp_path, monkeypatch) -> Path:
    """A plan folder: selection and events tables, and lists of two training scenes and one held-out scene."""
    plan = tmp_path / "plan"
    (plan / "scene_pool").mkdir(parents=True)
    SELECTION.to_csv(plan / "scene_pool" / "selection.csv", index=False)
    EVENTS.to_csv(plan / "scene_pool" / "events_table.csv", index=False)
    scenes = tmp_path / "datasets"
    train = [write_scene(scenes / "101_model0", [1900, 1950, 2010]),
             write_scene(scenes / "303_model1", [2001, 2002], usable=[True, False])]
    held = [write_scene(scenes / "202_model0", [1890, 2015])]
    (plan / "scenes_train.txt").write_text("\n".join(map(str, train)) + "\n")
    (plan / "scenes_heldout.txt").write_text(" ".join(map(str, held)))
    monkeypatch.setattr(script, "PLAN", plan)
    return plan


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["dataset_stats.py", *map(str, argv)])
    script.main()


def test_main_lists_the_training_then_the_heldout_scenes_with_their_split(plan, tmp_path, monkeypatch):
    out = tmp_path / "stats.json"
    run(monkeypatch, "--out", out)
    result = json.loads(out.read_text())
    assert result["old_before"] == 1970.0 and result["decades"] == list(range(1840, 2030, 10))
    assert [(s["scene_id"], s["split"]) for s in result["scenes"]] == [(101, "train"), (303, "train"), (202, "heldout")]
    assert [s["usable"] for s in result["scenes"]] == [3, 1, 2]


def test_main_writes_to_the_plan_folder_by_default(plan, monkeypatch):
    run(monkeypatch)
    assert (plan / "dataset_stats.json").exists()


def test_main_takes_names_and_places_from_the_selection_table(plan, tmp_path, monkeypatch):
    out = tmp_path / "stats.json"
    run(monkeypatch, "--out", out)
    mostar = json.loads(out.read_text())["scenes"][0]
    assert mostar["name"] == "Stari Most"
    assert {k: mostar[k] for k in ("role", "country", "continent", "city", "type", "known_change", "top_source")} == {
        "role": "train", "country": "Bosnia", "continent": "Europe", "city": "Mostar", "type": "bridge",
        "known_change": "1993 destroyed", "top_source": "commons"}
    assert (mostar["lat"], mostar["lon"]) == (43.3, 17.8)


def test_missing_values_of_the_selection_table_are_written_as_null(plan, tmp_path, monkeypatch):
    out = tmp_path / "stats.json"
    run(monkeypatch, "--out", out)
    forth = json.loads(out.read_text())["scenes"][2]
    assert forth["name"] == "Forth Bridge" and forth["city"] is None and forth["known_change"] is None


def test_a_scene_missing_from_the_selection_table_is_named_by_its_id(plan, tmp_path, monkeypatch):
    out = tmp_path / "stats.json"
    run(monkeypatch, "--out", out)
    unknown = json.loads(out.read_text())["scenes"][1]
    assert unknown["name"] == "303" and "country" not in unknown and unknown["events"] == []


def test_events_are_dated_without_construction_and_at_most_six(plan, tmp_path, monkeypatch):
    out = tmp_path / "stats.json"
    run(monkeypatch, "--out", out)
    scenes = json.loads(out.read_text())["scenes"]
    assert scenes[0]["events"] == ["1993: destroyed"]                       # not the construction, not the undated
    assert scenes[2]["events"] == ["1890: opened"] + [f"{1900 + i}: event {i}" for i in range(5)]


def test_main_prints_the_totals(plan, tmp_path, monkeypatch, capsys):
    out = tmp_path / "stats.json"
    run(monkeypatch, "--out", out)
    assert f"2 training scenes, 1 held out; usable views 6, old 3 -> {out}" in capsys.readouterr().out
