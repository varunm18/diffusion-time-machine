"""Unit tests for ``scripts/iconic/summarize.py``: the per-place summary of the harvest.

Covered, on hand-built tables under ``tmp_path`` (the module's data paths are redirected there):

* ``training_scenes``: scene names of the multi-scene training lists (only lists that exist, their union, cached);
* ``by_decade``: the ``"1900s:3 1910s:5 wide:2"`` text;
* ``scene_old_count``: old real photos in the MegaScenes scene itself (medium, window and confidence boundaries);
* ``recommend``: the manual count of true views when present, else the automatic match counts, at every threshold;
* ``summarize_place``: every count of a place's row, and ``None`` for a place that is not matched yet;
* ``markdown_table``;
* ``main``: ``summary.csv`` with recommendations, the optional ``manual_review.csv`` merge, and the printed tables.

Runs in the project's environment (``.venv``); ``scripts/iconic`` is put on the import path because the script
imports its sibling modules (``old_photos``, ``places``) by name. No network.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from tests.helpers import REPO, load_script

ICONIC = str(REPO / "scripts" / "iconic")
if ICONIC not in sys.path:
    sys.path.insert(0, ICONIC)

summarize = load_script("iconic/summarize")
places = load_script("iconic/places")

from timemachine.config import DataPaths  # noqa: E402

SID = 537


@pytest.fixture()
def paths(tmp_path, monkeypatch):
    """The module's data root and output folder moved to ``tmp_path``; the training-scene cache emptied."""
    data = DataPaths(root=tmp_path)
    monkeypatch.setattr(summarize, "PATHS", data)
    monkeypatch.setattr(summarize, "OUT", tmp_path / "iconic")
    cached = summarize.training_scenes          # (a later fixture may replace the module's attribute)
    cached.cache_clear()
    yield data
    cached.cache_clear()


def place(scene_id: int = SID, main_until: int = 1960, label: str = "Stari Most") -> places.Place:
    return places.Place(scene_id, "Stari_Most", label, categories=[], searches=[], main_until=main_until)


def write_dates(paths: DataPaths, scene_id: int, rows: list[dict]) -> None:
    base = dict(medium="photo", date_hi=1930.0, date_confidence=0.9)
    target = paths.dates_table(scene_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{**base, **row} for row in rows]).to_parquet(target, index=False)


def write_categories(paths: DataPaths, categories: dict[str, int]) -> None:
    paths.categories.parent.mkdir(parents=True, exist_ok=True)
    paths.categories.write_text(json.dumps(categories))


def write_plan(paths: DataPaths, name: str, text: str) -> None:
    folder = paths.root / "multiscene_plan"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text)


# --- training_scenes ----------------------------------------------------------------------------------------------
def test_training_scenes_names_the_scenes_in_the_training_lists(paths):
    write_categories(paths, {"Notre-Dame": 25512, "Stari_Most": 537, "Elsewhere": 99})
    write_plan(paths, "scenes_train.txt", "data/datasets/25512_model0\n/abs/path/537_model2\n")
    assert summarize.training_scenes() == frozenset({"Notre-Dame", "Stari_Most"})


def test_training_scenes_joins_every_list_and_ignores_missing_ones(paths):
    write_categories(paths, {"A": 1, "B": 2, "C": 3})
    write_plan(paths, "scenes_train_ms1.txt", "x/1_model0\n")
    write_plan(paths, "scenes_train_ms2.txt", "x/3_model0\n")
    assert summarize.training_scenes() == frozenset({"A", "C"})


def test_training_scenes_ignores_lists_not_named_in_training_lists(paths):
    write_categories(paths, {"A": 1})
    write_plan(paths, "scenes_eval.txt", "x/1_model0\n")
    assert summarize.training_scenes() == frozenset()


def test_training_scenes_only_reads_ids_written_as_dataset_folders(paths):
    write_categories(paths, {"A": 1, "B": 2})
    write_plan(paths, "scenes_train.txt", "scene 1\n/2_model0\n")
    assert summarize.training_scenes() == frozenset({"B"})


def test_training_scenes_is_computed_once(paths):
    write_categories(paths, {"A": 1, "B": 2})
    write_plan(paths, "scenes_train.txt", "x/1_model0\n")
    first = summarize.training_scenes()
    write_plan(paths, "scenes_train.txt", "x/2_model0\n")
    assert summarize.training_scenes() is first


# --- by_decade ----------------------------------------------------------------------------------------------------
def test_by_decade_counts_photos_per_decade_in_order():
    old = pd.DataFrame({"decade": pd.array([1910, 1900, 1910, 1950], dtype="Int64")})
    assert summarize.by_decade(old) == "1900s:1 1910s:2 1950s:1"


def test_by_decade_adds_the_count_of_loosely_dated_photos():
    old = pd.DataFrame({"decade": pd.array([1900, None, None], dtype="Int64")})
    assert summarize.by_decade(old) == "1900s:1 wide:2"


def test_by_decade_of_only_loosely_dated_photos_gives_only_the_wide_count():
    old = pd.DataFrame({"decade": pd.array([None, None], dtype="Int64")})
    assert summarize.by_decade(old).split() == ["wide:2"]


def test_by_decade_of_no_photos_is_empty():
    assert summarize.by_decade(pd.DataFrame({"decade": pd.array([], dtype="Int64")})) == ""


# --- scene_old_count ----------------------------------------------------------------------------------------------
def test_scene_old_count_counts_confident_old_real_photos(paths):
    write_dates(paths, SID, [dict(), dict(medium="postcard"), dict(medium="unknown"), dict(date_hi=1961.0),
                             dict(date_hi=1962.0), dict(date_confidence=summarize.MIN_CONFIDENCE),
                             dict(date_confidence=summarize.MIN_CONFIDENCE - 0.01), dict(date_hi=np.nan)])
    assert summarize.scene_old_count(place()) == 3            # the first, the 1961 and the borderline-confident


def test_scene_old_count_uses_the_places_window(paths):
    write_dates(paths, SID, [dict(date_hi=1974.0), dict(date_hi=1975.0)])
    assert summarize.scene_old_count(place(main_until=1973)) == 1


def test_scene_old_count_uses_the_same_confidence_as_old_photos():
    assert summarize.MIN_CONFIDENCE == load_script("iconic/old_photos").MIN_CONFIDENCE


# --- recommend ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("views, expected", [(15, "pose"), (40, "pose"), (14, "maybe"), (10, "maybe"), (9, "skip"),
                                             (0, "skip"), (15.0, "pose")])
def test_recommend_from_the_manual_count_of_true_views(views, expected):
    assert summarize.recommend({"true_views": views, "matched_06": 0, "matched_05": 0}) == expected


def test_recommend_prefers_the_manual_count_over_the_automatic_matches():
    assert summarize.recommend({"true_views": 3, "matched_06": 100, "matched_05": 100}) == "skip"


@pytest.mark.parametrize("matched_06, matched_05, expected", [(15, 15, "pose"), (14, 15, "look first"),
                                                              (10, 10, "look first"), (9, 14, "skip"),
                                                              (0, 0, "skip")])
def test_recommend_from_the_automatic_matches_without_a_manual_count(matched_06, matched_05, expected):
    assert summarize.recommend({"true_views": np.nan, "matched_06": matched_06, "matched_05": matched_05}) == expected


def test_recommend_without_a_true_views_column_uses_the_automatic_matches():
    assert summarize.recommend({"matched_06": 20, "matched_05": 20}) == "pose"


# --- summarize_place ----------------------------------------------------------------------------------------------
def match_row(**kwargs) -> dict:
    row = dict(file_key="a.jpg", era="main", kind="photo", in_megascenes=False, megascenes_scenes=[],
               similarity=0.7, posed_in_scene=False, decade=1920)
    row.update(kwargs)
    return row


@pytest.fixture()
def matched(paths, monkeypatch):
    """Scene 537 harvested, matched and dated under ``tmp_path``; training scenes = {"Train_Scene"}."""
    folder = paths.root / "iconic" / str(SID)
    folder.mkdir(parents=True)
    pd.DataFrame({"file_key": [f"{i}.jpg" for i in range(12)]}).to_parquet(folder / "files.parquet", index=False)
    pd.DataFrame({"file_key": ["m1.jpg", "m2.jpg", "m3.jpg"]}).to_parquet(folder / "modern.parquet", index=False)
    rows = [
        match_row(similarity=0.65, in_megascenes=True, megascenes_scenes=["Train_Scene"], posed_in_scene=True),
        match_row(similarity=0.55, kind="unknown", decade=None),
        match_row(similarity=0.45, megascenes_scenes=["Other_Scene"], decade=1930),
        match_row(similarity=0.30, in_megascenes=True, megascenes_scenes=["Other_Scene", "Train_Scene"]),
        match_row(similarity=0.90, kind="postcard"),
        match_row(similarity=0.40, kind="postcard"),
        match_row(similarity=0.70, era="late"),
        match_row(similarity=0.20, era="late", kind="unknown"),
        match_row(similarity=0.95, era="late", kind="postcard"),
    ]
    frame = pd.DataFrame(rows)
    frame["decade"] = frame["decade"].astype("Int64")
    frame.to_parquet(folder / "matches.parquet", index=False)
    write_dates(paths, SID, [dict(), dict(), dict(medium="postcard")])
    monkeypatch.setattr(summarize, "training_scenes", lambda: frozenset({"Train_Scene"}))
    return folder


def test_summarize_place_is_none_for_a_place_without_matches(paths):
    assert summarize.summarize_place(place()) is None


def test_summarize_place_describes_the_place(matched):
    row = summarize.summarize_place(place())
    assert (row["scene_id"], row["place"], row["old_window"]) == (SID, "Stari Most", "<= 1960")
    assert (row["harvested_files"], row["modern_posed"], row["scene_old_photos_census"]) == (12, 3, 2)


def test_summarize_place_counts_old_window_photos_inside_and_outside_megascenes(matched):
    row = summarize.summarize_place(place())
    assert (row["old_photos"], row["old_inside_megascenes"], row["old_outside_megascenes"]) == (4, 2, 2)
    assert row["old_kind_unknown"] == 1


def test_summarize_place_counts_old_photos_held_by_training_scenes(matched):
    assert summarize.summarize_place(place())["old_in_training_scenes"] == 2


def test_summarize_place_counts_matches_at_each_threshold(matched):
    row = summarize.summarize_place(place())
    assert (row["matched_06"], row["matched_05"], row["matched_04"]) == (1, 2, 3)
    assert (row["matched_06_outside_megascenes"], row["matched_06_not_posed"], row["old_posed_in_scene"]) == (0, 0, 1)


def test_summarize_place_counts_postcards_and_late_photos_apart(matched):
    row = summarize.summarize_place(place())
    assert (row["postcards"], row["postcards_matched_06"]) == (2, 1)
    assert (row["late_photos_to_1990"], row["late_matched_06"]) == (2, 1)


def test_summarize_place_lists_old_photos_by_decade(matched):
    assert summarize.summarize_place(place())["old_by_decade"] == "1920s:2 1930s:1 wide:1"


# --- markdown_table -----------------------------------------------------------------------------------------------
def test_markdown_table_has_a_header_a_separator_and_one_line_per_row():
    table = pd.DataFrame({"place": ["Stari Most", "Taksim"], "≥0.6": [3, 0]})
    assert summarize.markdown_table(table) == "| place | ≥0.6 |\n|---|---|\n| Stari Most | 3 |\n| Taksim | 0 |"


def test_markdown_table_of_no_rows_is_only_the_header():
    assert summarize.markdown_table(pd.DataFrame(columns=["a"])) == "| a |\n|---|"


# --- main ---------------------------------------------------------------------------------------------------------
@pytest.fixture()
def two_places(matched, monkeypatch):
    """Scene 537 matched (as in ``matched``), scene 2 harvested but not matched."""
    monkeypatch.setattr(summarize, "PLACES", [place(), place(scene_id=2, label="Unmatched")])
    return matched.parent


def test_main_writes_one_summary_row_per_matched_place_with_a_recommendation(two_places, capsys):
    summarize.main()
    table = pd.read_csv(two_places / "summary.csv")
    assert table.scene_id.tolist() == [SID]
    assert table.recommendation.tolist() == ["skip"]
    assert "true_views" not in table


def test_main_takes_true_views_from_the_manual_review(two_places, capsys):
    pd.DataFrame({"scene_id": [SID, 2], "place": ["ignored", "ignored"], "true_views": [20, 5]}) \
        .to_csv(two_places / "manual_review.csv", index=False)
    summarize.main()
    table = pd.read_csv(two_places / "summary.csv")
    assert table.place.tolist() == ["Stari Most"]           # the review's own place column is dropped
    assert (table.true_views.tolist(), table.recommendation.tolist()) == ([20], ["pose"])


def test_main_prints_the_summary_and_the_decades_as_markdown_tables(two_places, capsys):
    summarize.main()
    printed = capsys.readouterr().out
    assert printed.startswith("| place | window | old outside MS | old inside MS | ≥0.6 | ≥0.5 | ≥0.4 |")
    assert "| Stari Most | <= 1960 | 2 | 2 | 1 | 2 | 3 |" in printed
    assert "| place | old_by_decade |\n|---|---|\n| Stari Most | 1920s:2 1930s:1 wide:1 |" in printed
    assert "true views" not in printed


def test_main_prints_the_true_views_column_when_there_is_a_manual_review(two_places, capsys):
    pd.DataFrame({"scene_id": [SID], "true_views": [12]}).to_csv(two_places / "manual_review.csv", index=False)
    summarize.main()
    assert "| true views |" in capsys.readouterr().out


def test_main_before_any_place_is_matched_says_so_and_writes_nothing(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(summarize, "OUT", tmp_path)
    monkeypatch.setattr(summarize, "summarize_place", lambda place: None)
    summarize.main()
    assert "no place has been matched yet" in capsys.readouterr().out
    assert not (tmp_path / "summary.csv").exists()
