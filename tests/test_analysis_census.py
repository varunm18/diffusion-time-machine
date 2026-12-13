"""Unit tests for ``timemachine.analysis.census``: how many dated, photographic and posed images each scene has.

Scene tables (image metadata, dates, poses) are tiny Parquet files written into a ``DataPaths`` rooted at
``tmp_path``; the other functions take small hand-built frames. Covered (beyond ``tests/test_census.py``):

* ``assign_era``: era boundaries (lower bound inclusive), the width limit, the input index;
* ``load_scene``: one row per file with its date, the sorted COLMAP models it is registered in, the
  ``registered`` / ``photographic`` flags and era; scenes without a poses table or files without a date;
* ``era_counts``: every era column present (zero-filled) plus ``pre-1970``, several group keys;
* ``model_census``: per-model counts of photographic files, the ``MIN_MODEL_FILES`` cut on the model's size
  (counted over all files), the scene column, no registered photos;
* ``scene_summary``: headline counts per era for all / photographic / posed files and the best model
  (most pre-1970 files, then most 2000+ files), or none;
* ``passes_gate``: both gates at their thresholds, custom thresholds, nullable best model, input unchanged.

Runs in the core environment (``.venv``: numpy, pandas, pyarrow).
"""
import numpy as np
import pandas as pd
import pytest

from timemachine.analysis import census
from timemachine.analysis.census import (
    ERA_LABELS, MAX_ERA_WIDTH, assign_era, era_counts, load_scene, model_census, passes_gate, scene_summary,
)
from timemachine.config import DataPaths

SCENE = 7


# ----------------------------------------------------------------------------- assign_era
@pytest.mark.parametrize("mid, era", [
    (1899.99, "pre-1900"), (1900.0, "1900-1944"), (1944.99, "1900-1944"), (1945.0, "1945-1969"),
    (1969.99, "1945-1969"), (1970.0, "1970-1999"), (1999.99, "1970-1999"), (2000.0, "2000+"),
    (1200.0, "pre-1900"), (2030.0, "2000+"),
])
def test_assign_era_puts_each_midpoint_in_its_era_with_inclusive_lower_bounds(mid, era):
    assert assign_era(pd.Series([mid]), pd.Series([1.0])).tolist() == [era]


@pytest.mark.parametrize("width, era", [(MAX_ERA_WIDTH, "1900-1944"), (MAX_ERA_WIDTH + 0.01, "undated"),
                                        (np.nan, "undated")])
def test_assign_era_places_intervals_up_to_the_maximum_width_only(width, era):
    assert assign_era(pd.Series([1920.0]), pd.Series([width])).tolist() == [era]


def test_assign_era_keeps_the_index_of_its_input():
    era = assign_era(pd.Series([1920.0, 2010.0], index=[5, 9]), pd.Series([1.0, 1.0], index=[5, 9]))
    assert list(era.index) == [5, 9] and era.tolist() == ["1900-1944", "2000+"]


# ----------------------------------------------------------------------------- load_scene
def write_scene(paths: DataPaths, dates: dict[str, tuple], poses: list[tuple[str, int]] | None,
                undated: tuple[str, ...] = ()) -> None:
    """``dates``: file_key -> (date_mid, date_width, medium); ``undated`` files have metadata but no date row."""
    keys = [*dates, *undated]
    meta = pd.DataFrame({"scene_id": SCENE, "file_key": keys, "title": keys, "width": 800, "height": 600,
                         "license": "CC0", "description": "not read"})
    dates_df = pd.DataFrame([{"scene_id": SCENE, "file_key": k, "date_mid": mid, "date_width": width, "medium": medium}
                             for k, (mid, width, medium) in dates.items()])
    tables = [(paths.image_metadata_table(SCENE), meta), (paths.dates_table(SCENE), dates_df)]
    if poses is not None:
        tables.append((paths.poses_table(SCENE), pd.DataFrame(poses, columns=["file_key", "model"])))
    for path, df in tables:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)


@pytest.fixture
def paths(tmp_path):
    return DataPaths(root=tmp_path)


def test_load_scene_lists_the_sorted_models_each_file_is_registered_in(paths):
    write_scene(paths, {"a": (1890.0, 1.0, "photo"), "b": (2010.0, 1.0, "photo"), "c": (1960.0, 1.0, "photo")},
                [("a", 2), ("a", 0), ("a", 2), ("b", 1)])
    files = load_scene(paths, SCENE).set_index("file_key")
    assert files.loc["a", "models"] == [0, 2] and files.loc["b", "models"] == [1] and files.loc["c", "models"] == []
    assert files["registered"].tolist() == [True, True, False]


def test_load_scene_without_a_poses_table_has_nothing_registered(paths):
    write_scene(paths, {"a": (1890.0, 1.0, "photo")}, poses=None)
    files = load_scene(paths, SCENE)
    assert files["models"].tolist() == [[]] and files["registered"].tolist() == [False]


def test_load_scene_keeps_files_without_a_date_as_undated(paths):
    write_scene(paths, {"a": (1890.0, 1.0, "photo")}, poses=[], undated=("b",))
    files = load_scene(paths, SCENE).set_index("file_key")
    assert files.loc["b", "era"] == "undated" and not files.loc["b", "photographic"]
    assert files.loc["a", "era"] == "pre-1900"


@pytest.mark.parametrize("medium, photographic", [("photo", True), ("postcard", True), ("unknown", True),
                                                  ("painting", False), ("print", False)])
def test_load_scene_counts_photos_postcards_and_unknown_media_as_photographic(paths, medium, photographic):
    write_scene(paths, {"a": (1890.0, 1.0, medium)}, poses=[])
    assert load_scene(paths, SCENE)["photographic"].tolist() == [photographic]


def test_load_scene_reads_only_the_metadata_columns_it_needs(paths):
    write_scene(paths, {"a": (1890.0, 1.0, "photo")}, poses=[])
    files = load_scene(paths, SCENE)
    assert "description" not in files and {"title", "width", "height", "license", "scene_id"} <= set(files)


# ----------------------------------------------------------------------------- era_counts
def test_era_counts_have_a_zero_filled_column_for_every_era_and_pre_1970():
    files = pd.DataFrame({"scene_id": [1], "file_key": ["a"], "era": ["1945-1969"]})
    counts = era_counts(files, ["scene_id"])
    assert list(counts.columns) == [*ERA_LABELS, "pre-1970"]
    assert counts.loc[1].tolist() == [0, 0, 1, 0, 0, 0, 1]


def test_era_counts_group_by_several_keys():
    files = pd.DataFrame({"scene_id": [1, 1, 1, 2], "model": [0, 0, 1, 0], "file_key": ["a", "b", "a", "c"],
                          "era": ["pre-1900", "2000+", "pre-1900", "undated"]})
    counts = era_counts(files, ["scene_id", "model"])
    assert counts.loc[(1, 0), "pre-1900"] == 1 and counts.loc[(1, 0), "2000+"] == 1
    assert counts.loc[(1, 1), "pre-1970"] == 1 and counts.loc[(2, 0), "undated"] == 1


def test_era_counts_do_not_count_undated_or_post_1970_files_as_old():
    files = pd.DataFrame({"scene_id": [1, 1, 1], "file_key": ["a", "b", "c"], "era": ["undated", "1970-1999", "2000+"]})
    assert era_counts(files, ["scene_id"]).loc[1, "pre-1970"] == 0


# ----------------------------------------------------------------------------- model_census / scene_summary
def files_frame(rows: list[tuple[str, str, bool, list[int]]]) -> pd.DataFrame:
    """(file_key, era, photographic, models) per file."""
    return pd.DataFrame({"scene_id": SCENE, "file_key": [r[0] for r in rows], "era": [r[1] for r in rows],
                         "photographic": [r[2] for r in rows], "models": [r[3] for r in rows],
                         "registered": [bool(r[3]) for r in rows]})


@pytest.fixture
def small_models(monkeypatch):
    monkeypatch.setattr(census, "MIN_MODEL_FILES", 3)


@pytest.fixture
def scene_files():
    """Model 0: 2 old + 1 modern photos and a painting; model 1: 1 old + 3 modern photos; model 2: a fragment
    of 2 files; plus unregistered files."""
    return files_frame([
        ("a", "pre-1900", True, [0]), ("b", "1900-1944", True, [0, 1]), ("c", "2000+", True, [0, 1]),
        ("p", "pre-1900", False, [0]),
        ("d", "2000+", True, [1]), ("e", "2000+", True, [1]),
        ("f", "pre-1900", True, [2]), ("g", "2000+", True, [2]),
        ("h", "1945-1969", True, []), ("i", "undated", False, []),
    ])


def test_model_census_counts_photographic_files_per_era_of_each_model(small_models, scene_files):
    counts = model_census(scene_files, "Dom").set_index("model")
    assert counts.loc[0, "pre-1970"] == 2 and counts.loc[0, "2000+"] == 1           # the painting is left out
    assert counts.loc[1, "pre-1970"] == 1 and counts.loc[1, "2000+"] == 3


def test_model_census_measures_model_size_over_all_files_and_drops_fragments(small_models, scene_files):
    counts = model_census(scene_files, "Dom").set_index("model")
    assert counts["model_files"].to_dict() == {0: 4, 1: 4}     # model 2 has 2 files < 3
    assert (counts["scene"] == "Dom").all() and (counts["scene_id"] == SCENE).all()


def test_model_census_uses_the_module_minimum_model_size(scene_files):
    assert census.MIN_MODEL_FILES == 50 and model_census(scene_files).empty


def test_model_census_without_registered_photos_is_empty():
    files = files_frame([("a", "pre-1900", True, []), ("p", "pre-1900", False, [0])])
    assert model_census(files).empty


def test_scene_summary_reports_headline_counts(small_models, scene_files):
    summary = scene_summary(scene_files, "Dom")
    assert (summary["scene_id"], summary["scene"], summary["files"], summary["photographic"]) == (SCENE, "Dom", 10, 8)
    assert summary["dated"] == 9 and summary["registered"] == 8


def test_scene_summary_counts_eras_for_all_photographic_and_posed_files(small_models, scene_files):
    summary = scene_summary(scene_files, "Dom")
    assert (summary["all_pre-1900"], summary["photo_pre-1900"], summary["posed_pre-1900"]) == (3, 2, 2)
    assert (summary["photo_1945-1969"], summary["posed_1945-1969"]) == (1, 0)
    assert (summary["photo_pre-1970"], summary["posed_pre-1970"]) == (4, 3)
    assert summary["all_undated"] == 1 and summary["photo_1970-1999"] == 0


def test_scene_summary_picks_the_model_with_most_old_photos_then_most_modern(small_models, scene_files):
    summary = scene_summary(scene_files, "Dom")
    assert (summary["best_model"], summary["best_model_pre-1970"], summary["best_model_2000+"]) == (0, 2, 1)


def test_scene_summary_breaks_ties_on_old_photos_by_modern_photos(small_models):
    files = files_frame([("a", "pre-1900", True, [0, 1]), ("b", "2000+", True, [1]), ("c", "2000+", True, [1]),
                         ("x", "undated", True, [0]), ("y", "undated", True, [0])])
    assert scene_summary(files)["best_model"] == 1


def test_scene_summary_without_a_large_enough_model_has_no_best_model(scene_files):
    summary = scene_summary(scene_files, "Dom")
    assert summary["best_model"] is None and summary["best_model_pre-1970"] == summary["best_model_2000+"] == 0


# ----------------------------------------------------------------------------- passes_gate
def summaries(best_old, best_new, photo_old, photo_new, best_model=0) -> pd.DataFrame:
    return pd.DataFrame({"best_model": [best_model], "best_model_pre-1970": [best_old], "best_model_2000+": [best_new],
                         "photo_pre-1970": [photo_old], "photo_2000+": [photo_new]})


@pytest.mark.parametrize("counts, posed, any_", [
    ((10, 10, 10, 10), True, True),                # exactly at both thresholds
    ((9, 10, 10, 10), False, True),
    ((10, 9, 10, 10), False, True),
    ((0, 0, 10, 9), False, False),
])
def test_passes_gate_needs_enough_old_and_modern_files_at_each_level(counts, posed, any_):
    gated = passes_gate(summaries(*counts))
    assert gated["gate_posed"].tolist() == [posed] and gated["gate_any"].tolist() == [any_]


def test_passes_gate_thresholds_are_parameters():
    gated = passes_gate(summaries(3, 4, 3, 4), n_old=3, n_modern=4)
    assert gated["gate_posed"].tolist() == gated["gate_any"].tolist() == [True]


def test_passes_gate_returns_a_copy_with_a_nullable_best_model():
    summary = summaries(0, 0, 0, 0, best_model=None)
    gated = passes_gate(summary)
    assert str(gated["best_model"].dtype) == "Int64" and pd.isna(gated.loc[0, "best_model"])
    assert "gate_posed" not in summary
