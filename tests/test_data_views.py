"""Unit tests for ``timemachine.data.views``: the view table of posed, dated, photographic images of a scene.

Each test writes the few per-scene Parquet tables a function reads (poses, dates, image metadata, the scene
table and the MegaScenes image index) into a ``DataPaths`` rooted at ``tmp_path``. Covered (beyond the
cases in ``tests/test_data.py`` and ``tests/test_audit_fixes.py``):

* ``build_view_table``: one model only, duplicate entries of a file kept once, the date width / confidence /
  missing-date filters, the medium filter with and without unknown media, files without a title,
  renamed camera columns, era and pose source, output columns; poses tables from before the distortion
  columns rejected;
* ``unposed_candidates``: old, dated, photographic files that the model did not register, with their index
  path, scene id and the same date filters;
* ``registered_to_views``: pinhole intrinsics from the focal and the cached image size, row alignment
  regardless of the input index, optional extra columns;
* ``confident_registrations`` and ``likely_stereo_cards``: thresholds and their boundaries.

Runs in the core environment (``.venv``: pandas, pyarrow).
"""
import numpy as np
import pandas as pd
import pytest

from timemachine.config import DataPaths
from timemachine.data.views import (
    VIEW_COLUMNS, build_view_table, confident_registrations, likely_stereo_cards, registered_to_views,
    unposed_candidates,
)
from timemachine.megascenes.poses import POSE_COLUMNS

SCENE = 7
SCENE_NAME = "Notre-Dame de Paris"


# ----------------------------------------------------------------------------- scene tables
def pose_row(file_key: str, model: int = 0, image_id: int = 1, **overrides) -> dict:
    row = {"scene_id": SCENE, "model": model, "image_id": image_id, "path": f"commons/S/0/pictures/{file_key}",
           "subcat": "S", "file_key": file_key, "camera_model": "SIMPLE_RADIAL", "width": 800, "height": 600,
           "fx": 700.0, "fy": 700.0, "cx": 400.0, "cy": 300.0, "k1": -0.01, "k2": 0.0,
           "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx": 0.0, "ty": 0.0, "tz": float(image_id)}
    row.update(overrides)
    return row


def date_row(file_key: str, lo: float | None = 1890.0, width: float = 1.0, confidence: float = 0.85,
             medium: str = "photo") -> dict:
    return {"scene_id": SCENE, "file_key": file_key, "date_lo": lo, "date_hi": None if lo is None else lo + width,
            "date_mid": None if lo is None else lo + width / 2, "date_width": None if lo is None else width,
            "date_confidence": confidence, "medium": medium, "color_hint": "bw"}


def write_tables(paths: DataPaths, poses: list[dict] | None, dates: list[dict], titles: dict[str, str]) -> None:
    for path, rows in ((paths.poses_table(SCENE), poses), (paths.dates_table(SCENE), dates)):
        if rows is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_parquet(path)
    meta = pd.DataFrame({"scene_id": SCENE, "file_key": list(titles), "title": list(titles.values()),
                         "width": 800, "height": 600, "license": "CC0"})
    paths.image_metadata_table(SCENE).parent.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(paths.image_metadata_table(SCENE))


@pytest.fixture
def paths(tmp_path):
    return DataPaths(root=tmp_path)


# ----------------------------------------------------------------------------- build_view_table
def test_build_view_table_returns_the_view_columns_with_renamed_camera_size(paths):
    write_tables(paths, [pose_row("a.jpg")], [date_row("a.jpg")], {"a.jpg": "File a"})
    views = build_view_table(paths, SCENE, 0)
    assert list(views.columns) == VIEW_COLUMNS
    row = views.iloc[0]
    assert (row["camera_width"], row["camera_height"], row["title"]) == (800, 600, "File a")
    assert row["pose_source"] == "megascenes_colmap" and row["era"] == "pre-1900"


def test_build_view_table_keeps_only_the_requested_model(paths):
    write_tables(paths, [pose_row("a.jpg", model=0), pose_row("b.jpg", model=1)],
                 [date_row("a.jpg"), date_row("b.jpg")], {})
    assert build_view_table(paths, SCENE, 1)["file_key"].tolist() == ["b.jpg"]


def test_build_view_table_keeps_the_first_entry_of_a_file_registered_twice(paths):
    write_tables(paths, [pose_row("a.jpg", image_id=1), pose_row("a.jpg", image_id=2)], [date_row("a.jpg")], {})
    views = build_view_table(paths, SCENE, 0)
    assert len(views) == 1 and views.loc[0, "tz"] == 1.0


@pytest.mark.parametrize("date, kept", [
    (dict(width=30.0), True),
    (dict(width=30.5), False),
    (dict(confidence=0.3), True),
    (dict(confidence=0.29), False),
    (dict(lo=None), False),
], ids=["width at limit", "too wide", "confidence at limit", "too unsure", "undated"])
def test_build_view_table_keeps_tight_confident_dates_only(paths, date, kept):
    write_tables(paths, [pose_row("a.jpg")], [date_row("a.jpg", **date)], {})
    assert len(build_view_table(paths, SCENE, 0)) == int(kept)


def test_build_view_table_date_limits_are_parameters(paths):
    write_tables(paths, [pose_row("a.jpg")], [date_row("a.jpg", width=50.0, confidence=0.2)], {})
    assert len(build_view_table(paths, SCENE, 0, max_date_width=60.0, min_date_confidence=0.1)) == 1


@pytest.mark.parametrize("include_unknown, expected", [(True, ["photo", "postcard", "unknown"]),
                                                       (False, ["photo", "postcard"])])
def test_build_view_table_keeps_photographic_media_and_optionally_unknown_ones(paths, include_unknown, expected):
    media = {"a.jpg": "photo", "b.jpg": "postcard", "c.jpg": "unknown", "d.jpg": "painting", "e.jpg": "print"}
    write_tables(paths, [pose_row(k, image_id=i) for i, k in enumerate(media)],
                 [date_row(k, medium=m) for k, m in media.items()], {})
    views = build_view_table(paths, SCENE, 0, include_unknown_medium=include_unknown)
    assert sorted(views["medium"]) == expected


def test_build_view_table_drops_registered_files_without_a_date_row_and_keeps_files_without_a_title(paths):
    write_tables(paths, [pose_row("a.jpg", image_id=1), pose_row("b.jpg", image_id=2)], [date_row("a.jpg")], {})
    views = build_view_table(paths, SCENE, 0)
    assert views["file_key"].tolist() == ["a.jpg"] and pd.isna(views.loc[0, "title"])


def test_build_view_table_accepts_a_dates_table_without_scene_id(paths):
    dates = [{k: v for k, v in date_row("a.jpg").items() if k != "scene_id"}]
    write_tables(paths, [pose_row("a.jpg")], dates, {})
    assert build_view_table(paths, SCENE, 0)["scene_id"].tolist() == [SCENE]


def test_build_view_table_rejects_a_poses_table_without_distortion_columns(paths):
    old = [{k: v for k, v in pose_row("a.jpg").items() if k not in ("k1", "k2")}]
    write_tables(paths, old, [date_row("a.jpg")], {})
    with pytest.raises(ValueError, match="predates lens-distortion columns"):
        build_view_table(paths, SCENE, 0)


# ----------------------------------------------------------------------------- unposed_candidates
@pytest.fixture
def candidates_scene(paths):
    """Five dated files: ``old`` (unregistered), ``posed`` (in model 0), ``other`` (only in model 1),
    ``modern`` (too recent) and ``vague`` (too wide); plus an undated painting. One file is in the index
    under two paths, and another scene's file shares a name."""
    dates = [date_row("old.jpg", 1880.0), date_row("posed.jpg", 1885.0), date_row("other.jpg", 1890.0),
             date_row("modern.jpg", 2010.0), date_row("vague.jpg", 1850.0, width=60.0),
             date_row("painting.jpg", 1880.0, medium="painting"), date_row("unsure.jpg", 1880.0, confidence=0.1)]
    poses = [pose_row("posed.jpg", model=0), pose_row("other.jpg", model=1)]
    titles = {d["file_key"]: d["file_key"] for d in dates}
    write_tables(paths, poses, dates, titles)
    pd.DataFrame({"scene_id": [SCENE, 8], "scene": [SCENE_NAME, "Elsewhere"]}).to_parquet(paths.scene_table)
    index = pd.DataFrame({
        "cat": [SCENE_NAME] * 6 + ["Elsewhere"],
        "image": [f"commons/S/0/pictures/{k}" for k in ("old.jpg", "posed.jpg", "other.jpg", "modern.jpg",
                                                        "vague.jpg")] + ["commons/T/0/pictures/old.jpg",
                                                                         "commons/E/0/pictures/x.jpg"],
        "image_name": ["old.jpg", "posed.jpg", "other.jpg", "modern.jpg", "vague.jpg", "old.jpg", "x.jpg"],
    })
    paths.images_index.parent.mkdir(parents=True, exist_ok=True)
    index.to_parquet(paths.images_index)
    return paths


def test_unposed_candidates_are_old_dated_photos_the_model_did_not_register(candidates_scene):
    found = unposed_candidates(candidates_scene, SCENE, model=0, before=1945.0)
    assert sorted(found["file_key"]) == ["old.jpg", "other.jpg"]


def test_unposed_candidates_come_with_their_index_path_and_scene_id(candidates_scene):
    found = unposed_candidates(candidates_scene, SCENE, model=0, before=1945.0).set_index("file_key")
    assert found.loc["other.jpg", "path"] == "commons/S/0/pictures/other.jpg"
    assert found.loc["old.jpg", "path"] == "commons/S/0/pictures/old.jpg"       # first of its two paths
    assert (found["scene_id"] == SCENE).all()


def test_unposed_candidates_depend_on_the_model_asked_about(candidates_scene):
    found = unposed_candidates(candidates_scene, SCENE, model=1, before=1945.0)
    assert sorted(found["file_key"]) == ["old.jpg", "posed.jpg"]


def test_unposed_candidates_use_the_before_year_and_the_date_filters(candidates_scene):
    assert unposed_candidates(candidates_scene, SCENE, model=0, before=1885.0)["file_key"].tolist() == ["old.jpg"]
    loose = unposed_candidates(candidates_scene, SCENE, model=0, before=1945.0, max_date_width=100.0,
                               min_date_confidence=0.0)
    assert sorted(loose["file_key"]) == ["old.jpg", "other.jpg", "vague.jpg"]   # unsure.jpg has no index path


# ----------------------------------------------------------------------------- registered_to_views
def queries_and_poses(index=None):
    queries = pd.DataFrame({
        "scene_id": [SCENE, SCENE], "file_key": ["a.jpg", "b.jpg"], "path": ["p/a", "p/b"], "title": ["a", "b"],
        "date_lo": [1890.0, 1960.0], "date_hi": [1891.0, 1961.0], "date_mid": [1890.5, 1960.5],
        "date_width": [1.0, 1.0], "date_confidence": [0.85, 0.85], "medium": ["photo", "photo"],
        "color_hint": ["bw", "bw"], "image_path": ["x", "y"], "image_width": [800, 600], "image_height": [600, 400],
    }, index=index)
    poses = pd.DataFrame({"qw": [1.0, 0.0], "qx": [0.0, 1.0], "qy": [0.0, 0.0], "qz": [0.0, 0.0],
                          "tx": [1.0, 2.0], "ty": [3.0, 4.0], "tz": [5.0, 6.0], "focal": [700.0, 650.0],
                          "rot_spread_deg": [2.0, 3.0], "center_spread": [0.02, 0.03], "n_batches": [3, 2]},
                         index=[10, 11])
    return queries, poses


def test_registered_to_views_builds_centred_pinhole_cameras_from_the_cached_image(paths):
    views = registered_to_views(*queries_and_poses(), model=2)
    assert views["fx"].tolist() == views["fy"].tolist() == [700.0, 650.0]
    assert views["cx"].tolist() == [400.0, 300.0] and views["cy"].tolist() == [300.0, 200.0]
    assert views["camera_width"].tolist() == [800, 600] and views["camera_height"].tolist() == [600, 400]
    assert (views["k1"] == 0.0).all() and (views["k2"] == 0.0).all() and (views["model"] == 2).all()


def test_registered_to_views_aligns_poses_by_row_whatever_the_indexes(paths):
    views = registered_to_views(*queries_and_poses(index=[5, 3]), model=0)
    assert views["file_key"].tolist() == ["a.jpg", "b.jpg"] and views["tx"].tolist() == [1.0, 2.0]
    assert list(views.index) == [0, 1]


def test_registered_to_views_assigns_eras_and_the_vggt_pose_source(paths):
    views = registered_to_views(*queries_and_poses(), model=0)
    assert views["era"].tolist() == ["pre-1900", "1945-1969"] and (views["pose_source"] == "vggt_omega").all()


def test_registered_to_views_keeps_the_image_and_confidence_columns_after_the_view_columns(paths):
    views = registered_to_views(*queries_and_poses(), model=0)
    assert list(views.columns) == VIEW_COLUMNS + ["image_path", "image_width", "image_height", "rot_spread_deg",
                                                  "center_spread", "n_batches"]


# ----------------------------------------------------------------------------- confident_registrations
def registrations(**columns) -> pd.DataFrame:
    base = {"file_key": ["a"], "qw": [1.0], "n_batches": [2], "rot_spread_deg": [10.0], "center_spread": [0.1]}
    base.update({k: [v] for k, v in columns.items()})
    return pd.DataFrame(base)


@pytest.mark.parametrize("columns, kept", [
    ({}, True),                                  # every threshold met exactly
    ({"n_batches": 1}, False),
    ({"rot_spread_deg": 10.01}, False),
    ({"center_spread": 0.11}, False),
    ({"qw": float("nan")}, False),
])
def test_confident_registrations_keep_views_consistent_across_batches(columns, kept):
    assert len(confident_registrations(registrations(**columns))) == int(kept)


def test_confident_registrations_thresholds_are_parameters():
    views = registrations(n_batches=1, rot_spread_deg=20.0, center_spread=0.5)
    assert len(confident_registrations(views, max_rot_spread=25.0, max_center_spread=0.5, min_batches=1)) == 1


# ----------------------------------------------------------------------------- likely_stereo_cards
@pytest.mark.parametrize("width, height, date_mid, title, stereo", [
    (1900, 1000, 1890.0, "card", True),            # ratio 1.9: lower bound
    (2100, 1000, 1890.0, "card", True),            # ratio 2.1: upper bound
    (2110, 1000, 1890.0, "card", False),
    (2000, 1000, 1930.0, "card", False),           # not old enough (before is exclusive)
    (1000, 1000, 2015.0, "Vue stéréoscopique", True),
    (1000, 1000, 2015.0, "STEREO view", True),
    (1000, 1000, 1890.0, None, False),             # no title
])
def test_likely_stereo_cards_by_shape_of_old_views_or_by_title(width, height, date_mid, title, stereo):
    views = pd.DataFrame({"image_width": [width], "image_height": [height], "date_mid": [date_mid], "title": [title]})
    assert likely_stereo_cards(views).tolist() == [stereo]


def test_likely_stereo_cards_cutoff_year_and_aspect_range_are_parameters():
    views = pd.DataFrame({"image_width": [1500], "image_height": [1000], "date_mid": [1950.0], "title": ["x"]})
    assert likely_stereo_cards(views, before=1960.0, aspect=(1.4, 1.6)).tolist() == [True]
    assert likely_stereo_cards(views).tolist() == [False]
