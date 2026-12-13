"""Unit tests of ``scripts/seva/export_nvs_samples.py``: fixed view sets of a scene exported as plain files.

Covered, one behaviour per test:

* ``easy_rows``: sets of 8 views around a random modern (2008 to the 2019 fire) anchor: views within a year of
  the anchor's date (even just before 2008), the 8 cameras nearest the anchor, shuffled; anchors with fewer than
  8 such views are skipped; post-fire and old views never anchor; reproducible from the generator;
* ``sparse_points``: the COLMAP points a view observes (its slice of the cache, looked up by point id) projected
  into the crop: pixel position and depth; points behind the camera or outside the crop (``size`` exclusive,
  0 inclusive) dropped; a camera away from the origin; a view without points;
* ``main``: ``easy:N`` = the first N of the audit's 12 draws, probe names = the probe's rows; per set
  ``view_j.png`` (``load_view``'s crop), ``sample.json`` (size; per view the file key, input flag for the first
  3, year, crop intrinsics, camera-to-world) and, with ``--sparse-cache``, ``sparse_j.npy``; an unknown set name
  refused.

``main`` runs on a real tiny view table (``tmp_path``) through the real dataset and ``load_view``. Runs in the
core environment (SEVA installed for the probe module; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_export_nvs_samples.py
"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("seva.model", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from tests.scripts.seva_stand_ins import write_dataset  # noqa: E402
from timemachine.data.dataset import DatedViewsDataset, load_view  # noqa: E402
from timemachine.data.sampling import SamplingConfig  # noqa: E402

script = load_script("seva/export_nvs_samples")


def line_scene(dates, positions=None) -> SimpleNamespace:
    """What ``easy_rows`` reads: per view a date and camera features (cameras on a line, 1 apart by default)."""
    positions = np.arange(len(dates), dtype=float) if positions is None else np.asarray(positions, dtype=float)
    feats = np.zeros((len(dates), 6))
    feats[:, 0] = positions
    return SimpleNamespace(dates=np.asarray(dates, dtype=float), camera_feats=feats)


# ----------------------------------------------------------------------------- easy_rows
def test_each_set_is_eight_neighbouring_cameras_of_one_modern_year():
    ds = line_scene([2012.0] * 20)
    for rows in script.easy_rows(ds, np.random.default_rng(0), 5):
        assert len(rows) == 8 and len(set(rows)) == 8
        assert max(rows) - min(rows) == 7                           # 8 nearest on a line: a contiguous run


def test_the_eight_views_are_shuffled():
    sets = script.easy_rows(line_scene([2012.0] * 20), np.random.default_rng(0), 6)
    assert any(list(rows) != sorted(rows) for rows in sets)


def test_the_sets_are_reproducible_from_the_generator():
    ds = line_scene([2012.0] * 20)
    first = script.easy_rows(ds, np.random.default_rng(4), 3)
    second = script.easy_rows(ds, np.random.default_rng(4), 3)
    assert all(np.array_equal(a, b) for a, b in zip(first, second))


def test_only_views_within_a_year_of_the_anchors_date_are_grouped():
    ds = line_scene([2012.0] * 10 + [2015.0] * 10, positions=list(range(10)) + list(range(10)))
    for rows in script.easy_rows(ds, np.random.default_rng(1), 6):
        assert len(set(ds.dates[rows])) == 1


def test_anchors_with_fewer_than_eight_same_year_views_are_skipped():
    ds = line_scene([2009.0] * 5 + [2016.0] * 9)
    for rows in script.easy_rows(ds, np.random.default_rng(2), 5):
        assert set(ds.dates[rows]) == {2016.0}


def test_views_just_before_2008_count_when_within_a_year_of_the_anchor():
    ds = line_scene([2008.3] * 4 + [2007.5] * 4)
    rows, = script.easy_rows(ds, np.random.default_rng(0), 1)
    assert sorted(rows) == list(range(8))


@pytest.mark.parametrize("not_an_anchor", [2019.5, 1900.0, 2007.0])
def test_post_fire_old_and_pre_2008_views_never_anchor(not_an_anchor):
    ds = line_scene([not_an_anchor] * 12 + [2012.0] * 8, positions=list(range(12)) + list(range(100, 108)))
    for rows in script.easy_rows(ds, np.random.default_rng(3), 4):
        assert sorted(rows) == list(range(12, 20))


def test_asking_for_no_set_returns_none():
    assert script.easy_rows(line_scene([2012.0] * 8), np.random.default_rng(0), 0) == []


# ----------------------------------------------------------------------------- sparse_points
F, C, SIZE = 10.0, 8.0, 16
K = np.array([[F, 0.0, C], [0.0, F, C], [0.0, 0.0, 1.0]])


def cache_for(points_per_view: list[list[int]], xyz: dict) -> dict:
    """COLMAP points per view-table row, as the audit's ``colmap_cache.npz`` stores them."""
    ids = sorted(xyz)
    starts = np.cumsum([0] + [len(p) for p in points_per_view])
    return {"view_starts": starts, "view_pid": np.concatenate([np.asarray(p, dtype=int) for p in points_per_view]),
            "p3d_ids": np.asarray(ids), "p3d_xyz": np.array([xyz[i] for i in ids], dtype=float)}


def test_a_point_on_the_optical_axis_lands_on_the_principal_point_at_its_depth():
    cache = cache_for([[7]], {7: [0.0, 0.0, 5.0]})
    np.testing.assert_allclose(script.sparse_points(cache, 0, np.eye(4), K, SIZE), [[C, C, 5.0]])


def test_off_axis_points_are_projected_with_the_intrinsics():
    cache = cache_for([[1, 2]], {1: [1.0, 0.0, 2.0], 2: [0.0, -0.4, 1.0]})
    np.testing.assert_allclose(script.sparse_points(cache, 0, np.eye(4), K, SIZE),
                               [[C + F * 0.5, C, 2.0], [C, C - F * 0.4, 1.0]])


def test_only_the_rows_own_points_are_used_and_found_by_id():
    xyz = {3: [0.0, 0.0, 1.0], 50: [0.0, 0.0, 2.0], 900: [0.0, 0.0, 3.0]}
    cache = cache_for([[3], [900, 50], [3]], xyz)
    np.testing.assert_allclose(script.sparse_points(cache, 1, np.eye(4), K, SIZE)[:, 2], [3.0, 2.0])


def test_points_behind_the_camera_are_dropped():
    cache = cache_for([[1, 2]], {1: [0.0, 0.0, -2.0], 2: [0.0, 0.0, 2.0]})
    np.testing.assert_allclose(script.sparse_points(cache, 0, np.eye(4), K, SIZE), [[C, C, 2.0]])


def test_points_outside_the_crop_are_dropped_with_the_far_edges_exclusive():
    # u = C + F * x / z: x / z = -0.8 -> u = 0 (kept); 0.8 -> u = 16 = size (dropped); 0.79 -> u = 15.9 (kept)
    xyz = {1: [-0.8, 0.0, 1.0], 2: [0.8, 0.0, 1.0], 3: [0.79, 0.0, 1.0], 4: [0.0, 0.8, 1.0], 5: [0.0, -0.9, 1.0]}
    points = script.sparse_points(cache_for([[1, 2, 3, 4, 5]], xyz), 0, np.eye(4), K, SIZE)
    np.testing.assert_allclose(points[:, 0], [0.0, 15.9], atol=1e-5)


def test_points_are_seen_from_the_views_camera_pose():
    c2w = np.eye(4)
    c2w[:3, 3] = [2.0, 0.0, -5.0]                          # camera moved: the world origin is 5 ahead, 2 to the left
    points = script.sparse_points(cache_for([[1]], {1: [0.0, 0.0, 0.0]}), 0, c2w, K, SIZE)
    np.testing.assert_allclose(points, [[C - F * 2 / 5, C, 5.0]])


def test_a_view_without_points_gives_an_empty_float32_table():
    cache = cache_for([[1], [], [1]], {1: [0.0, 0.0, 1.0]})
    points = script.sparse_points(cache, 1, np.eye(4), K, SIZE)
    assert points.shape == (0, 3) and points.dtype == np.float32


def test_the_table_is_float32_with_u_v_and_depth_columns():
    points = script.sparse_points(cache_for([[1]], {1: [0.2, 0.1, 4.0]}), 0, np.eye(4), K, SIZE)
    assert points.dtype == np.float32 and points.shape == (1, 3)


# ----------------------------------------------------------------------------- main
DATES = [2012.0] * 24 + [1890.0] * 8
PROBE = {"name": "fire", "target_range": [1880, 1900], "input_range": [2000, 2020], "render_years": [1890, 2015],
         "file_keys": ["1_0.jpg", "1_1.jpg", "1_2.jpg"] + [f"1_{i}.jpg" for i in range(24, 29)]}


@pytest.fixture
def scene(tmp_path) -> SimpleNamespace:
    folder = write_dataset(tmp_path / "25512_model0", DATES)
    probes = tmp_path / "probes.json"
    probes.write_text(json.dumps([PROBE]))
    views = pd.read_parquet(folder / "views.parquet")
    ds = DatedViewsDataset(views, SamplingConfig(n_inputs=3, n_targets=5, max_neighbors=24), resolution=SIZE)
    return SimpleNamespace(folder=folder, probes=probes, views=views, ds=ds, out=tmp_path / "samples")


def write_cache(path, ds) -> None:
    """One COLMAP point 3 units in front of every view's camera, plus one behind it."""
    xyz, view_pid = [], []
    for r, c2w in enumerate(ds.c2ws):
        xyz += [c2w[:3, 3] + 3 * c2w[:3, 2], c2w[:3, 3] - 3 * c2w[:3, 2]]
        view_pid += [2 * r, 2 * r + 1]
    np.savez(path, view_starts=np.arange(0, 2 * len(ds.c2ws) + 1, 2), view_pid=np.array(view_pid),
             p3d_ids=np.arange(len(xyz)), p3d_xyz=np.array(xyz))


def run_main(monkeypatch, scene, *sets, extra=()):
    monkeypatch.setattr(sys, "argv", ["export_nvs_samples.py", "--dataset", str(scene.folder), "--sets", *sets,
                                      "--probes", str(scene.probes), "--size", str(SIZE), "--out", str(scene.out),
                                      *map(str, extra)])
    script.main()


def meta(scene, name) -> dict:
    return json.loads((scene.out / name / "sample.json").read_text())


def test_easy_sets_are_the_first_n_of_the_audits_twelve_draws(monkeypatch, scene):
    run_main(monkeypatch, scene, "easy:2")
    draws = script.easy_rows(scene.ds, np.random.default_rng(0), 12)
    for i in range(2):
        assert [v["file_key"] for v in meta(scene, f"easy{i}")["views"]] == list(scene.views.file_key[draws[i]])
    assert sorted(p.name for p in scene.out.iterdir()) == ["easy0", "easy1"]


def test_a_probe_name_exports_the_probes_views_inputs_first(monkeypatch, scene):
    run_main(monkeypatch, scene, "fire")
    views = meta(scene, "fire")["views"]
    assert [v["file_key"] for v in views] == PROBE["file_keys"]
    assert [v["is_input"] for v in views] == [True] * 3 + [False] * 5


def test_each_view_is_saved_as_load_views_crop(monkeypatch, scene):
    run_main(monkeypatch, scene, "fire")
    row = scene.views.iloc[24]
    image, _ = load_view(row, SIZE)
    expected = ((image.permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
    np.testing.assert_array_equal(np.asarray(Image.open(scene.out / "fire" / "view_3.png")), expected)


def test_the_sample_records_the_size_years_intrinsics_and_cameras(monkeypatch, scene):
    run_main(monkeypatch, scene, "fire")
    sample = meta(scene, "fire")
    assert sample["size"] == SIZE
    view = sample["views"][4]                                       # row 25
    assert view["year"] == 1890.0
    np.testing.assert_allclose(view["K"], load_view(scene.views.iloc[25], SIZE)[1])
    np.testing.assert_allclose(view["c2w"], scene.ds.c2ws[25])


def test_without_a_sparse_cache_no_point_files_are_written(monkeypatch, scene):
    run_main(monkeypatch, scene, "fire")
    assert sorted(p.name for p in (scene.out / "fire").iterdir()) == ["sample.json"] + [f"view_{j}.png"
                                                                                         for j in range(8)]


def test_with_a_sparse_cache_each_view_gets_its_visible_points(monkeypatch, scene, tmp_path):
    write_cache(tmp_path / "cache.npz", scene.ds)
    run_main(monkeypatch, scene, "fire", extra=("--sparse-cache", tmp_path / "cache.npz"))
    cache = np.load(tmp_path / "cache.npz")
    for j, r in enumerate(int(k.split("_")[1].split(".")[0]) for k in PROBE["file_keys"]):
        K_crop = np.asarray(load_view(scene.views.iloc[r], SIZE)[1])
        expected = script.sparse_points(cache, r, scene.ds.c2ws[r], K_crop, SIZE)
        np.testing.assert_array_equal(np.load(scene.out / "fire" / f"sparse_{j}.npy"), expected)
        assert expected.shape == (1, 3) and expected[0, 2] == pytest.approx(3.0)   # the point behind is dropped


def test_several_sets_are_exported_in_one_call_and_summarised(monkeypatch, scene, tmp_path, capsys):
    write_cache(tmp_path / "cache.npz", scene.ds)
    run_main(monkeypatch, scene, "easy:1", "fire", extra=("--sparse-cache", tmp_path / "cache.npz"))
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["easy0: years [2012, 2012, 2012, 2012, 2012, 2012, 2012, 2012], sparse points per view "
                     "[1, 1, 1, 1, 1, 1, 1, 1]",
                     "fire: years [2012, 2012, 2012, 1890, 1890, 1890, 1890, 1890], sparse points per view "
                     "[1, 1, 1, 1, 1, 1, 1, 1]"]


def test_an_unknown_set_name_is_refused(monkeypatch, scene):
    with pytest.raises(KeyError, match="dawn"):
        run_main(monkeypatch, scene, "dawn")
