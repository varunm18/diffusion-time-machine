"""Unit tests for ``scripts/mvgen/build_scene.py``, the dataset-folder builder of any MegaScenes scene.

Covered, on small synthetic inputs (nothing is downloaded, nothing of ``data/`` is read):

* the stable choice of views (``stable_rank``, ``select_views``): every view before 2000, at most
  ``max_modern`` later ones, the same ones whatever the table order, in table order;
* the ``points3D.bin`` parser (``parse_points3d``): ids sorted, observations at unaligned byte offsets,
  damaged files refused;
* the sparse points of the table's views (``sparse_points``): one entry per (view, point), files
  registered twice, images and points outside the table left out;
* the census look-up (``best_model``) and its errors;
* ``build`` with the view table, the download and the bucket faked: the folder's files, the bucket
  URL, the scene box of every registered camera, the period edges, the summary, and the refusal to
  renumber an existing table's rows;
* ``main``: one folder per scene, scenes already built skipped, a failing scene not stopping the others.

The script runs in our own environment (``.venv``); it imports nothing of MVGenMaster, so these tests
run there and in MVGenMaster's environment alike.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.helpers import load_script
from tests.test_mvgen_dataset_build import camera, on_circle, picture
from timemachine.data.cameras import c2w_to_colmap

script = load_script("mvgen/build_scene")


# ----------------------------------------------------------------------------- helpers
def points3d_bytes(points: list[tuple[int, tuple[float, float, float], list[int]]]) -> bytes:
    """A COLMAP ``points3D.bin`` of (point id, position, image id of each observation).

    Unlike ``tests/test_mvgen_dataset_build.write_points3d_bin`` the observing images are chosen; each
    observation's keypoint index is 7. Headers are 51 bytes, so the tracks start at unaligned offsets.
    """
    out = struct.pack("<Q", len(points))
    for point_id, xyz, images in points:
        out += struct.pack("<Q3d3BdQ", point_id, *xyz, 10, 20, 30, 0.5, len(images))
        out += b"".join(struct.pack("<II", image, 7) for image in images)
    return out


def table(dates: list[float], keys: list[str] | None = None) -> pd.DataFrame:
    keys = keys or [f"view{i}.jpg" for i in range(len(dates))]
    return pd.DataFrame({"file_key": keys, "date_mid": dates})


# ----------------------------------------------------------------------------- stable_rank, select_views
def test_stable_rank_is_the_first_eight_bytes_of_the_sha1_of_the_key():
    expected = int.from_bytes(hashlib.sha1("Cathédrale.jpg".encode()).digest()[:8], "little")
    assert script.stable_rank(pd.Series(["Cathédrale.jpg"])).tolist() == [expected]


def test_stable_rank_of_a_key_does_not_depend_on_the_other_keys():
    alone = script.stable_rank(pd.Series(["b.jpg"]))[0]
    among = script.stable_rank(pd.Series(["a.jpg", "c.jpg", "b.jpg"]))
    assert among[2] == alone and len(set(among.tolist())) == 3


def test_select_views_keeps_every_view_dated_before_2000():
    views = table([1850.0, 1999.99, 2000.0, 2010.0, 1920.0])
    chosen = script.select_views(views, max_modern=0)
    assert chosen["file_key"].tolist() == ["view0.jpg", "view1.jpg", "view4.jpg"]


def test_select_views_keeps_every_modern_view_when_there_are_no_more_than_the_cap():
    views = table([1900.0, 2001.0, 2015.0])
    assert script.select_views(views, max_modern=2)["file_key"].tolist() == ["view0.jpg", "view1.jpg", "view2.jpg"]


def test_select_views_keeps_the_modern_views_of_lowest_stable_rank_in_table_order():
    keys = [f"modern{i}.jpg" for i in range(6)]
    views = table([1900.0] + [2010.0] * 6, ["old.jpg"] + keys)
    ranks = script.stable_rank(pd.Series(keys))
    lowest = {keys[i] for i in np.argsort(ranks)[:2]}
    chosen = script.select_views(views, max_modern=2)
    assert chosen["file_key"].tolist() == ["old.jpg"] + [k for k in keys if k in lowest]
    assert chosen.index.tolist() == [0, 1, 2]                       # numbered from 0 again


def test_select_views_chooses_the_same_views_whatever_the_order_of_the_table():
    views = table([2005.0 + i for i in range(8)] + [1890.0], [f"k{i}.jpg" for i in range(9)])
    forward = set(script.select_views(views, 3)["file_key"])
    backward = set(script.select_views(views.iloc[::-1].reset_index(drop=True), 3)["file_key"])
    assert forward == backward and len(forward) == 4                 # three modern views and the old one


# ----------------------------------------------------------------------------- parse_points3d
def test_parse_points3d_sorts_the_points_by_id_and_keeps_their_positions():
    buf = points3d_bytes([(30, (3.0, 3.0, 3.0), [1]), (10, (1.0, 1.0, 1.0), [2, 3]), (20, (2.0, 2.0, 2.0), [])])
    ids, xyz, _, _ = script.parse_points3d(buf)
    assert ids.tolist() == [10, 20, 30]
    np.testing.assert_array_equal(xyz, [[1.0] * 3, [2.0] * 3, [3.0] * 3])


def test_parse_points3d_gives_each_observation_its_point_in_sorted_order_and_its_image():
    buf = points3d_bytes([(30, (0.0, 0.0, 0.0), [5, 70000]), (10, (0.0, 0.0, 0.0), [2**32 - 1]),
                          (20, (0.0, 0.0, 0.0), [1, 2, 3])])
    _, _, point_index, image_id = script.parse_points3d(buf)
    # file order of the observations; point 30 is the third point once sorted, 10 the first, 20 the second
    assert point_index.tolist() == [2, 2, 0, 1, 1, 1]
    assert image_id.tolist() == [5, 70000, 2**32 - 1, 1, 2, 3]       # read correctly at every byte offset


def test_parse_points3d_of_a_model_without_points_is_empty():
    ids, xyz, point_index, image_id = script.parse_points3d(points3d_bytes([]))
    assert ids.shape == (0,) and xyz.shape == (0, 3) and point_index.shape == (0,) and image_id.shape == (0,)


def test_parse_points3d_refuses_bytes_after_the_last_point():
    with pytest.raises(ValueError, match="not at the end"):
        script.parse_points3d(points3d_bytes([(1, (0.0, 0.0, 0.0), [4])]) + b"\x00")


def test_parse_points3d_refuses_a_file_cut_inside_a_track():
    with pytest.raises(ValueError, match="not at the end"):
        script.parse_points3d(points3d_bytes([(1, (0.0, 0.0, 0.0), [4, 5])])[:-4])


# ----------------------------------------------------------------------------- sparse_points
@pytest.fixture
def model_points():
    """Three views (``b.jpg`` registered twice, as images 2 and 5) and an image (9) of a file not in the table."""
    views = pd.DataFrame({"file_key": ["a.jpg", "b.jpg", "c.jpg"],
                          "path": ["commons/A/a.jpg", "commons/B/b.jpg", "commons/C/c.jpg"]})
    poses = pd.DataFrame({"image_id": [1, 2, 5, 9, 3], "file_key": ["a.jpg", "b.jpg", "b.jpg", "other.jpg", "c.jpg"]})
    buf = points3d_bytes([
        (40, (4.0, 0.0, 0.0), [2, 5, 1]),       # b twice (one entry), and a
        (10, (1.0, 0.0, 0.0), [9]),             # only the image outside the table: left out
        (20, (2.0, 0.0, 0.0), [1, 1]),          # a twice
        (30, (3.0, 0.0, 0.0), [5]),             # b's second registration
    ])
    return buf, views, poses


def test_sparse_points_keeps_only_points_a_view_of_the_table_observes(model_points):
    points = script.sparse_points(*model_points)
    assert points["p3d_ids"].tolist() == [20, 30, 40]
    np.testing.assert_array_equal(points["p3d_xyz"][:, 0], [2.0, 3.0, 4.0])


def test_sparse_points_lists_each_views_points_once_by_row(model_points):
    points = script.sparse_points(*model_points)
    starts, pid = points["view_starts"], points["view_pid"]
    per_view = [pid[starts[i]:starts[i + 1]].tolist() for i in range(3)]
    assert per_view == [[20, 40], [30, 40], []]       # c observes nothing; b's two registrations count together
    assert starts.dtype == np.int64 and pid.dtype == np.int64


def test_sparse_points_names_the_views_by_their_path(model_points):
    assert script.sparse_points(*model_points)["view_names"].tolist() == ["commons/A/a.jpg", "commons/B/b.jpg",
                                                                          "commons/C/c.jpg"]


# ----------------------------------------------------------------------------- best_model
def test_best_model_reads_the_census(tmp_path, monkeypatch):
    census = tmp_path / "census.csv"
    pd.DataFrame({"scene_id": [209, 7], "best_model": [3, np.nan]}).to_csv(census, index=False)
    monkeypatch.setattr(script, "CENSUS", census)
    assert script.best_model(209) == 3 and isinstance(script.best_model(209), int)


@pytest.mark.parametrize("scene_id", [7, 12345])
def test_best_model_refuses_a_scene_without_one_and_asks_for_model(scene_id, tmp_path, monkeypatch):
    census = tmp_path / "census.csv"
    pd.DataFrame({"scene_id": [209, 7], "best_model": [3, np.nan]}).to_csv(census, index=False)
    monkeypatch.setattr(script, "CENSUS", census)
    with pytest.raises(ValueError, match="pass --model"):
        script.best_model(scene_id)


# ----------------------------------------------------------------------------- build
N_VIEWS = 6
DATES = [1880.5, 1925.5, 2005.5, 2010.5, 2015.5, 2020.5]


@pytest.fixture
def fake_scene(tmp_path, monkeypatch) -> SimpleNamespace:
    """A model of six posed, dated views on a circle (two old, four modern; view 1 a stereo card by its title)
    plus a far camera that is registered but not in the view table, and a camera of another model.
    The view table, the download (which fails for view 4), the bucket and the HTTP request are faked."""
    images = tmp_path / "pictures"
    images.mkdir()
    records, poses = [], []
    for i, date in enumerate(DATES):
        yaw, centre = on_circle(i, n_places=N_VIEWS)
        qvec, tvec = c2w_to_colmap(camera(yaw, centre=centre))
        picture(i).convert("RGB").save(images / f"view{i}.jpg")
        records.append({"scene_id": 209, "model": 0, "file_key": f"view{i}.jpg", "path": f"commons/S/view{i}.jpg",
                        "title": "Stereo card" if i == 1 else f"View {i}", "date_lo": date - 0.001,
                        "date_hi": date + 0.001, "date_mid": date, "k1": 0.0, "k2": 0.0,
                        **dict(zip(("qw", "qx", "qy", "qz"), qvec)), **dict(zip(("tx", "ty", "tz"), tvec))})
        poses.append({"model": 0, "image_id": i + 1, "file_key": f"view{i}.jpg", **records[-1]})
    far = c2w_to_colmap(camera(centre=(30.0, 0.0, 0.0)))
    other = c2w_to_colmap(camera(centre=(-500.0, 0.0, 0.0)))
    for model, image_id, (qvec, tvec) in ((0, 99, far), (1, 1, other)):
        poses.append({"model": model, "image_id": image_id, "file_key": "elsewhere.jpg",
                      **dict(zip(("qw", "qx", "qy", "qz"), qvec)), **dict(zip(("tx", "ty", "tz"), tvec))})
    poses_path = tmp_path / "poses.parquet"
    pd.DataFrame(poses).to_parquet(poses_path, index=False)
    full = pd.DataFrame(records)
    # every view sees the points 1-3; views 0 and 2 also see 4; the far camera sees 5
    tracks = {1: [1, 2, 3, 4, 5, 6], 2: [1, 2, 3, 4, 5, 6], 3: [1, 2, 3, 4, 5, 6], 4: [1, 3], 5: [99]}
    content = points3d_bytes([(pid, (float(pid), 0.0, 0.0), ids) for pid, ids in tracks.items()])
    seen = SimpleNamespace(downloads=[], requests=[])

    class FakePaths:
        def __init__(self, root: Path | None = None):
            self.root = root

        def poses_table(self, scene_id: int) -> Path:
            assert scene_id == 209
            return poses_path

    def fake_download(bucket, paths, views, max_side, workers):
        seen.downloads.append(dict(root=paths.root, max_side=max_side, workers=workers, keys=views["file_key"].tolist()))
        found = views[views["file_key"] != "view4.jpg"].copy()
        found["image_path"] = [str(images / key) for key in found["file_key"]]
        found["image_width"], found["image_height"] = 96, 64
        found.attrs["failed"] = [{"file_key": "view4.jpg", "error": "HTTPError()"}]
        return found

    def fake_get(url, timeout, headers):
        seen.requests.append(dict(url=url, timeout=timeout, headers=headers))
        return SimpleNamespace(content=content, raise_for_status=lambda: None)

    monkeypatch.setattr(script, "DataPaths", FakePaths)
    monkeypatch.setattr(script, "build_view_table", lambda paths, scene_id, model: full.copy())
    monkeypatch.setattr(script, "download_view_images", fake_download)
    monkeypatch.setattr(script, "MegaScenesBucket", lambda: "bucket")
    monkeypatch.setattr(script.requests, "get", fake_get)
    seen.out = tmp_path / "out" / "209_model0"
    seen.image_root = tmp_path / "image_root"
    return seen


def test_build_writes_the_folder_that_mvgenscene_reads(fake_scene):
    script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=10, workers=3)
    assert sorted(p.name for p in fake_scene.out.iterdir()) == ["build_summary.json", "covisibility.npy",
                                                                "scene.json", "sparse_points.npz", "views.parquet"]
    views = pd.read_parquet(fake_scene.out / "views.parquet")
    # view 1 is a stereo card, view 4 failed to download
    assert views["file_key"].tolist() == ["view0.jpg", "view2.jpg", "view3.jpg", "view5.jpg"]
    assert {"rolled", "duplicate_of", "excluded", "usable"} <= set(views.columns) and views["usable"].all()


def test_build_counts_the_points_each_pair_of_views_shares(fake_scene):
    script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=10, workers=3)
    covis = np.load(fake_scene.out / "covisibility.npy")
    # rows: view0, view2, view3, view5; views 0 and 2 see points 1-4, views 3 and 5 points 1-3
    np.testing.assert_array_equal(covis, [[4, 4, 3, 3], [4, 4, 3, 3], [3, 3, 3, 3], [3, 3, 3, 3]])
    with np.load(fake_scene.out / "sparse_points.npz") as points:
        assert points["p3d_ids"].tolist() == [1, 2, 3, 4]                  # point 5: only the far camera
        assert points["view_names"].tolist() == [f"commons/S/view{i}.jpg" for i in (0, 2, 3, 5)]


def test_build_asks_the_bucket_for_the_models_points_with_a_generic_user_agent(fake_scene):
    script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=10, workers=3)
    (request,) = fake_scene.requests
    assert request["url"] == "https://megascenes.s3.us-west-2.amazonaws.com/reconstruct/000/209/colmap/0/points3D.bin"
    assert request["headers"] == {"User-Agent": "research-data-script/0.1"}


def test_build_downloads_the_selected_views_at_1024_px_under_the_image_root(fake_scene):
    script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=2, workers=3)
    (download,) = fake_scene.downloads
    assert download["root"] == fake_scene.image_root and (download["max_side"], download["workers"]) == (1024, 3)
    modern = [k for k in download["keys"] if k not in ("view0.jpg", "view1.jpg")]
    assert download["keys"][:2] == ["view0.jpg", "view1.jpg"] and len(modern) == 2    # both old ones, two modern


def test_build_boxes_every_registered_camera_of_the_model_and_names_the_default_edge(fake_scene):
    script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=10, workers=3)
    scene = json.loads((fake_scene.out / "scene.json").read_text())
    # the six views on the circle of radius 10 and the far camera at x = 30; the camera of model 1 is not counted
    assert (scene["scene_id"], scene["model"], scene["n_registered_cameras"]) == (209, 0, 7)
    np.testing.assert_allclose(scene["camera_min"][:2], [-10.0, -10.0 * np.sin(np.pi / 3)], atol=1e-9)
    assert scene["camera_max"][0] == pytest.approx(30.0) and scene["camera_extent"] == pytest.approx(40.0)
    assert scene["period_edges"] == [1970.0]


def test_build_gives_a_scene_with_a_known_change_its_extra_edge(fake_scene, monkeypatch):
    monkeypatch.setitem(script.KNOWN_EDGES, 209, (1970.0, 2019.2877))
    script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=10, workers=3)
    assert json.loads((fake_scene.out / "scene.json").read_text())["period_edges"] == [1970.0, 2019.2877]


def test_build_summarises_the_folder(fake_scene):
    summary = script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=10, workers=3)
    assert summary == json.loads((fake_scene.out / "build_summary.json").read_text())
    assert {k: summary[k] for k in ("scene_id", "model", "views", "usable", "old", "old_linked", "1970_1999",
                                    "modern", "failed")} == {"scene_id": 209, "model": 0, "views": 4, "usable": 4,
                                                             "old": 1, "old_linked": 0, "1970_1999": 0, "modern": 3,
                                                             "failed": 1}
    assert summary["camera_extent"] == pytest.approx(40.0)


def test_build_refuses_to_renumber_the_rows_of_an_existing_table(fake_scene):
    fake_scene.out.mkdir(parents=True)
    pd.DataFrame({"file_key": ["view2.jpg", "view0.jpg"]}).to_parquet(fake_scene.out / "views.parquet")
    with pytest.raises(ValueError, match="would get another view"):
        script.build(209, 0, fake_scene.out, fake_scene.image_root, max_modern=10, workers=3)
    assert sorted(p.name for p in fake_scene.out.iterdir()) == ["views.parquet"]          # nothing else written


# ----------------------------------------------------------------------------- main
@pytest.fixture
def builds(monkeypatch) -> list:
    """``build`` replaced by a recorder; scene 13 fails."""
    calls = []

    def fake_build(scene_id, model, out, image_root, max_modern, workers):
        calls.append(dict(scene_id=scene_id, model=model, out=out, image_root=image_root, max_modern=max_modern,
                          workers=workers))
        if scene_id == 13:
            raise RuntimeError("bucket unreachable")
        return {}

    monkeypatch.setattr(script, "build", fake_build)
    monkeypatch.setattr(script, "best_model", lambda scene_id: scene_id % 3)
    return calls


def run_main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["build_scene.py", *argv])
    script.main()


def test_main_builds_one_folder_per_scene_with_the_census_model(builds, tmp_path, monkeypatch):
    run_main(monkeypatch, "--scene-id", "4", "5", "--out-root", str(tmp_path), "--image-root", str(tmp_path / "im"),
             "--max-modern", "7", "--workers", "2")
    assert [(c["scene_id"], c["model"], c["out"]) for c in builds] == [(4, 1, tmp_path / "4_model1"),
                                                                     (5, 2, tmp_path / "5_model2")]
    assert all((c["image_root"], c["max_modern"], c["workers"]) == (tmp_path / "im", 7, 2) for c in builds)


def test_main_uses_the_model_given_for_every_scene(builds, tmp_path, monkeypatch):
    run_main(monkeypatch, "--scene-id", "4", "5", "--model", "0", "--out-root", str(tmp_path))
    assert [c["out"].name for c in builds] == ["4_model0", "5_model0"]


def test_main_skips_a_scene_that_is_already_built(builds, tmp_path, monkeypatch, capsys):
    (tmp_path / "4_model0").mkdir()
    (tmp_path / "4_model0" / "build_summary.json").write_text("{}")
    run_main(monkeypatch, "--scene-id", "4", "5", "--model", "0", "--out-root", str(tmp_path))
    assert [c["scene_id"] for c in builds] == [5] and "[4] already built" in capsys.readouterr().out


def test_main_goes_on_after_a_scene_fails(builds, tmp_path, monkeypatch, capsys):
    run_main(monkeypatch, "--scene-id", "13", "5", "--model", "0", "--out-root", str(tmp_path))
    assert [c["scene_id"] for c in builds] == [13, 5]
    assert "[13] FAILED: RuntimeError: bucket unreachable" in capsys.readouterr().out


def test_main_needs_a_scene_id(builds, monkeypatch):
    with pytest.raises(SystemExit):
        run_main(monkeypatch)
    assert builds == []
