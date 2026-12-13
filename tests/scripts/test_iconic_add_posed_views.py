"""Unit tests for ``scripts/iconic/add_posed_views.py``, which appends our own PnP-posed old photos to a scene folder.

Covered: :func:`load_module`; :func:`new_rows` (one row per posed photo in the table's column order and dtypes, focal
length rescaled from the posing size to the harvested image, principal point at the centre and no distortion, the
pose, dates, medium and era of the photo, EXIF rotation applied, monochrome detection, an empty table when there is
nothing to add); and ``main`` end to end on a tiny synthetic scene folder: which posed photos are left out (not
posed, already in the table, ``--exclude``, stereo cards), the appended rows, the extended ``sparse_points.npz``,
the recomputed ``covisibility.npy``, the ``iconic_views.json`` summary, no leftover temporary files, and the refusal
to run twice on one folder.

``main`` reads the COLMAP points from ``<repo>/data/megascenes/...``: the tests point ``REPO`` at ``tmp_path`` and
replace ``pose_old_photos.read_points3d_xyz`` (loaded by :func:`load_module`) with a fake, so no real data and no
torch model is touched. Runs in the project's environment (``.venv``; ``scripts/mvgen/build_dataset.py`` is imported
for its covisibility and atomic-write helpers).
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tests.helpers import load_script

apv = load_script("iconic/add_posed_views")

SCENE_ID, MODEL = 537, 0


# ----------------------------------------------------------------------------------------------------------------
# Synthetic tables and images
# ----------------------------------------------------------------------------------------------------------------
def view_row(i: int) -> dict:
    """A COLMAP view of the scene folder's table (the columns ``scripts/mvgen/build_scene.py`` writes)."""
    return {"scene_id": SCENE_ID, "model": MODEL, "file_key": f"Modern_{i}.jpg", "path": f"commons/m/{i}.jpg",
            "title": f"Modern {i}", "era": "2000+", "camera_width": 800, "camera_height": 600, "fx": 700.0,
            "fy": 700.0, "cx": 400.0, "cy": 300.0, "k1": 0.01, "k2": 0.0, "qw": 1.0, "qx": 0.0, "qy": 0.0,
            "qz": 0.0, "tx": float(i), "ty": 0.0, "tz": 0.0, "date_lo": 2010.0, "date_hi": 2011.0,
            "date_mid": 2010.5, "date_confidence": 0.9, "medium": "photo", "color_hint": "color",
            "pose_source": "megascenes_colmap", "image_path": f"/images/{i}.jpg", "image_width": 800,
            "image_height": 600, "saturation": 0.3, "chroma_minor": 5.0, "is_monochrome": False, "rolled": False,
            "duplicate_of": -1, "excluded": "", "usable": True, "date_width": 1.0}


def template(n: int = 3) -> pd.DataFrame:
    return pd.DataFrame([view_row(i) for i in range(n)])


def pose(key: str, ok: bool = True, width: int = 200, height: int = 150, focal: float = 180.0) -> dict:
    return {"key": key, "ok": ok, "reason": "" if ok else "few inliers", "width": width, "height": height,
            "focal": focal, "qw": 0.9, "qx": 0.1, "qy": -0.2, "qz": 0.3, "tx": 1.5, "ty": -2.5, "tz": 3.5,
            "inliers": 40, "anchors": json.dumps(["Modern_0.jpg"])}


def old_photo(key: str, year: float = 1930.0, width: float = 0.0, **overrides) -> dict:
    row = {"file_key": key, "image": f"old/{key}", "title": key.replace("_", " "), "date_lo": year,
           "date_hi": year + width, "date_mid": year + width / 2, "date_confidence": 0.8, "medium": "photo",
           "color_hint": "monochrome", "downloaded": True}
    row.update(overrides)
    return row


def save_image(path, size=(400, 300), kind="grey", exif_orientation: int | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "grey":
        image = Image.new("RGB", size, (120, 120, 120))
    else:                                               # colorful noise
        rng = np.random.default_rng(0)
        image = Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    if exif_orientation is None:
        image.save(path)
    else:
        exif = Image.Exif()
        exif[0x0112] = exif_orientation
        image.save(path, exif=exif)
    return path


def rows_for(tmp_path, poses: list[dict], olds: list[dict], tmpl: pd.DataFrame | None = None) -> pd.DataFrame:
    return apv.new_rows(pd.DataFrame(poses), pd.DataFrame(olds).set_index("file_key"), tmp_path,
                        template() if tmpl is None else tmpl)


# ----------------------------------------------------------------------------------------------------------------
# load_module
# ----------------------------------------------------------------------------------------------------------------
def test_load_module_imports_a_python_file_by_path(tmp_path):
    (tmp_path / "helper_mod.py").write_text("VALUE = 41\ndef plus_one(x):\n    return x + 1\n")
    module = apv.load_module(tmp_path / "helper_mod.py")
    assert module.__name__ == "helper_mod" and module.plus_one(module.VALUE) == 42


# ----------------------------------------------------------------------------------------------------------------
# new_rows
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def one_row(tmp_path):
    save_image(tmp_path / "old" / "Old_A.jpg", (400, 300))
    return rows_for(tmp_path, [pose("Old_A.jpg")], [old_photo("Old_A.jpg", 1930.0, 2.0)]).iloc[0]


def test_new_rows_follow_the_tables_columns_and_dtypes(tmp_path):
    save_image(tmp_path / "old" / "Old_A.jpg")
    tmpl = template()
    out = rows_for(tmp_path, [pose("Old_A.jpg")], [old_photo("Old_A.jpg")], tmpl)
    assert list(out.columns) == list(tmpl.columns)
    assert out.dtypes.to_dict() == tmpl.dtypes.to_dict()


def test_new_rows_make_one_row_per_posed_photo_in_order(tmp_path):
    for key in ("Old_A.jpg", "Old_B.jpg"):
        save_image(tmp_path / "old" / key)
    out = rows_for(tmp_path, [pose("Old_B.jpg"), pose("Old_A.jpg")], [old_photo("Old_A.jpg"), old_photo("Old_B.jpg")])
    assert out.file_key.tolist() == ["Old_B.jpg", "Old_A.jpg"]


def test_new_rows_rescale_the_focal_length_to_the_harvested_image(one_row):
    assert one_row.fx == pytest.approx(180.0 * 400 / 200) and one_row.fy == one_row.fx


def test_new_rows_use_a_centred_pinhole_camera_of_the_images_size(one_row):
    assert (one_row.camera_width, one_row.camera_height) == (400, 300)
    assert (one_row.image_width, one_row.image_height) == (400, 300)
    assert (one_row.cx, one_row.cy, one_row.k1, one_row.k2) == (200.0, 150.0, 0.0, 0.0)


def test_new_rows_copy_the_estimated_pose(one_row):
    assert [one_row[c] for c in ("qw", "qx", "qy", "qz", "tx", "ty", "tz")] == [0.9, 0.1, -0.2, 0.3, 1.5, -2.5, 3.5]


def test_new_rows_take_dates_and_medium_from_the_old_photo_table(one_row):
    assert (one_row.date_lo, one_row.date_hi, one_row.date_mid, one_row.date_width) == (1930.0, 1932.0, 1931.0, 2.0)
    assert (one_row.medium, one_row.color_hint, one_row.title) == ("photo", "monochrome", "Old A.jpg")
    assert one_row.era == "1900-1944"


def test_new_rows_mark_the_view_as_ours_and_usable(one_row, tmp_path):
    assert one_row.pose_source == apv.POSE_SOURCE == "loftr_pnp"
    assert one_row.path == "iconic/Old_A.jpg"
    assert one_row.image_path == str((tmp_path / "old" / "Old_A.jpg").resolve())
    assert (one_row.rolled, one_row.duplicate_of, one_row.excluded, one_row.usable) == (False, -1, "", True)
    assert (one_row.scene_id, one_row.model) == (SCENE_ID, MODEL)


def test_new_rows_leave_a_photo_with_a_vague_date_undated(tmp_path):
    save_image(tmp_path / "old" / "Old_A.jpg")
    out = rows_for(tmp_path, [pose("Old_A.jpg")], [old_photo("Old_A.jpg", 1900.0, 50.0)])
    assert out.era.iloc[0] == "undated"


def test_new_rows_apply_the_exif_rotation_of_the_image(tmp_path):
    save_image(tmp_path / "old" / "Old_A.jpg", (400, 300), exif_orientation=6)     # stored landscape, shown portrait
    row = rows_for(tmp_path, [pose("Old_A.jpg", width=150, height=200)], [old_photo("Old_A.jpg")]).iloc[0]
    assert (row.image_width, row.image_height) == (300, 400)
    assert row.fx == pytest.approx(180.0 * 300 / 150)


def test_new_rows_flag_grey_photos_as_monochrome_and_colorful_ones_not(tmp_path):
    save_image(tmp_path / "old" / "Grey.jpg", kind="grey")
    save_image(tmp_path / "old" / "Color.png", kind="color")
    out = rows_for(tmp_path, [pose("Grey.jpg"), pose("Color.png")],
                   [old_photo("Grey.jpg"), old_photo("Color.png", image="old/Color.png")])
    assert out.is_monochrome.tolist() == [True, False]
    assert out.chroma_minor.iloc[0] < apv.MONOCHROME_CHROMA < out.chroma_minor.iloc[1]


def test_new_rows_of_no_posed_photos_is_an_empty_table_of_the_same_columns(tmp_path):
    tmpl = template()
    poses = pd.DataFrame(columns=list(pose("x")))
    out = apv.new_rows(poses, pd.DataFrame(columns=list(old_photo("x"))).set_index("file_key"), tmp_path, tmpl)
    assert out.empty and list(out.columns) == list(tmpl.columns)
    assert out.dtypes.to_dict() == tmpl.dtypes.to_dict()


def test_new_rows_fail_for_a_posed_photo_missing_from_the_old_photo_table(tmp_path):
    with pytest.raises(KeyError):
        rows_for(tmp_path, [pose("Unknown.jpg")], [old_photo("Old_A.jpg")])


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
ALL_IDS = np.array([1, 2, 3, 4, 5, 6, 7], np.int64)
ALL_XYZ = np.arange(21, dtype=float).reshape(7, 3)
# points each existing view observes: view 0 {1, 2}, view 1 {2, 3}, view 2 {3, 4}
VIEW_PIDS = [np.array([1, 2]), np.array([2, 3]), np.array([3, 4])]


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """A scene folder with three COLMAP views, the outputs of pose_old_photos.py and a harvested place folder.

    Posed photos: Old_A (added), Old_B (added unless excluded), Old_C (not posed), Modern_0.jpg (already in the
    table), Stereo (a 2:1 photo from 1900: a stereo card).
    """
    scene_dir, poses_dir, place_dir = tmp_path / "537_model0", tmp_path / "pnp_537", tmp_path / "iconic" / "537"
    for folder in (scene_dir, poses_dir, place_dir):
        folder.mkdir(parents=True)
    template().to_parquet(scene_dir / "views.parquet", index=False)
    np.savez(scene_dir / "sparse_points.npz", p3d_ids=np.array([1, 2, 3, 4]), p3d_xyz=ALL_XYZ[:4],
             view_starts=np.array([0, 2, 4, 6]), view_pid=np.concatenate(VIEW_PIDS),
             view_names=np.array(["commons/m/0.jpg", "commons/m/1.jpg", "commons/m/2.jpg"]))

    pd.DataFrame([pose("Old_A.jpg"), pose("Old_B.jpg"), pose("Old_C.jpg", ok=False), pose("Modern_0.jpg"),
                  pose("Stereo.jpg")]).to_parquet(poses_dir / "poses.parquet", index=False)
    np.savez(poses_dir / "observations.npz", **{"Old_A.jpg": np.array([3, 4, 5, 5]), "Old_B.jpg": np.array([6]),
                                                "Modern_0.jpg": np.array([1]), "Stereo.jpg": np.array([7])})

    olds = [old_photo("Old_A.jpg", 1930.0), old_photo("Old_A.jpg", 1930.0),        # a duplicated row
            old_photo("Old_B.jpg", 1925.0), old_photo("Old_C.jpg"), old_photo("Stereo.jpg", 1900.0)]
    pd.DataFrame(olds).to_parquet(place_dir / "old_photos.parquet", index=False)
    for key in ("Old_A.jpg", "Old_B.jpg", "Old_C.jpg"):
        save_image(place_dir / "old" / key, (400, 300))
    save_image(place_dir / "old" / "Stereo.jpg", (400, 200))

    colmap = tmp_path / "data" / "megascenes" / "reconstruct" / "000" / "537" / "colmap" / "0"
    colmap.mkdir(parents=True)
    (colmap / "points3D.bin").write_bytes(b"points of model 0")
    read = []
    monkeypatch.setattr(apv, "REPO", tmp_path)
    monkeypatch.setattr(apv, "load_module", lambda path: SimpleNamespace(
        read_points3d_xyz=lambda data: read.append(data) or (ALL_IDS, ALL_XYZ)))
    return SimpleNamespace(scene_dir=scene_dir, poses_dir=poses_dir, place_dir=place_dir, read=read, tmp=tmp_path)


def run_main(monkeypatch, scene, *extra: str) -> None:
    monkeypatch.setattr(sys, "argv", ["add_posed_views.py", "--scene-dir", str(scene.scene_dir), "--poses",
                                      str(scene.poses_dir), "--place-dir", str(scene.place_dir), *extra])
    apv.main()


def test_main_appends_posed_photos_not_yet_in_the_table(monkeypatch, scene):
    run_main(monkeypatch, scene)
    views = pd.read_parquet(scene.scene_dir / "views.parquet")
    assert views.file_key.tolist() == ["Modern_0.jpg", "Modern_1.jpg", "Modern_2.jpg", "Old_A.jpg", "Old_B.jpg"]
    assert views.pose_source.tolist()[3:] == ["loftr_pnp", "loftr_pnp"]
    assert views.iloc[:3].equals(template())                     # existing rows are kept as they were


def test_main_leaves_out_the_keys_listed_in_the_exclude_file(monkeypatch, scene):
    exclude = scene.tmp / "exclude.txt"
    exclude.write_text("Old_B.jpg\n\n  \nNot_posed.jpg\n")
    run_main(monkeypatch, scene, "--exclude", str(exclude))
    assert pd.read_parquet(scene.scene_dir / "views.parquet").file_key.tolist()[3:] == ["Old_A.jpg"]


def test_main_reads_the_colmap_points_of_the_folders_model(monkeypatch, scene):
    run_main(monkeypatch, scene)
    assert scene.read == [b"points of model 0"]


def test_main_extends_the_sparse_points_with_the_inliers_of_the_new_views(monkeypatch, scene):
    run_main(monkeypatch, scene)
    sp = np.load(scene.scene_dir / "sparse_points.npz")
    np.testing.assert_array_equal(sp["p3d_ids"], [1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(sp["p3d_xyz"], ALL_XYZ[:6])
    np.testing.assert_array_equal(sp["view_starts"], [0, 2, 4, 6, 9, 10])
    np.testing.assert_array_equal(sp["view_pid"], [1, 2, 2, 3, 3, 4, 3, 4, 5, 6])   # Old_A's inliers de-duplicated
    assert sp["view_names"].tolist()[3:] == ["iconic/Old_A.jpg", "iconic/Old_B.jpg"]


def test_main_recomputes_the_covisibility_of_all_views(monkeypatch, scene):
    run_main(monkeypatch, scene)
    covis = np.load(scene.scene_dir / "covisibility.npy")
    assert covis.shape == (5, 5)
    assert covis[3, 3] == 3 and covis[3, 2] == 2 and covis[3, 1] == 1 and covis[3, 0] == 0
    assert covis[4, 4] == 1 and covis[4, :4].sum() == 0
    np.testing.assert_array_equal(covis, covis.T)


def test_main_writes_a_summary_of_what_it_added_and_left_out(monkeypatch, scene, capsys):
    run_main(monkeypatch, scene)
    summary = json.loads((scene.scene_dir / "iconic_views.json").read_text())
    assert summary == {"added": 2, "stereo_cards_left_out": 1, "already_in_table": 1, "years": [1925, 1930],
                       "partners_20_shared_median": 0.0}
    assert capsys.readouterr().out.startswith("537_model0: ")


def test_main_counts_partners_sharing_at_least_20_points(monkeypatch, scene):
    pid = np.arange(100, 130)
    sp = dict(np.load(scene.scene_dir / "sparse_points.npz"))
    sp.update(p3d_ids=np.concatenate([[1, 2, 3, 4], pid]), view_pid=np.concatenate([VIEW_PIDS[0], pid, VIEW_PIDS[2]]),
              view_starts=np.array([0, 2, 32, 34]))
    np.savez(scene.scene_dir / "sparse_points.npz", **sp)
    ids = np.concatenate([ALL_IDS, pid])
    xyz = np.zeros((len(ids), 3))
    monkeypatch.setattr(apv, "load_module", lambda path: SimpleNamespace(read_points3d_xyz=lambda data: (ids, xyz)))
    np.savez(scene.poses_dir / "observations.npz", **{"Old_A.jpg": pid[:25], "Old_B.jpg": pid[:5]})
    run_main(monkeypatch, scene)
    assert json.loads((scene.scene_dir / "iconic_views.json").read_text())["partners_20_shared_median"] == 0.5


def test_main_leaves_no_temporary_files_behind(monkeypatch, scene):
    run_main(monkeypatch, scene)
    assert sorted(p.name for p in scene.scene_dir.iterdir()) == [
        "covisibility.npy", "iconic_views.json", "sparse_points.npz", "views.parquet"]


def test_main_with_nothing_left_to_add_keeps_the_table_and_reports_zero(monkeypatch, scene):
    exclude = scene.tmp / "exclude.txt"
    exclude.write_text("Old_A.jpg\nOld_B.jpg\nStereo.jpg\n")
    run_main(monkeypatch, scene, "--exclude", str(exclude))
    assert pd.read_parquet(scene.scene_dir / "views.parquet").equals(template())
    summary = json.loads((scene.scene_dir / "iconic_views.json").read_text())
    assert summary["added"] == 0 and summary["years"] == [] and summary["partners_20_shared_median"] == 0.0


def test_main_refuses_a_folder_that_already_has_our_views(monkeypatch, scene):
    views = template()
    views.loc[2, "pose_source"] = "loftr_pnp"
    views.to_parquet(scene.scene_dir / "views.parquet", index=False)
    with pytest.raises(SystemExit, match="already has loftr_pnp views"):
        run_main(monkeypatch, scene)
    assert not (scene.scene_dir / "covisibility.npy").exists()


def test_main_requires_the_three_folders(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["add_posed_views.py", "--scene-dir", "x"])
    with pytest.raises(SystemExit):
        apv.main()
