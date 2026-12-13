"""Unit tests for ``timemachine.megascenes.poses``: one flat table of registered images and poses per scene.

The bucket is a ``MegaScenesBucket`` whose ``get`` serves hand-built COLMAP files from a dict (no network), so
the real ``download`` caching runs into ``tmp_path``. Covered:

* ``load_model``: one row per registered entry with ``POSE_COLUMNS``; intrinsics, radial distortion and pose
  copied from ``cameras.bin`` / ``images.minibin``; ``subcat`` and ``file_key`` taken from the image path; the
  files cached under ``DataPaths.reconstruction_dir``; the fallback to the full ``images.bin`` when the
  minibin is missing; a missing ``cameras.bin`` raised;
* ``fetch_scene_poses``: models concatenated, models missing from the bucket skipped and reported in
  ``attrs["missing_models"]``, the table cached as Parquet (read back without any request unless
  ``overwrite``), and an empty table with the right columns when no model exists.

Runs in the core environment (``.venv``: pandas, pyarrow).
"""
import struct

import pandas as pd
import pytest

from timemachine.config import DataPaths
from timemachine.megascenes.poses import POSE_COLUMNS, fetch_scene_poses, load_model
from timemachine.megascenes.s3 import MegaScenesBucket, reconstruction_key

SCENE = 7


# ----------------------------------------------------------------------------- hand-built COLMAP files
def cameras_bin(cameras: list[tuple[int, int, int, int, tuple[float, ...]]]) -> bytes:
    """(camera_id, model_id, width, height, params) per camera."""
    out = struct.pack("<Q", len(cameras))
    for camera_id, model_id, width, height, params in cameras:
        out += struct.pack("<iiQQ", camera_id, model_id, width, height) + struct.pack(f"<{len(params)}d", *params)
    return out


def images_bytes(images: list[tuple[int, str, tuple, tuple, int]], with_points: bool) -> bytes:
    """(image_id, name, qvec, tvec, camera_id) per image; ``with_points`` adds one empty keypoint list each."""
    out = struct.pack("<Q", len(images))
    for image_id, name, qvec, tvec, camera_id in images:
        out += struct.pack("<I4d3dI", image_id, *qvec, *tvec, camera_id) + name.encode() + b"\x00"
        if with_points:
            out += struct.pack("<Q", 0)
    return out


CAMERAS = cameras_bin([
    (1, 2, 800, 600, (700.0, 400.0, 300.0, -0.05)),          # SIMPLE_RADIAL: f, cx, cy, k
    (2, 1, 640, 480, (500.0, 510.0, 320.0, 240.0)),          # PINHOLE: fx, fy, cx, cy
])
IMAGES = [
    (10, "commons/Notre_Dame/0/pictures/A_B.jpg", (1.0, 0.0, 0.0, 0.0), (1.0, 2.0, 3.0), 1),
    (11, "commons/Old_views/0/pictures/C.jpg", (0.0, 1.0, 0.0, 0.0), (4.0, 5.0, 6.0), 2),
    (12, "commons/Notre_Dame_(1900s)/0/pictures/A_B.jpg", (0.5, 0.5, 0.5, 0.5), (0.0, 0.0, 1.0), 2),
]


class DictBucket(MegaScenesBucket):
    """Serves objects from a dict; missing keys raise ``FileNotFoundError`` like a 403/404 would."""

    def __init__(self, objects: dict[str, bytes]):
        super().__init__("https://bucket.invalid")
        self.objects, self.requested = objects, []

    def get(self, key: str) -> bytes:
        self.requested.append(key)
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]


def model_files(model: int, minibin: bool = True, full: bool = False) -> dict[str, bytes]:
    files = {reconstruction_key(SCENE, model, "cameras.bin"): CAMERAS}
    if minibin:
        files[reconstruction_key(SCENE, model, "images.minibin")] = images_bytes(IMAGES, with_points=False)
    if full:
        files[reconstruction_key(SCENE, model, "images.bin")] = images_bytes(IMAGES, with_points=True)
    return files


@pytest.fixture
def paths(tmp_path):
    return DataPaths(root=tmp_path)


# ----------------------------------------------------------------------------- load_model
def test_load_model_gives_one_row_per_registered_entry_with_the_pose_columns(paths):
    table = load_model(DictBucket(model_files(0)), paths, SCENE, 0)
    assert list(table.columns) == POSE_COLUMNS
    assert table["image_id"].tolist() == [10, 11, 12]
    assert (table["scene_id"] == SCENE).all() and (table["model"] == 0).all()


def test_load_model_takes_subcategory_and_file_key_from_the_image_path(paths):
    table = load_model(DictBucket(model_files(0)), paths, SCENE, 0)
    assert table["subcat"].tolist() == ["Notre_Dame", "Old_views", "Notre_Dame_(1900s)"]
    assert table["file_key"].tolist() == ["A_B.jpg", "C.jpg", "A_B.jpg"]      # duplicates are kept
    assert table["path"].tolist() == [name for _, name, _, _, _ in IMAGES]


def test_load_model_copies_intrinsics_and_radial_distortion_of_each_camera(paths):
    table = load_model(DictBucket(model_files(0)), paths, SCENE, 0).set_index("image_id")
    radial, pinhole = table.loc[10], table.loc[11]
    assert radial["camera_model"] == "SIMPLE_RADIAL" and (radial["width"], radial["height"]) == (800, 600)
    assert (radial["fx"], radial["fy"], radial["cx"], radial["cy"]) == (700.0, 700.0, 400.0, 300.0)
    assert (radial["k1"], radial["k2"]) == (-0.05, 0.0)
    assert pinhole["camera_model"] == "PINHOLE"
    assert (pinhole["fx"], pinhole["fy"], pinhole["k1"], pinhole["k2"]) == (500.0, 510.0, 0.0, 0.0)


def test_load_model_copies_the_colmap_world_to_camera_pose(paths):
    table = load_model(DictBucket(model_files(0)), paths, SCENE, 0).set_index("image_id")
    assert table.loc[11, ["qw", "qx", "qy", "qz", "tx", "ty", "tz"]].tolist() == [0, 1, 0, 0, 4, 5, 6]


def test_load_model_caches_the_colmap_files_under_the_reconstruction_dir(paths):
    bucket = DictBucket(model_files(2))
    load_model(bucket, paths, SCENE, 2)
    cached = sorted(p.name for p in paths.reconstruction_dir(SCENE, 2).iterdir())
    assert cached == ["cameras.bin", "images.minibin"]
    bucket.requested.clear()
    load_model(bucket, paths, SCENE, 2)                         # second time: from the cache
    assert bucket.requested == []


def test_load_model_falls_back_to_the_full_images_bin_without_a_minibin(paths):
    bucket = DictBucket(model_files(0, minibin=False, full=True))
    table = load_model(bucket, paths, SCENE, 0)
    assert table["image_id"].tolist() == [10, 11, 12]
    assert bucket.requested[-2:] == [reconstruction_key(SCENE, 0, "images.minibin"),
                                     reconstruction_key(SCENE, 0, "images.bin")]


def test_load_model_without_cameras_raises_file_not_found(paths):
    with pytest.raises(FileNotFoundError, match="cameras.bin"):
        load_model(DictBucket({}), paths, SCENE, 0)


def test_load_model_without_any_images_file_raises_file_not_found(paths):
    with pytest.raises(FileNotFoundError, match="images.bin"):
        load_model(DictBucket(model_files(0, minibin=False)), paths, SCENE, 0)


# ----------------------------------------------------------------------------- fetch_scene_poses
def test_fetch_scene_poses_concatenates_the_models_of_a_scene(paths):
    bucket = DictBucket({**model_files(0), **model_files(1)})
    table = fetch_scene_poses(bucket, paths, SCENE, [0, 1])
    assert table["model"].tolist() == [0, 0, 0, 1, 1, 1] and list(table.index) == list(range(6))
    assert table.attrs["missing_models"] == []


def test_fetch_scene_poses_skips_and_reports_models_missing_from_the_bucket(paths):
    table = fetch_scene_poses(DictBucket(model_files(1)), paths, SCENE, [0, 1, 2])
    assert set(table["model"]) == {1} and table.attrs["missing_models"] == [0, 2]


def test_fetch_scene_poses_caches_the_table_as_parquet_and_reads_it_back(paths):
    bucket = DictBucket(model_files(0))
    first = fetch_scene_poses(bucket, paths, SCENE, [0])
    assert paths.poses_table(SCENE).exists()
    bucket.requested.clear()
    again = fetch_scene_poses(DictBucket({}), paths, SCENE, [0, 1])   # would find nothing if it fetched
    pd.testing.assert_frame_equal(again, first)


def test_fetch_scene_poses_with_overwrite_rebuilds_the_table_reusing_cached_colmap_files(paths):
    fetch_scene_poses(DictBucket(model_files(0)), paths, SCENE, [0])
    bucket = DictBucket(model_files(1))                         # model 0 is no longer served...
    table = fetch_scene_poses(bucket, paths, SCENE, [0, 1], overwrite=True)
    assert set(table["model"]) == {0, 1}                        # ...but its files are cached locally
    assert set(pd.read_parquet(paths.poses_table(SCENE))["model"]) == {0, 1}
    assert all("/colmap/1/" in key for key in bucket.requested)


def test_fetch_scene_poses_of_a_scene_without_models_is_an_empty_table_with_the_pose_columns(paths):
    table = fetch_scene_poses(DictBucket({}), paths, SCENE, [0])
    assert table.empty and list(table.columns) == POSE_COLUMNS
    assert table.attrs["missing_models"] == [0]
    assert list(pd.read_parquet(paths.poses_table(SCENE)).columns) == POSE_COLUMNS
