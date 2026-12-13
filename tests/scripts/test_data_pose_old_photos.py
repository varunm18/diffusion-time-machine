"""Unit tests for ``scripts/data/pose_old_photos.py`` (pose old photos: retrieve anchors, LoFTR, PnP).

Covered, function by function:

* ``load_rgb``: longest side shrunk to ``side`` (never enlarged), grey images made RGB, EXIF rotation applied;
* ``embed``: DINOv2 CLS features, L2-normalized, in batches of 32 (the model and processor are fakes);
* ``read_points3d_xyz``: a hand-written COLMAP ``points3D.bin`` with tracks of different lengths and unsorted
  ids, and an empty one;
* ``fetch_colmap``: the three model files fetched under their bucket keys with a generic User-Agent, cached
  files not fetched again (fake bucket);
* ``camera_sizes``: COLMAP width and height of every registered image;
* ``pose_all``: anchors without observations dropped, the ``k`` most similar anchors in similarity order, a
  query never anchored on its own image, each anchor image loaded once, the rows and inlier ids returned
  (embeddings, LoFTR and the PnP solver are fakes);
* ``rotation_error``, ``image_error`` and ``evaluate``: the pose errors against known COLMAP poses;
* ``main``: required arguments, eval mode (which views are queries and anchors, the files written, the
  errors added) and place mode (which old photos are queries, modern anchors named like COLMAP images, the
  COLMAP model fetched to the scene's folder when not given), ``--limit`` and the PnP settings.

The synthetic COLMAP model is one pinhole camera looking at five points on a plane. No GPU, no network,
no model weights. Runs in the core environment (``.venv``: torch, PIL, cv2, scipy).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from tests.helpers import load_script
from timemachine.posing.pnp import PoseResult

DINO_SNAPSHOTS = Path("/fs/nexus-projects/wildnvs/liger/weights/hf/hub/models--facebook--dinov2-large/snapshots")


def _load_script():
    """The script resolves its DINOv2 snapshot folder when imported; off the cluster a stand-in name is used."""
    if DINO_SNAPSHOTS.is_dir() and any(DINO_SNAPSHOTS.iterdir()):
        return load_script("data/pose_old_photos")
    real_iterdir = Path.iterdir

    def iterdir(self):
        return iter([self / "absent"]) if self == DINO_SNAPSHOTS else real_iterdir(self)

    with mock.patch.object(Path, "iterdir", iterdir):
        return load_script("data/pose_old_photos")


pop = _load_script()


# --- a tiny COLMAP model ------------------------------------------------------------------------------------------
def cameras_bin(cameras: list[tuple[int, int, int, int, tuple[float, ...]]]) -> bytes:
    """(camera_id, model_id, width, height, params) -> bytes of a ``cameras.bin``."""
    out = struct.pack("<Q", len(cameras))
    for cid, model_id, w, h, params in cameras:
        out += struct.pack("<iiQQ", cid, model_id, w, h) + struct.pack(f"<{len(params)}d", *params)
    return out


def images_bin(images: list[tuple[int, tuple, tuple, int, str, list[tuple[float, float, int]]]]) -> bytes:
    """(image_id, qvec, tvec, camera_id, name, [(x, y, point3D_id)]) -> bytes of an ``images.bin``."""
    out = struct.pack("<Q", len(images))
    for iid, q, t, cid, name, points in images:
        out += struct.pack("<I7dI", iid, *q, *t, cid) + name.encode() + b"\x00"
        out += struct.pack("<Q", len(points)) + b"".join(struct.pack("<ddq", x, y, p) for x, y, p in points)
    return out


def points3d_bin(points: list[tuple[int, tuple[float, float, float], int]]) -> bytes:
    """(point3D_id, xyz, track length) -> bytes of a ``points3D.bin`` (colour, error and track are filler)."""
    out = struct.pack("<Q", len(points))
    for pid, xyz, track in points:
        out += struct.pack("<QdddBBBd", pid, *xyz, 10, 20, 30, 0.5) + struct.pack("<Q", track)
        out += b"".join(struct.pack("<ii", 1, k) for k in range(track))
    return out


IDENTITY = (1.0, 0.0, 0.0, 0.0)
WORLD = {10: (-1.0, -1.0, 0.0), 11: (1.0, -1.0, 0.0), 12: (0.0, 0.0, 0.0), 13: (1.0, 1.0, 0.0), 14: (-1.0, 1.0, 0.0)}


def keypoints(t=(0.0, 0.0, 5.0), f=100.0, cx=100.0, cy=50.0) -> list[tuple[float, float, int]]:
    """Exact projections of the five world points by an unrotated camera at translation ``t``."""
    return [(cx + f * (x + t[0]) / (z + t[2]), cy + f * (y + t[1]) / (z + t[2]), pid) for pid, (x, y, z) in WORLD.items()]


@pytest.fixture
def model_dir(tmp_path) -> Path:
    """A COLMAP model: camera 1 (200 x 100, f = 100) shared by a.jpg, b.jpg and c.jpg; camera 2 (640 x 480)."""
    folder = tmp_path / "colmap"
    folder.mkdir()
    (folder / "cameras.bin").write_bytes(cameras_bin([(1, 1, 200, 100, (100.0, 100.0, 100.0, 50.0)),
                                                      (2, 0, 640, 480, (500.0, 320.0, 240.0))]))
    a = keypoints() + [(5.0, 5.0, -1)]                         # one keypoint without a 3D point
    (folder / "images.bin").write_bytes(images_bin([
        (1, IDENTITY, (0.0, 0.0, 5.0), 1, "a.jpg", a),
        (2, IDENTITY, (0.0, 0.0, 5.0), 1, "b.jpg", keypoints()[:3]),
        (3, IDENTITY, (0.0, 0.0, 5.0), 2, "c.jpg", keypoints()[3:]),
    ]))
    (folder / "points3D.bin").write_bytes(points3d_bin([(pid, xyz, 2) for pid, xyz in WORLD.items()]))
    return folder


# --- load_rgb ------------------------------------------------------------------------------------------------------
def test_load_rgb_shrinks_the_longest_side_and_keeps_the_aspect(tmp_path):
    Image.new("RGB", (200, 100), (10, 20, 30)).save(tmp_path / "wide.png")
    image = pop.load_rgb(tmp_path / "wide.png", 50)
    assert image.shape == (25, 50, 3) and image.dtype == np.uint8


def test_load_rgb_never_enlarges_a_small_image(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "small.png")
    assert pop.load_rgb(tmp_path / "small.png", 100).shape == (30, 40, 3)


def test_load_rgb_turns_a_grey_image_into_three_channels(tmp_path):
    Image.new("L", (8, 6), 128).save(tmp_path / "grey.png")
    image = pop.load_rgb(tmp_path / "grey.png", 100)
    assert image.shape == (6, 8, 3) and (image == 128).all()


def test_load_rgb_applies_the_exif_orientation(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6                                            # stored sideways: rotate 90 degrees to display
    Image.new("RGB", (60, 20)).save(tmp_path / "turned.jpg", exif=exif)
    assert pop.load_rgb(tmp_path / "turned.jpg", 100).shape == (60, 20, 3)


# --- embed ---------------------------------------------------------------------------------------------------------
class FakeProcessor:
    batches: list[int] = []

    @classmethod
    def from_pretrained(cls, path):
        FakeProcessor.path = path
        return cls()

    def __call__(self, images, return_tensors):
        FakeProcessor.batches.append(len(images))
        brightness = torch.tensor([np.asarray(im).mean() for im in images], dtype=torch.float32)
        return SimpleNamespace(to=lambda device: {"brightness": brightness})


class FakeDino(torch.nn.Module):
    """Token 0 (CLS) is ``brightness * (3, 4)``; the other tokens are noise that must be ignored."""

    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def forward(self, brightness):
        cls_token = brightness[:, None] * torch.tensor([3.0, 4.0])
        return SimpleNamespace(last_hidden_state=torch.cat([cls_token[:, None], torch.randn(len(brightness), 2, 2)], 1))


@pytest.fixture
def fake_dino(monkeypatch):
    """A stand-in ``transformers`` module (``embed`` imports it lazily), so no real weights can ever load."""
    FakeProcessor.batches = []
    fake = ModuleType("transformers")
    fake.AutoImageProcessor, fake.AutoModel = FakeProcessor, FakeDino
    monkeypatch.setitem(sys.modules, "transformers", fake)


def test_embed_returns_l2_normalized_cls_features(tmp_path, fake_dino):
    paths = []
    for k, value in enumerate((50, 200)):
        Image.new("RGB", (4, 4), (value,) * 3).save(tmp_path / f"{k}.png")
        paths.append(tmp_path / f"{k}.png")
    features = pop.embed(paths, "cpu")
    np.testing.assert_allclose(features, [[0.6, 0.8], [0.6, 0.8]], rtol=1e-6)
    assert FakeProcessor.path == pop.DINO


def test_embed_runs_in_batches_of_32(tmp_path, fake_dino):
    Image.new("RGB", (2, 2), (9, 9, 9)).save(tmp_path / "x.png")
    features = pop.embed([tmp_path / "x.png"] * 33, "cpu")
    assert FakeProcessor.batches == [32, 1]
    assert features.shape == (33, 2)


# --- read_points3d_xyz -----------------------------------------------------------------------------------------------
def test_read_points3d_xyz_sorts_points_by_id_across_tracks_of_any_length():
    data = points3d_bin([(30, (3.0, 3.5, 4.0), 0), (7, (1.0, 2.0, 3.0), 5), (12, (-1.0, 0.0, 9.0), 1)])
    ids, xyz = pop.read_points3d_xyz(data)
    assert ids.tolist() == [7, 12, 30] and ids.dtype == np.int64
    np.testing.assert_array_equal(xyz, [[1.0, 2.0, 3.0], [-1.0, 0.0, 9.0], [3.0, 3.5, 4.0]])


def test_read_points3d_xyz_of_an_empty_model_is_empty():
    ids, xyz = pop.read_points3d_xyz(struct.pack("<Q", 0))
    assert ids.shape == (0,) and xyz.shape == (0, 3)


# --- fetch_colmap ------------------------------------------------------------------------------------------------------
@pytest.fixture
def fake_bucket(monkeypatch):
    import timemachine.megascenes.s3 as s3
    monkeypatch.setattr(s3, "USER_AGENT", s3.USER_AGENT)        # restored after the test
    fetched: list[tuple[str, Path]] = []

    class Bucket:
        def download(self, key, dest):
            fetched.append((key, dest))
            dest.write_bytes(b"colmap")

    monkeypatch.setattr(s3, "MegaScenesBucket", Bucket)
    return s3, fetched


def test_fetch_colmap_downloads_the_three_model_files_into_a_new_folder(tmp_path, fake_bucket):
    _, fetched = fake_bucket
    dest = pop.fetch_colmap(25512, 3, tmp_path / "new" / "colmap")
    assert dest == tmp_path / "new" / "colmap"
    assert [key for key, _ in fetched] == [f"reconstruct/025/512/colmap/3/{name}"
                                           for name in ("cameras.bin", "images.bin", "points3D.bin")]
    assert sorted(p.name for p in dest.iterdir()) == ["cameras.bin", "images.bin", "points3D.bin"]


def test_fetch_colmap_skips_files_already_cached(tmp_path, fake_bucket):
    _, fetched = fake_bucket
    (tmp_path / "images.bin").write_bytes(b"cached")
    pop.fetch_colmap(1, 0, tmp_path)
    assert [dest.name for _, dest in fetched] == ["cameras.bin", "points3D.bin"]
    assert (tmp_path / "images.bin").read_bytes() == b"cached"


def test_fetch_colmap_uses_a_generic_user_agent(tmp_path, fake_bucket):
    s3, _ = fake_bucket
    pop.fetch_colmap(1, 0, tmp_path)
    assert s3.USER_AGENT == "research-data-client/0.1"


# --- camera_sizes --------------------------------------------------------------------------------------------------------
def test_camera_sizes_maps_every_registered_image_to_its_camera_size(model_dir):
    assert pop.camera_sizes(model_dir) == {"a.jpg": (200, 100), "b.jpg": (200, 100), "c.jpg": (640, 480)}


# --- pose_all --------------------------------------------------------------------------------------------------------
def unit(degrees: float) -> np.ndarray:
    return np.array([np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])


class PoseAllWorld:
    """Fakes for ``pose_all``: embeddings by angle, images coded by a fill value, a PnP solver that records."""

    ANGLES = {"/q/near_a.jpg": 5, "/q/near_c.jpg": 50, "/q/is_a.jpg": 0,
              "/m/a.jpg": 0, "/m/b.jpg": 30, "/m/c.jpg": 60, "/m/d.jpg": 10}
    CODES = {"/m/a.jpg": 1, "/m/b.jpg": 2, "/m/c.jpg": 3, "/m/d.jpg": 4}

    def __init__(self):
        self.loaded: list[str] = []
        self.solved: list[list[tuple[int, tuple[int, int], list[int]]]] = []
        self.matcher_args = None

    def embed(self, paths, device):
        return np.stack([unit(self.ANGLES[p]) for p in paths])

    def load_rgb(self, path, side):
        self.loaded.append(str(path))
        return np.full((30, 40, 3), self.CODES.get(str(path), 0), dtype=np.uint8)

    def matcher(self, device, min_confidence):
        self.matcher_args = (device, min_confidence)
        return "matcher"

    def pose_query(self, query, anchors, matcher, p3d_ids, p3d_xyz, cfg):
        self.solved.append([(int(image[0, 0, 0]), size, obs.pid.tolist()) for image, obs, size in anchors])
        if len(self.solved) == 2:
            return PoseResult(ok=False, reason="too few inliers", n_pairs=12)
        return PoseResult(ok=True, focal=55.0, qvec=np.array([1.0, 0, 0, 0]), tvec=np.array([0.0, 0, 5]),
                          n_pairs=40, n_inliers=30, inlier_anchors=2, median_error=1.5,
                          inlier_pids=np.array([10, 12]))


@pytest.fixture
def pose_world(monkeypatch):
    w = PoseAllWorld()
    monkeypatch.setattr(pop, "embed", w.embed)
    monkeypatch.setattr(pop, "load_rgb", w.load_rgb)
    monkeypatch.setattr(pop, "LoFTRMatcher", w.matcher)
    monkeypatch.setattr(pop, "pose_query", w.pose_query)
    return w


ANCHORS = pd.DataFrame({"name": ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
                        "image": ["/m/a.jpg", "/m/b.jpg", "/m/c.jpg", "/m/d.jpg"]})


def test_pose_all_offers_each_query_its_most_similar_anchors_that_have_observations(model_dir, pose_world):
    queries = pd.DataFrame({"key": ["q1", "q2"], "image": ["/q/near_a.jpg", "/q/near_c.jpg"]})
    pop.pose_all(queries, ANCHORS, model_dir, 2, 960, pop.PnPConfig(), "cpu")
    # d.jpg is the second most similar to q1 but is not in the model, so it is never an anchor
    assert [[code for code, _, _ in s] for s in pose_world.solved] == [[1, 2], [3, 2]]


def test_pose_all_hands_the_solver_each_anchor_s_observations_and_camera_size(model_dir, pose_world):
    queries = pd.DataFrame({"key": ["q1"], "image": ["/q/near_c.jpg"]})
    pop.pose_all(queries, ANCHORS, model_dir, 3, 960, pop.PnPConfig(), "cpu")
    assert pose_world.solved[0] == [(3, (640, 480), [13, 14]), (2, (200, 100), [10, 11, 12]),
                                    (1, (200, 100), [10, 11, 12, 13, 14])]


def test_pose_all_never_anchors_a_query_on_its_own_image(model_dir, pose_world):
    queries = pd.DataFrame({"key": ["q1"], "image": ["/q/is_a.jpg"], "name": ["a.jpg"]})
    pop.pose_all(queries, ANCHORS, model_dir, 2, 960, pop.PnPConfig(), "cpu")
    assert [code for code, _, _ in pose_world.solved[0]] == [2, 3]


def test_pose_all_loads_each_anchor_image_once(model_dir, pose_world):
    queries = pd.DataFrame({"key": ["q1", "q2", "q3"], "image": ["/q/near_a.jpg", "/q/near_c.jpg", "/q/is_a.jpg"]})
    pop.pose_all(queries, ANCHORS, model_dir, 3, 960, pop.PnPConfig(), "cpu")
    anchor_loads = [p for p in pose_world.loaded if p.startswith("/m/")]
    assert sorted(anchor_loads) == ["/m/a.jpg", "/m/b.jpg", "/m/c.jpg"]


def test_pose_all_returns_one_row_per_query_and_inliers_of_posed_ones(model_dir, pose_world):
    queries = pd.DataFrame({"key": ["q1", "q2"], "image": ["/q/near_a.jpg", "/q/near_c.jpg"]})
    rows, inliers = pop.pose_all(queries, ANCHORS, model_dir, 2, 960, pop.PnPConfig(), "cpu", min_confidence=0.7)
    assert pose_world.matcher_args == ("cpu", 0.7)
    assert rows["ok"].tolist() == [True, False] and rows["reason"].tolist() == ["", "too few inliers"]
    first = rows.iloc[0]
    assert (first.width, first.height, first.focal, first.inliers, first.pairs) == (40, 30, 55.0, 30, 40)
    assert (first.qw, first.tz) == (1.0, 5.0)
    assert json.loads(first.anchors) == ["a.jpg", "b.jpg"]
    assert first.best_similarity == pytest.approx(np.cos(np.radians(5)))
    assert np.isnan(rows.iloc[1].qw)
    assert list(inliers) == ["q1"] and inliers["q1"].tolist() == [10, 12]


# --- rotation_error ------------------------------------------------------------------------------------------------
def quat_z(degrees: float) -> list[float]:
    half = np.radians(degrees) / 2
    return [np.cos(half), 0.0, 0.0, np.sin(half)]


def test_rotation_error_of_identical_rotations_is_zero():
    q = np.array([quat_z(37.0)])
    assert pop.rotation_error(q, q)[0] == pytest.approx(0.0, abs=1e-5)


def test_rotation_error_treats_q_and_minus_q_as_the_same_rotation():
    q = np.array([quat_z(37.0)])
    assert pop.rotation_error(q, -q)[0] == pytest.approx(0.0, abs=1e-5)


def test_rotation_error_is_the_angle_between_rotations_row_by_row():
    est = np.array([quat_z(90.0), quat_z(10.0)])
    true = np.array([quat_z(0.0), quat_z(-20.0)])
    np.testing.assert_allclose(pop.rotation_error(est, true), [90.0, 30.0], atol=1e-6)


def test_rotation_error_ignores_the_quaternion_scale():
    est, true = np.array([quat_z(45.0)]) * 3.0, np.array([quat_z(0.0)]) * 0.2
    assert pop.rotation_error(est, true)[0] == pytest.approx(45.0)


# --- image_error ---------------------------------------------------------------------------------------------------
def query_pose(key: str, tx: float = 0.0, focal: float = 50.0) -> dict:
    """A query at half the COLMAP resolution (100 x 50, focal 50) with an unrotated camera at (tx, 0, 5)."""
    return {"key": key, "width": 100, "height": 50, "focal": focal, "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
            "tx": tx, "ty": 0.0, "tz": 5.0}


TRUTH = pd.DataFrame({"path": ["a.jpg", "missing.jpg"], "camera_width": [200, 200]}, index=["k_a", "k_missing"])


def test_image_error_of_the_true_pose_at_another_resolution_is_zero(model_dir):
    poses = pd.DataFrame([query_pose("k_a")])
    assert pop.image_error(poses, TRUTH, model_dir)[0] == pytest.approx(0.0, abs=1e-9)


def test_image_error_is_the_median_reprojection_distance_over_the_longest_side(model_dir):
    poses = pd.DataFrame([query_pose("k_a", tx=0.5)])          # every point moves 50 * 0.5 / 5 = 5 px
    assert pop.image_error(poses, TRUTH, model_dir)[0] == pytest.approx(5 / 100)


def test_image_error_is_nan_without_a_focal_or_without_observations(model_dir):
    poses = pd.DataFrame([query_pose("k_a", focal=np.nan), query_pose("k_missing")])
    assert np.isnan(pop.image_error(poses, TRUTH, model_dir)).all()


# --- evaluate ------------------------------------------------------------------------------------------------------
def evaluation_truth() -> pd.DataFrame:
    return pd.DataFrame({"qw": [1.0, quat_z(30)[0]], "qx": 0.0, "qy": 0.0, "qz": [0.0, quat_z(30)[3]],
                         "tx": [0.0, 1.0], "ty": 0.0, "tz": [5.0, 2.0], "fx": [400.0, 300.0],
                         "camera_width": [800, 600]}, index=["k1", "k2"])


def test_evaluate_gives_zero_errors_for_the_true_poses_at_any_query_size():
    truth = evaluation_truth()
    poses = truth.reset_index(names="key").drop(columns=["fx", "camera_width"])
    poses["width"], poses["focal"] = [400, 300], [200.0, 150.0]     # half size, half focal
    out = pop.evaluate(poses, truth, scale=1.0)
    np.testing.assert_allclose(out[["rot_err_deg", "centre_err", "focal_err"]].to_numpy(), 0.0, atol=1e-6)


def test_evaluate_measures_centre_error_in_units_of_the_scale():
    truth = evaluation_truth().iloc[:1]
    poses = pd.DataFrame([{**query_pose("k1"), "tx": 2.0, "width": 800, "focal": 400.0}])
    assert pop.evaluate(poses, truth, scale=4.0)["centre_err"].iloc[0] == pytest.approx(0.5)


def test_evaluate_reports_the_relative_focal_error_and_keeps_the_input_columns():
    truth = evaluation_truth().iloc[:1]
    poses = pd.DataFrame([{**query_pose("k1"), "width": 400, "focal": 220.0}])    # COLMAP focal at 400 px: 200
    out = pop.evaluate(poses, truth, scale=1.0)
    assert out["focal_err"].iloc[0] == pytest.approx(0.1)
    assert set(poses.columns) < set(out.columns) and "rot_err_deg" not in poses


# --- main ----------------------------------------------------------------------------------------------------------
def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["pose_old_photos.py", *argv])
    pop.main()


@pytest.fixture
def main_world(monkeypatch, tmp_path):
    """``pose_all`` and ``image_error`` replaced by recorders; poses come back equal to the COLMAP ones."""
    seen: dict = {}

    def fake_pose_all(queries, anchors, colmap_dir, k, side, cfg, device, min_confidence):
        seen.update(queries=queries, anchors=anchors, colmap_dir=colmap_dir, k=k, side=side, cfg=cfg,
                    device=device, min_confidence=min_confidence)
        cols = ["qw", "qx", "qy", "qz", "tx", "ty", "tz"]
        poses = pd.DataFrame({"key": queries["key"], "ok": True, "width": 400, "focal": 200.0})
        for c in cols:
            poses[c] = queries[c].to_numpy() if c in queries else 0.0
        return poses, {k: np.array([1, 2]) for k in queries["key"]}

    monkeypatch.setattr(pop, "pose_all", fake_pose_all)
    monkeypatch.setattr(pop, "image_error", lambda poses, truth, colmap_dir: np.zeros(len(poses)))
    monkeypatch.setattr(pop.torch.cuda, "is_available", lambda: False)
    return seen


def write_scene(folder: Path) -> None:
    """A scene folder: old views (one without an image), a 1985 view and two modern anchors."""
    folder.mkdir()
    for name in ("old1", "old2", "new1", "new2", "mid"):
        (folder / f"{name}.jpg").write_bytes(b"jpg")
    pd.DataFrame({
        "file_key": ["old1", "old2", "gone", "mid", "new1", "new2"],
        "path": ["old1.jpg", "old2.jpg", "gone.jpg", "mid.jpg", "new1.jpg", "new2.jpg"],
        "image_path": [str(folder / "old1.jpg"), str(folder / "old2.jpg"), None, str(folder / "mid.jpg"),
                       str(folder / "new1.jpg"), str(folder / "new2.jpg")],
        "date_mid": [1900.0, 1940.0, 1920.0, 1985.0, 2005.0, 2015.0],
        "date_lo": [1895.0, 1935.0, 1915.0, 1980.0, 2004.0, 2014.0],
        "qw": [1.0, quat_z(20)[0], 1.0, 1.0, 1.0, 1.0], "qx": 0.0, "qy": 0.0, "qz": [0.0, quat_z(20)[3], 0, 0, 0, 0],
        "tx": [0.0, 1.0, 0.0, 0.0, -2.0, 2.0], "ty": 0.0, "tz": 5.0,
        "fx": 200.0, "camera_width": 400,
    }).to_parquet(folder / "views.parquet")


@pytest.mark.parametrize("argv", [["--out", "x"], ["eval"], ["train", "--out", "x"]],
                         ids=["no mode", "no output folder", "unknown mode"])
def test_main_requires_a_known_mode_and_an_output_folder(monkeypatch, argv):
    with pytest.raises(SystemExit):
        run(monkeypatch, *argv)


def test_eval_poses_old_views_with_images_against_modern_anchors(main_world, monkeypatch, tmp_path):
    write_scene(tmp_path / "scene")
    run(monkeypatch, "eval", "--scene-dir", str(tmp_path / "scene"), "--colmap-dir", str(tmp_path / "colmap"),
        "--out", str(tmp_path / "out"))
    queries, anchors = main_world["queries"], main_world["anchors"]
    assert queries["key"].tolist() == ["old1", "old2"]                   # "gone" has no image, "mid" is too late
    assert queries["name"].tolist() == ["old1.jpg", "old2.jpg"]          # its own COLMAP name, never an anchor
    assert anchors["name"].tolist() == ["new1.jpg", "new2.jpg"]
    assert main_world["colmap_dir"] == tmp_path / "colmap" and main_world["device"] == "cpu"


def test_eval_writes_poses_with_their_errors_and_the_inlier_observations(main_world, monkeypatch, tmp_path):
    write_scene(tmp_path / "scene")
    run(monkeypatch, "eval", "--scene-dir", str(tmp_path / "scene"), "--colmap-dir", str(tmp_path / "colmap"),
        "--out", str(tmp_path / "out"))
    poses = pd.read_parquet(tmp_path / "out" / "poses.parquet")
    assert poses["key"].tolist() == ["old1", "old2"]
    np.testing.assert_allclose(poses[["rot_err_deg", "centre_err", "focal_err", "image_err"]], 0.0, atol=1e-6)
    observations = np.load(tmp_path / "out" / "observations.npz")
    assert sorted(observations.files) == ["old1", "old2"] and observations["old1"].tolist() == [1, 2]


def test_old_before_moves_the_query_threshold(main_world, monkeypatch, tmp_path):
    write_scene(tmp_path / "scene")
    run(monkeypatch, "eval", "--scene-dir", str(tmp_path / "scene"), "--colmap-dir", str(tmp_path / "colmap"),
        "--out", str(tmp_path / "out"), "--old-before", "1990")
    assert main_world["queries"]["key"].tolist() == ["old1", "old2", "mid"]


def test_limit_keeps_only_the_first_queries(main_world, monkeypatch, tmp_path):
    write_scene(tmp_path / "scene")
    run(monkeypatch, "eval", "--scene-dir", str(tmp_path / "scene"), "--colmap-dir", str(tmp_path / "colmap"),
        "--out", str(tmp_path / "out"), "--old-before", "1990", "--limit", "2")
    assert main_world["queries"]["key"].tolist() == ["old1", "old2"]


def test_the_matching_and_pnp_settings_come_from_the_command_line(main_world, monkeypatch, tmp_path):
    write_scene(tmp_path / "scene")
    run(monkeypatch, "eval", "--scene-dir", str(tmp_path / "scene"), "--colmap-dir", str(tmp_path / "colmap"),
        "--out", str(tmp_path / "out"), "--anchors", "4", "--side", "640", "--lift-radius", "8",
        "--min-inliers", "25", "--min-confidence", "0.3")
    cfg = main_world["cfg"]
    assert (main_world["k"], main_world["side"], main_world["min_confidence"]) == (4, 640, 0.3)
    assert (cfg.lift_radius, cfg.min_inliers) == (8.0, 25)


def write_place(folder: Path) -> None:
    """A harvested place: three old photos (one not downloaded, one too late) and modern photos of models 2 and 5."""
    folder.mkdir()
    pd.DataFrame({"file_key": ["p1", "p2", "p3"], "image": ["old/p1.jpg", "old/p2.jpg", "old/p3.jpg"],
                  "downloaded": [1, 0, 1], "date_hi": [1930.0, 1920.0, 1975.0]}).to_parquet(folder / "old_photos.parquet")
    pd.DataFrame({"bucket_path": ["commons/X/0/pictures/A B.jpg", "commons/X/0/pictures/C.jpg", "commons/Y/D E.jpg"],
                  "image": ["modern/a.jpg", "modern/c.jpg", "modern/d.jpg"],
                  "model": [5, 5, 2]}).to_parquet(folder / "modern.parquet")


def test_place_poses_downloaded_old_photos_against_modern_photos_named_like_colmap(main_world, monkeypatch, tmp_path):
    place = tmp_path / "537"
    write_place(place)
    run(monkeypatch, "place", "--place-dir", str(place), "--colmap-dir", str(tmp_path / "colmap"),
        "--out", str(tmp_path / "out"))
    assert main_world["queries"]["key"].tolist() == ["p1"]
    assert main_world["queries"]["image"].tolist() == [str(place / "old/p1.jpg")]
    assert main_world["anchors"]["name"].tolist() == ["commons/X/0/pictures/A_B.jpg", "commons/X/0/pictures/C.jpg",
                                                      "commons/Y/D_E.jpg"]
    assert main_world["anchors"]["image"].iloc[0] == str(place / "modern/a.jpg")
    assert pd.read_parquet(tmp_path / "out" / "poses.parquet")["key"].tolist() == ["p1"]
    assert "rot_err_deg" not in pd.read_parquet(tmp_path / "out" / "poses.parquet")


def test_place_fetches_the_model_of_most_modern_photos_when_no_colmap_folder_is_given(main_world, monkeypatch, tmp_path):
    place = tmp_path / "537"
    write_place(place)
    fetched = []

    def fake_fetch(scene_id, model, dest):
        fetched.append((scene_id, model, dest))
        return tmp_path / "fetched"

    monkeypatch.setattr(pop, "fetch_colmap", fake_fetch)
    run(monkeypatch, "place", "--place-dir", str(place), "--out", str(tmp_path / "out"), "--old-before", "1980")
    assert fetched == [(537, 5, Path("data/megascenes/reconstruct/000/537/colmap/5"))]
    assert main_world["colmap_dir"] == tmp_path / "fetched"
    assert main_world["queries"]["key"].tolist() == ["p1", "p3"]
