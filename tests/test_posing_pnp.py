"""Unit tests for ``timemachine.posing.pnp``: posing a photo in a COLMAP model by PnP on matched anchor points.

Covered, each on small synthetic inputs (no real model, no LoFTR weights, no GPU):

* ``read_observations``: parsing the 2D keypoints of a hand-built COLMAP ``images.bin`` (name filter,
  keypoints without a 3D point dropped, images with no keypoints, non-ASCII names);
* ``lift``: anchor pixel -> nearest keypoint's 3D point id within a radius (outside the radius, empty inputs);
* ``LoFTRMatcher``: the resize-to-multiples-of-8 preprocessing and the confidence filter and rescaling of the
  matches, with ``kornia.feature.LoFTR`` replaced by a fake model;
* ``rotation_to_qvec``, ``PnPConfig`` / ``PoseResult`` defaults;
* ``_ransac`` and ``refine_focal``: a known camera recovered from exact projections; degenerate input and
  OpenCV failures fall back instead of raising;
* ``solve_pose``: focal and pose recovered from a synthetic scene with outliers, and every rejection reason
  (too few pairs, RANSAC failure, too few inliers, one anchor only, low inlier ratio);
* ``pose_query``: the glue from a matcher to ``solve_pose`` (downscaled anchors rescaled to COLMAP pixels,
  unmatched pixels and point ids missing from the model dropped, unique inlier point ids).

Runs in the core environment (``.venv``: numpy, scipy, opencv, kornia, torch) on CPU.
"""
import struct

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2", reason="posing.pnp needs opencv (core environment)")
pytest.importorskip("kornia", reason="posing.pnp's matcher needs kornia (core environment)")

import torch  # noqa: E402

from timemachine.data.cameras import quat_to_rotmat  # noqa: E402
from timemachine.posing import pnp  # noqa: E402
from timemachine.posing.pnp import (  # noqa: E402
    LoFTRMatcher, Observations, PnPConfig, PoseResult, lift, pose_query, read_observations, refine_focal,
    rotation_to_qvec, solve_pose,
)

W, H, F = 640, 480, 640.0                       # query camera: 640x480, focal = longest side
Q_TRUE = np.array([0.99, 0.05, -0.08, 0.03]) / np.linalg.norm([0.99, 0.05, -0.08, 0.03])
T_TRUE = np.array([0.2, -0.1, 0.5])
FAST = dict(iterations=300)                     # RANSAC converges long before this on clean synthetic data


# ----------------------------------------------------------------------------- synthetic data
def images_bin(images: list[tuple[int, str, list[tuple[float, float, int]]]]) -> bytes:
    """A COLMAP ``images.bin``: (image_id, name, [(x, y, point3D_id), ...]) per image."""
    out = struct.pack("<Q", len(images))
    for image_id, name, points in images:
        out += struct.pack("<I7dI", image_id, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1) + name.encode() + b"\x00"
        out += struct.pack("<Q", len(points))
        for x, y, pid in points:
            out += struct.pack("<ddq", x, y, pid)
    return out


def intrinsics(focal: float = F, width: int = W, height: int = H) -> np.ndarray:
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]], dtype=np.float64)


def project(world: np.ndarray, R: np.ndarray, t: np.ndarray, K: np.ndarray) -> np.ndarray:
    cam = world @ R.T + t
    uvw = cam @ K.T
    return uvw[:, :2] / uvw[:, 2:]


def synthetic_scene(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``n`` world points that the true query camera sees inside its image, and their exact projections."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(4, 9, size=n)
    cam = np.c_[rng.uniform(-1, 1, size=(n, 2)) * [3.0, 2.0] * z[:, None] / 6, z]
    R = quat_to_rotmat(Q_TRUE)
    world = (cam - T_TRUE) @ R                  # R^T (x_cam - t)
    return world, project(world, R, T_TRUE, intrinsics())


def with_outliers(pts2d: np.ndarray, n_outliers: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noisy = pts2d + rng.normal(scale=0.3, size=pts2d.shape)
    noisy[:n_outliers] = rng.uniform([0, 0], [W, H], size=(n_outliers, 2))
    return noisy


# ----------------------------------------------------------------------------- read_observations
def test_read_observations_returns_the_keypoints_with_a_3d_point_of_every_image():
    data = images_bin([(1, "commons/S/0/pictures/a.jpg", [(1.5, 2.5, 7), (3.0, 4.0, -1), (5.0, 6.0, 9)]),
                       (2, "commons/S/0/pictures/b.jpg", [(10.0, 20.0, 11)])])
    obs = read_observations(data)
    assert set(obs) == {"commons/S/0/pictures/a.jpg", "commons/S/0/pictures/b.jpg"}
    np.testing.assert_array_equal(obs["commons/S/0/pictures/a.jpg"].xy, [[1.5, 2.5], [5.0, 6.0]])
    np.testing.assert_array_equal(obs["commons/S/0/pictures/a.jpg"].pid, [7, 9])
    np.testing.assert_array_equal(obs["commons/S/0/pictures/b.jpg"].pid, [11])


def test_read_observations_keeps_only_the_requested_names_but_still_walks_past_the_others():
    data = images_bin([(1, "a.jpg", [(1.0, 1.0, 1)] * 3), (2, "b.jpg", [(2.0, 2.0, 2)]), (3, "c.jpg", [])])
    obs = read_observations(data, names={"b.jpg"})
    assert list(obs) == ["b.jpg"]
    np.testing.assert_array_equal(obs["b.jpg"].xy, [[2.0, 2.0]])


def test_read_observations_of_an_image_without_keypoints_is_empty_with_the_right_shapes():
    obs = read_observations(images_bin([(1, "a.jpg", []), (2, "b.jpg", [(1.0, 1.0, -1)])]))
    for name in ("a.jpg", "b.jpg"):
        assert obs[name].xy.shape == (0, 2) and obs[name].pid.shape == (0,)


def test_read_observations_decodes_non_ascii_names_and_returns_writable_int64_ids():
    obs = read_observations(images_bin([(1, "Café_Notre-Dame.jpg", [(0.0, 0.0, 3)])]))
    pid = obs["Café_Notre-Dame.jpg"].pid
    assert pid.dtype == np.int64 and pid.flags.writeable       # copied out of the read-only byte buffer


def test_read_observations_with_an_empty_name_set_returns_nothing():
    assert read_observations(images_bin([(1, "a.jpg", [(0.0, 0.0, 3)])]), names=set()) == {}


# ----------------------------------------------------------------------------- lift
def test_lift_returns_the_point_id_of_the_nearest_keypoint_within_the_radius():
    obs = Observations(np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]]), np.array([100, 200, 300]))
    pids = lift(np.array([[1.0, 1.0], [9.0, 0.5], [21.0, -1.0]]), obs, radius=4.0)
    np.testing.assert_array_equal(pids, [100, 200, 300])
    assert pids.dtype == np.int64


def test_lift_marks_anchor_pixels_farther_than_the_radius_with_minus_one():
    obs = Observations(np.array([[0.0, 0.0]]), np.array([5]))
    np.testing.assert_array_equal(lift(np.array([[3.0, 0.0], [5.0, 0.0]]), obs, radius=4.0), [5, -1])


@pytest.mark.parametrize("anchor_xy, obs", [
    (np.array([[1.0, 2.0], [3.0, 4.0]]), Observations(np.empty((0, 2)), np.empty(0, dtype=np.int64))),
    (np.empty((0, 2)), Observations(np.array([[1.0, 2.0]]), np.array([5]))),
], ids=["no keypoints", "no anchor pixels"])
def test_lift_with_empty_inputs_finds_nothing(anchor_xy, obs):
    pids = lift(anchor_xy, obs, radius=4.0)
    assert pids.shape == (len(anchor_xy),) and (pids == -1).all() and pids.dtype == np.int64


# ----------------------------------------------------------------------------- LoFTRMatcher
class FakeLoFTR:
    """Stands in for ``kornia.feature.LoFTR``: returns fixed matches and records the tensors it was given."""

    def __init__(self, pretrained=None):
        self.pretrained, self.inputs = pretrained, []

    def eval(self):
        return self

    def to(self, device):
        self.device = device
        return self

    def __call__(self, batch):
        self.inputs.append(batch)
        return {"keypoints0": torch.tensor([[8.0, 4.0], [16.0, 8.0], [0.0, 0.0]]),
                "keypoints1": torch.tensor([[2.0, 2.0], [4.0, 4.0], [6.0, 6.0]]),
                "confidence": torch.tensor([0.9, 0.5, 0.1])}


@pytest.fixture
def matcher(monkeypatch):
    monkeypatch.setattr("kornia.feature.LoFTR", FakeLoFTR)
    return LoFTRMatcher(device="cpu", size=64, min_confidence=0.5)


def test_loftr_matcher_loads_the_outdoor_weights_in_eval_mode_on_the_device(matcher):
    assert matcher.model.pretrained == "outdoor" and matcher.model.device == "cpu"


def test_loftr_prepare_resizes_the_longest_side_to_the_size_in_multiples_of_eight(matcher):
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    image[..., 0] = 255                                         # pure red -> gray 76/255
    tensor, factor = matcher._prepare(image)
    assert tuple(tensor.shape) == (1, 1, 32, 64) and tensor.dtype == torch.float32
    assert tensor.max().item() == pytest.approx(76 / 255, abs=1 / 255)
    np.testing.assert_allclose(factor, [200 / 64, 100 / 32])


def test_loftr_prepare_never_shrinks_a_side_below_eight_pixels(matcher):
    tensor, factor = matcher._prepare(np.zeros((4, 400, 3), dtype=np.uint8))
    assert tuple(tensor.shape) == (1, 1, 8, 64)
    np.testing.assert_allclose(factor, [400 / 64, 4 / 8])


def test_loftr_matches_keep_confident_pairs_in_input_pixel_coordinates(matcher):
    k0, k1, conf = matcher(np.zeros((100, 200, 3), dtype=np.uint8), np.zeros((64, 64, 3), dtype=np.uint8))
    np.testing.assert_allclose(conf, [0.9, 0.5])                # the 0.1 match is dropped
    np.testing.assert_allclose(k0, [[8.0 * 200 / 64, 4.0 * 100 / 32], [16.0 * 200 / 64, 8.0 * 100 / 32]])
    np.testing.assert_allclose(k1, [[2.0, 2.0], [4.0, 4.0]])  # already at 64 px: factor 1
    assert k0.dtype == k1.dtype == np.float64
    batch = matcher.model.inputs[0]
    assert set(batch) == {"image0", "image1"} and tuple(batch["image1"].shape) == (1, 1, 64, 64)


# ----------------------------------------------------------------------------- small helpers
@pytest.mark.parametrize("R, qvec", [
    (np.eye(3), [1.0, 0.0, 0.0, 0.0]),
    (np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]),
], ids=["identity", "90 degrees about z"])
def test_rotation_to_qvec_returns_colmap_w_x_y_z_order(R, qvec):
    np.testing.assert_allclose(rotation_to_qvec(R), qvec, atol=1e-12)


def test_rotation_to_qvec_inverts_the_colmap_quaternion_to_matrix_conversion():
    q = rotation_to_qvec(quat_to_rotmat(Q_TRUE))
    np.testing.assert_allclose(q * np.sign(q[0]), Q_TRUE, atol=1e-12)


def test_pnp_config_defaults_search_focals_around_the_longest_side():
    cfg = PnPConfig()
    assert 1.0 in cfg.focal_factors and list(cfg.focal_factors) == sorted(cfg.focal_factors)
    assert cfg.min_inliers > 0 and 0 < cfg.min_inlier_ratio < 1 and cfg.min_inlier_anchors >= 1


def test_a_default_pose_result_has_no_pose_and_fresh_arrays():
    a, b = PoseResult(False), PoseResult(False)
    assert np.isnan(a.qvec).all() and a.qvec.shape == (4,) and np.isnan(a.tvec).all() and a.tvec.shape == (3,)
    assert np.isnan(a.focal) and np.isnan(a.median_error) and a.inlier_index.dtype == np.int64
    a.qvec[0] = 1.0
    assert np.isnan(b.qvec[0])                                  # not a shared default


# ----------------------------------------------------------------------------- _ransac / refine_focal
def test_ransac_recovers_the_camera_and_flags_the_outliers():
    world, px = synthetic_scene(120)
    pts2d = with_outliers(px, 20)
    count, rvec, tvec, inliers = pnp._ransac(world, pts2d, intrinsics(), 5.0, 300)
    assert count == len(inliers) and 95 <= count <= 100
    assert not np.isin(np.arange(20), inliers).any()
    np.testing.assert_allclose(tvec[:, 0], T_TRUE, atol=0.02)


def test_ransac_on_degenerate_pairs_returns_no_pose_instead_of_raising():
    rng = np.random.default_rng(0)
    count, rvec, tvec, inliers = pnp._ransac(np.ones((30, 3)), rng.uniform(0, 100, (30, 2)), intrinsics(), 5.0, 50)
    assert count == 0 and rvec is None and tvec is None and len(inliers) == 0


def test_ransac_turns_an_opencv_error_into_no_pose(monkeypatch):
    def broken(*args, **kwargs):
        raise cv2.error("degenerate")

    monkeypatch.setattr(cv2, "solvePnPRansac", broken)
    assert pnp._ransac(np.zeros((10, 3)), np.zeros((10, 2)), intrinsics(), 5.0, 50)[0] == 0


def test_refine_focal_moves_a_wrong_focal_guess_to_the_true_focal():
    world, px = synthetic_scene(100)
    guess = 0.85 * F
    _, rvec, tvec = cv2.solvePnP(world, px, intrinsics(guess), None, flags=cv2.SOLVEPNP_SQPNP)
    focal, rvec2, tvec2 = refine_focal(world, px, W, H, guess, rvec, tvec)
    assert focal == pytest.approx(F, rel=1e-3)
    np.testing.assert_allclose(np.asarray(tvec2).ravel(), T_TRUE, atol=1e-3)


@pytest.mark.parametrize("new_focal", [10_000.0, 1.0, float("nan")], ids=["too long", "too short", "nan"])
def test_refine_focal_keeps_the_guess_when_the_refined_focal_is_implausible(monkeypatch, new_focal):
    rvec, tvec = np.zeros((3, 1)), np.ones((3, 1))

    def calibrate(objects, images, size, K, dist, rvecs, tvecs, flags):
        return 0.1, np.diag([new_focal, new_focal, 1.0]), dist, [rvec * 2], [tvec * 2]

    monkeypatch.setattr(cv2, "calibrateCamera", calibrate)
    focal, r, t = refine_focal(np.zeros((10, 3)), np.zeros((10, 2)), W, H, 500.0, rvec, tvec)
    assert focal == 500.0 and r is rvec and t is tvec


def test_refine_focal_keeps_the_guess_when_opencv_fails(monkeypatch):
    def broken(*args, **kwargs):
        raise cv2.error("ill-conditioned")

    monkeypatch.setattr(cv2, "calibrateCamera", broken)
    rvec, tvec = np.zeros((3, 1)), np.ones((3, 1))
    assert refine_focal(np.zeros((10, 3)), np.zeros((10, 2)), W, H, 500.0, rvec, tvec) == (500.0, rvec, tvec)


# ----------------------------------------------------------------------------- solve_pose
@pytest.fixture(scope="module")
def solved():
    """The synthetic scene posed once: 300 pairs over 3 anchors, the first 60 of them gross outliers."""
    world, px = synthetic_scene(300)
    pts2d = with_outliers(px, 60)
    anchors = np.arange(300) % 3
    return solve_pose(pts2d, world, anchors, W, H, PnPConfig(**FAST))


def test_solve_pose_recovers_the_unknown_focal_length(solved):
    assert solved.ok and solved.reason == ""
    assert solved.focal == pytest.approx(F, rel=0.01)


def test_solve_pose_recovers_the_colmap_world_to_camera_pose(solved):
    np.testing.assert_allclose(solved.qvec * np.sign(solved.qvec[0]), Q_TRUE, atol=2e-3)
    np.testing.assert_allclose(solved.tvec, T_TRUE, atol=0.01)


def test_solve_pose_keeps_the_true_pairs_and_rejects_the_outliers(solved):
    assert solved.n_pairs == 300 and solved.n_inliers == len(solved.inlier_index)
    assert not np.isin(np.arange(60), solved.inlier_index).any()
    assert solved.n_inliers >= 235 and solved.inlier_anchors == 3
    assert solved.median_error < 1.0 and solved.inlier_index.dtype == np.int64


def test_solve_pose_refines_from_a_finer_focal_when_it_beats_the_grid(monkeypatch):
    """The grid's best focal (640) is searched again at x0.88..x1.12; a finer one with more inliers wins."""
    real_ransac, real_refine, refined_from = pnp._ransac, pnp.refine_focal, []

    def ransac(pts3d, pts2d, K, threshold, iterations):     # real poses, but inlier counts peak at 600 px
        _, rvec, tvec, inliers = real_ransac(pts3d, pts2d, K, threshold, iterations)
        return int(1000 - abs(K[0, 0] - 600)), rvec, tvec, inliers

    def refine(pts3d, pts2d, width, height, focal, rvec, tvec):
        refined_from.append(focal)
        return real_refine(pts3d, pts2d, width, height, focal, rvec, tvec)

    monkeypatch.setattr(pnp, "_ransac", ransac)
    monkeypatch.setattr(pnp, "refine_focal", refine)
    world, px = synthetic_scene(100)
    solve_pose(px, world, np.arange(100) % 3, W, H, PnPConfig(focal_rounds=1, **FAST))
    assert refined_from == [pytest.approx(0.94 * F)]


def test_solve_pose_with_fewer_pairs_than_min_inliers_fails_without_solving():
    world, px = synthetic_scene(5)
    result = solve_pose(px, world, np.zeros(5, dtype=int), W, H, PnPConfig(min_inliers=40))
    assert not result.ok and result.reason == "5 2D-3D pairs" and result.n_pairs == 5
    assert np.isnan(result.focal)


def test_solve_pose_fails_when_ransac_finds_no_pose_at_any_focal(monkeypatch):
    monkeypatch.setattr(pnp, "_ransac", lambda *args: (0, None, None, np.empty(0, dtype=int)))
    world, px = synthetic_scene(50)
    result = solve_pose(px, world, np.zeros(50, dtype=int), W, H, PnPConfig(min_inliers=10))
    assert not result.ok and result.reason == "RANSAC found no pose" and result.n_pairs == 50


def test_solve_pose_rejects_a_pose_with_too_few_inliers():
    world, px = synthetic_scene(100)
    pts2d = with_outliers(px, 40)
    result = solve_pose(pts2d, world, np.arange(100) % 3, W, H, PnPConfig(min_inliers=80, **FAST))
    assert not result.ok and result.reason == f"{result.n_inliers} inliers" and result.n_inliers < 80


def test_solve_pose_rejects_a_pose_supported_by_a_single_anchor():
    world, px = synthetic_scene(100)
    result = solve_pose(px, world, np.zeros(100, dtype=int), W, H, PnPConfig(**FAST))
    assert not result.ok and result.reason == "inliers from 1 anchor(s)" and result.inlier_anchors == 1
    assert result.focal == pytest.approx(F, rel=0.01)          # the pose itself is still reported


def test_solve_pose_rejects_a_pose_with_a_low_inlier_ratio():
    world, px = synthetic_scene(100)
    pts2d = with_outliers(px, 30)
    result = solve_pose(pts2d, world, np.arange(100) % 3, W, H, PnPConfig(min_inlier_ratio=0.9, **FAST))
    assert not result.ok and result.reason == f"inlier ratio {result.n_inliers / 100:.2f}"


# ----------------------------------------------------------------------------- pose_query
class FakeMatcher:
    """Matches the query to anchor ``a`` (told apart by the value of the anchor image) with known pairs."""

    def __init__(self, pairs: dict[int, tuple[np.ndarray, np.ndarray]]):
        self.pairs, self.calls = pairs, 0

    def __call__(self, query, image):
        self.calls += 1
        q_xy, a_xy = self.pairs[int(image[0, 0, 0])]
        return q_xy, a_xy, np.ones(len(q_xy))


def anchor_setup(world: np.ndarray, pids: np.ndarray, anchor: int, rng) -> tuple:
    """One anchor camera seeing ``world``: its (downscaled) image, observations and the matcher's pairs."""
    R = quat_to_rotmat(np.array([1.0, 0.02 * anchor, -0.03, 0.01]) / np.linalg.norm([1.0, 0.02 * anchor, -0.03, 0.01]))
    t = T_TRUE + np.array([0.3 * (anchor - 1), 0.05, 0.1])
    colmap_xy = project(world, R, t, intrinsics())             # anchor's COLMAP camera: 640x480
    image = np.full((240, 320, 3), anchor, dtype=np.uint8)      # the anchor image is cached at half size
    obs = Observations(colmap_xy, pids)
    query_xy = project(world, quat_to_rotmat(Q_TRUE), T_TRUE, intrinsics())
    stray_q = rng.uniform([0, 0], [W, H], size=(5, 2))          # matches to anchor pixels far from any keypoint
    stray_a = np.full((5, 2), -1000.0)
    pairs = (np.r_[query_xy, stray_q], np.r_[colmap_xy / 2.0, stray_a])
    return (image, obs, (W, H)), pairs


@pytest.fixture(scope="module")
def query_scene():
    world, _ = synthetic_scene(150, seed=3)
    rng = np.random.default_rng(4)
    pids = np.arange(150, dtype=np.int64) * 10 + 7             # sorted, with gaps
    p3d_ids, p3d_xyz = pids[:-10], world[:-10]                  # the last 10 points are not in the model
    anchors, pairs = [], {}
    for a, rows in enumerate((slice(0, 80), slice(70, 150))):
        anchor, pair = anchor_setup(world[rows], pids[rows], a, rng)
        anchors.append(anchor)
        pairs[a] = pair
    return np.zeros((H, W, 3), dtype=np.uint8), anchors, pairs, p3d_ids, p3d_xyz


def test_pose_query_poses_the_query_from_downscaled_anchors(query_scene):
    query, anchors, pairs, p3d_ids, p3d_xyz = query_scene
    matcher = FakeMatcher(pairs)
    result = pose_query(query, anchors, matcher, p3d_ids, p3d_xyz, PnPConfig(min_inliers=40, **FAST))
    assert matcher.calls == 2 and result.ok, result.reason
    assert result.focal == pytest.approx(F, rel=0.01)
    np.testing.assert_allclose(result.tvec, T_TRUE, atol=0.01)
    assert result.inlier_anchors == 2


def test_pose_query_drops_unmatched_pixels_and_points_missing_from_the_model(query_scene):
    query, anchors, pairs, p3d_ids, p3d_xyz = query_scene
    result = pose_query(query, anchors, FakeMatcher(pairs), p3d_ids, p3d_xyz, PnPConfig(min_inliers=40, **FAST))
    # 80 + 80 lifted pairs (stray pixels lift to nothing), minus the 10 points of the second anchor not in the model
    assert result.n_pairs == 150


def test_pose_query_reports_the_unique_model_point_ids_of_the_inliers(query_scene):
    query, anchors, pairs, p3d_ids, p3d_xyz = query_scene
    result = pose_query(query, anchors, FakeMatcher(pairs), p3d_ids, p3d_xyz, PnPConfig(min_inliers=40, **FAST))
    assert len(result.inlier_pids) == len(np.unique(result.inlier_pids))
    assert set(result.inlier_pids) <= set(p3d_ids)
    assert len(result.inlier_pids) >= 135                       # the 10 shared points count once


def test_pose_query_without_any_match_fails_with_empty_inlier_ids(query_scene):
    query, anchors, _, p3d_ids, p3d_xyz = query_scene
    empty = {a: (np.empty((0, 2)), np.empty((0, 2))) for a in range(2)}
    result = pose_query(query, anchors, FakeMatcher(empty), p3d_ids, p3d_xyz, PnPConfig())
    assert not result.ok and result.reason == "0 2D-3D pairs" and len(result.inlier_pids) == 0


def test_pose_query_without_anchors_fails_cleanly(query_scene):
    query, _, _, p3d_ids, p3d_xyz = query_scene
    result = pose_query(query, [], FakeMatcher({}), p3d_ids, p3d_xyz, PnPConfig())
    assert not result.ok and result.n_pairs == 0
