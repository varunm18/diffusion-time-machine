"""Unit tests for ``scripts/recon/path_splats.py``: 3D Gaussian splats of a generated camera path.

Covered, function by function:

* ``similarity``: recovers a known scale, rotation and translation from two sets of cameras (and the rotation is
  proper);
* ``aligned_cloud``: VGGT's points moved into the path's world, the camera alignment error (0 for an exact
  similarity, relative to the path's extent otherwise), the least confident pixels dropped, the pixel footprint in
  path units, and the cap on the number of points (points, colours and footprints drawn together);
* ``vggt_points``: the checkpoint found in the Hugging Face snapshots and loaded, ``VGGT_OMEGA_ROOT`` put on the
  import path, every pixel unprojected through its depth with VGGT's intrinsics and camera-to-world;
* ``ssim_loss`` (0 for identical images, symmetric, larger for more different ones);
* ``fit_splats``: the initial Gaussians (positions, isotropic log sizes, identity rotations, opacity 0.5, colours),
  one view per step in turn, colours fitted towards the frames, training-view PSNR, detached results;
* ``write_splat_ply`` / ``write_point_ply``: the 3DGS PLY fields (SH DC colour, normalised quaternions) and the
  coloured point cloud (colours clipped to [0, 1]), read back with plyfile;
* ``look_at`` and ``novel_path``: OpenCV cameras that look at the target; the path's length, its overshoot along
  the end segments, its keyframe spacing and its sway along the up direction.

``main`` is not tested: it puts every tensor on "cuda" (it is a single-GPU job), and its per-date alignment is
``aligned_cloud``. VGGT-Omega and gsplat are never loaded: ``vggt_omega`` and ``gsplat`` are small stand-in modules
put into ``sys.modules`` for the tests that need them. The script runs in ``external/recon_env``, which has no
pytest; these tests run in MVGenMaster's environment (torch, numpy, PIL, plyfile), from its checkout, on the CPU.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

plyfile = pytest.importorskip("plyfile", reason="needs plyfile (MVGenMaster's or the recon environment)")

from tests.helpers import load_script  # noqa: E402

script = load_script("recon/path_splats")


def cameras(centres, rotations=None) -> np.ndarray:
    """Camera-to-world matrices ``[n, 4, 4]`` at ``centres``, with ``rotations`` (identity by default)."""
    centres = np.asarray(centres, dtype=np.float64)
    c2w = np.repeat(np.eye(4)[None], len(centres), axis=0)
    c2w[:, :3, 3] = centres
    if rotations is not None:
        c2w[:, :3, :3] = rotations
    return c2w


def transformed(c2w: np.ndarray, s: float, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """The same cameras after the similarity ``x -> s R x + t`` of the world."""
    out = c2w.copy()
    out[:, :3, :3] = R @ c2w[:, :3, :3]
    out[:, :3, 3] = s * c2w[:, :3, 3] @ R.T + t
    return out


S0, R0, T0 = 2.5, Rotation.from_euler("xyz", [20, -35, 70], degrees=True).as_matrix(), np.array([1.0, -2.0, 0.5])


def random_cameras(n: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return cameras(rng.normal(size=(n, 3)), Rotation.random(n, random_state=seed).as_matrix())


# ----------------------------------------------------------------------------- similarity
def test_similarity_recovers_a_known_scale_rotation_and_translation():
    src = random_cameras()
    s, R, t = script.similarity(src, transformed(src, S0, R0, T0))
    assert s == pytest.approx(S0)
    np.testing.assert_allclose(R, R0, atol=1e-10)
    np.testing.assert_allclose(t, T0, atol=1e-10)


def test_similarity_of_cameras_onto_themselves_is_the_identity():
    src = random_cameras(seed=3)
    s, R, t = script.similarity(src, src)
    assert s == pytest.approx(1.0)
    np.testing.assert_allclose(R, np.eye(3), atol=1e-10)
    np.testing.assert_allclose(t, 0.0, atol=1e-10)


def test_similarity_gives_a_proper_rotation():
    src, dst = random_cameras(seed=1), random_cameras(seed=2)          # unrelated cameras: a best fit only
    _, R, _ = script.similarity(src, dst)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-10)
    assert np.linalg.det(R) == pytest.approx(1.0)


# ----------------------------------------------------------------------------- aligned_cloud
N, H, W = 3, 4, 5


def vggt_cloud(seed: int = 0) -> dict:
    """What vggt_points returns, for N frames of H x W: cameras, points, colours that number the pixels, confidence."""
    rng = np.random.default_rng(seed)
    c2w = cameras([[0, 0, 0], [1, 0, 0], [2, 0.5, 0]], Rotation.random(N, random_state=seed).as_matrix())
    index = np.arange(N * H * W, dtype=np.float64).reshape(N, H, W)
    return {"c2w": c2w, "points": rng.normal(size=(N, H, W, 3)), "rgb": np.stack([index, -index, index], -1),
            "conf": rng.random((N, H, W)), "depth": 1 + rng.random((N, H, W)),
            "K": np.repeat(np.diag([10.0, 12.0, 1.0])[None], N, 0), "hw": (H, W)}


def test_aligned_cloud_moves_vggts_points_into_the_paths_world():
    v = vggt_cloud()
    pts, rgb, foot, s, err = script.aligned_cloud(v, transformed(v["c2w"], S0, R0, T0), 0.0, 10**6,
                                                  np.random.default_rng(0))
    assert s == pytest.approx(S0) and err == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(pts, (S0 * v["points"] @ R0.T + T0).reshape(-1, 3), atol=1e-10)
    np.testing.assert_array_equal(rgb, v["rgb"].reshape(-1, 3))


def test_the_alignment_error_is_the_mean_centre_distance_relative_to_the_paths_extent():
    v = vggt_cloud()
    path = transformed(v["c2w"], 1.0, np.eye(3), np.zeros(3))
    path[2, :3, 3] += [0.0, 0.0, 0.3]                       # one path camera off the similarity
    _, _, _, _, err = script.aligned_cloud(v, path, 0.0, 10**6, np.random.default_rng(0))
    s, R, t = script.similarity(v["c2w"], path)
    moved = s * v["c2w"][:, :3, 3] @ R.T + t
    extent = np.linalg.norm(np.ptp(path[:, :3, 3], 0))
    assert err == pytest.approx(np.linalg.norm(moved - path[:, :3, 3], axis=1).mean() / extent) and err > 0


def test_the_least_confident_pixels_are_dropped():
    v = vggt_cloud()
    v["conf"] = np.arange(N * H * W, dtype=np.float64).reshape(N, H, W)
    pts, rgb, foot, _, _ = script.aligned_cloud(v, v["c2w"], 0.25, 10**6, np.random.default_rng(0))
    kept = rgb[:, 0].astype(int)
    assert kept.min() == np.ceil(0.25 * (N * H * W - 1)) and len(kept) == len(pts) == len(foot) == 45


def test_the_footprint_is_depth_over_focal_in_path_units():
    v = vggt_cloud()
    _, rgb, foot, s, _ = script.aligned_cloud(v, transformed(v["c2w"], S0, R0, T0), 0.0, 10**6,
                                              np.random.default_rng(0))
    np.testing.assert_allclose(foot, (S0 * v["depth"] / 10.0).reshape(-1), rtol=1e-10)


def test_at_most_max_points_are_kept_with_their_own_colours_and_footprints():
    v = vggt_cloud()
    path = transformed(v["c2w"], S0, R0, T0)
    every, _, every_foot, _, _ = script.aligned_cloud(v, path, 0.0, 10**6, np.random.default_rng(0))
    pts, rgb, foot, _, _ = script.aligned_cloud(v, path, 0.0, 7, np.random.default_rng(0))
    index = rgb[:, 0].astype(int)
    assert len(pts) == 7 and len(set(index)) == 7
    np.testing.assert_allclose(pts, every[index])
    np.testing.assert_allclose(foot, every_foot[index])


def test_the_draw_of_points_follows_the_generator():
    v = vggt_cloud()
    first = script.aligned_cloud(v, v["c2w"], 0.0, 5, np.random.default_rng(4))[1]
    again = script.aligned_cloud(v, v["c2w"], 0.0, 5, np.random.default_rng(4))[1]
    np.testing.assert_array_equal(first, again)


# ----------------------------------------------------------------------------- vggt_points
class FakeVGGT(torch.nn.Module):
    """VGGT-Omega's output for [1, N, 3, H, W] images: depth of 2 times a learned gain, confidence by pixel."""

    seen: list = []

    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, images):
        FakeVGGT.seen.append(tuple(images.shape))
        n, _, h, w = images.shape[1:]
        depth = (2.0 * self.gain).expand(1, n, h, w, 1)
        conf = torch.arange(n * h * w, dtype=torch.float32).reshape(1, n, h, w)
        return {"images": images, "pose_enc": torch.arange(n, dtype=torch.float32)[None, :, None].repeat(1, 1, 9),
                "depth": depth, "depth_conf": conf}


def fake_cameras(pose_enc, hw):
    """World-to-camera: identity rotations, camera k at x = k; intrinsics fx 10, fy 20, principal point centred."""
    n, (h, w) = pose_enc.shape[1], hw
    ext = torch.zeros(1, n, 3, 4)
    ext[..., :3, :3] = torch.eye(3)
    ext[..., 0, 3] = -pose_enc[0, :, 0]
    K = torch.tensor([[10.0, 0, w / 2], [0, 20.0, h / 2], [0, 0, 1]]).expand(1, n, 3, 3)
    return ext, K


@pytest.fixture
def vggt(tmp_path, monkeypatch) -> dict:
    """Stand-in vggt_omega modules, a checkpoint (gain 1.5) in a snapshot folder, and two 6 x 8 frames."""
    FakeVGGT.seen = []
    loaded = []

    def load_and_preprocess_images(paths, image_resolution):
        loaded.append((list(paths), image_resolution))
        return torch.stack([torch.from_numpy(np.asarray(Image.open(p), dtype=np.float32) / 255).permute(2, 0, 1)
                            for p in paths])

    modules = {name: types.ModuleType(name) for name in
               ("vggt_omega", "vggt_omega.models", "vggt_omega.utils", "vggt_omega.utils.load_fn",
                "vggt_omega.utils.pose_enc")}
    modules["vggt_omega.models"].VGGTOmega = FakeVGGT
    modules["vggt_omega.utils.load_fn"].load_and_preprocess_images = load_and_preprocess_images
    modules["vggt_omega.utils.pose_enc"].encoding_to_camera = fake_cameras
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    snapshots = tmp_path / "snapshots"
    (snapshots / "abc123").mkdir(parents=True)
    torch.save({"gain": torch.tensor(1.5)}, snapshots / "abc123" / script.CKPT_NAME)
    monkeypatch.setattr(script, "HF_SNAPSHOTS", snapshots)
    monkeypatch.delenv("VGGT_OMEGA_ROOT", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    frames = []
    for k in range(2):
        path = tmp_path / f"frame_{k:02d}.png"
        Image.fromarray(np.full((6, 8, 3), (50 * (k + 1), 0, 255), dtype=np.uint8)).save(path)
        frames.append(path)
    return {"frames": frames, "loaded": loaded}


def test_vggt_points_loads_the_snapshots_checkpoint_and_the_frames_at_512(vggt):
    v = script.vggt_points(vggt["frames"], "cpu")
    assert vggt["loaded"] == [([str(f) for f in vggt["frames"]], 512)]
    assert FakeVGGT.seen == [(1, 2, 3, 6, 8)]                       # one batch of the frames
    np.testing.assert_allclose(v["depth"], 3.0)                     # 2 x the checkpoint's gain of 1.5
    assert v["hw"] == (6, 8)


def test_vggt_points_unprojects_every_pixel_through_its_depth_and_camera(vggt):
    v = script.vggt_points(vggt["frames"], "cpu")
    assert v["points"].shape == (2, 6, 8, 3)
    for k in range(2):
        for row, col in ((0, 0), (5, 7), (2, 3)):
            x = (col + 0.5 - 4) / 10 * 3.0 + k                      # camera k sits at x = k
            y = (row + 0.5 - 3) / 20 * 3.0
            np.testing.assert_allclose(v["points"][k, row, col], [x, y, 3.0], atol=1e-6)


def test_vggt_points_returns_cameras_colours_and_confidence(vggt):
    v = script.vggt_points(vggt["frames"], "cpu")
    np.testing.assert_allclose(v["c2w"][1], cameras([[1, 0, 0]])[0])
    np.testing.assert_allclose(v["K"][0], [[10, 0, 4], [0, 20, 3], [0, 0, 1]])
    assert v["rgb"].shape == (2, 6, 8, 3)
    np.testing.assert_allclose(v["rgb"][1, 0, 0], [100 / 255, 0, 1], atol=1e-6)
    np.testing.assert_array_equal(v["conf"].reshape(-1), np.arange(2 * 6 * 8))


def test_vggt_points_puts_vggt_omega_root_on_the_import_path(vggt, monkeypatch, tmp_path):
    monkeypatch.setenv("VGGT_OMEGA_ROOT", str(tmp_path / "vggt-omega"))
    script.vggt_points(vggt["frames"], "cpu")
    assert sys.path[0] == str(tmp_path / "vggt-omega")
    script.vggt_points(vggt["frames"], "cpu")
    assert sys.path.count(str(tmp_path / "vggt-omega")) == 1


# ----------------------------------------------------------------------------- ssim_loss
def images(seed: int = 0) -> torch.Tensor:
    return torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(seed))


def test_ssim_loss_of_an_image_with_itself_is_zero():
    a = images()
    assert float(script.ssim_loss(a, a)) == pytest.approx(0.0, abs=1e-5)


def test_ssim_loss_is_symmetric_and_grows_with_the_difference():
    a = images()
    near = (a + 0.02 * images(1)).clamp(0, 1)
    far = 1 - a
    assert float(script.ssim_loss(a, near)) == pytest.approx(float(script.ssim_loss(near, a)), rel=1e-5)
    assert 0 < float(script.ssim_loss(a, near)) < float(script.ssim_loss(a, far)) <= 2


def test_ssim_loss_carries_gradients():
    a, b = images().requires_grad_(), images(2)
    script.ssim_loss(a, b).backward()
    assert a.grad is not None and a.grad.abs().sum() > 0


# ----------------------------------------------------------------------------- fit_splats
@pytest.fixture
def gsplat(monkeypatch) -> list:
    """A stand-in gsplat whose rasterizer paints the opacity-weighted mean colour of the Gaussians everywhere.
    Returns the list of its calls."""
    calls = []

    def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, render_mode):
        calls.append({"view": viewmats.detach().clone(), "K": Ks.detach().clone(), "size": (width, height),
                      "mode": render_mode, "quat_norm": quats.norm(dim=-1).detach()})
        colour = (colors * opacities[:, None]).sum(0) / opacities.sum()
        tie = 0 * (means.sum() + quats.sum() + scales.sum())        # every parameter in the graph
        return (colour + tie).expand(1, height, width, 3), torch.ones(1, height, width, 1), {}

    module = types.ModuleType("gsplat")
    module.rasterization = rasterization
    monkeypatch.setitem(sys.modules, "gsplat", module)
    return calls


def splat_inputs(views: int = 2, value: float = 0.8):
    means = np.array([[0.0, 0, 2], [1.0, 0, 2], [0, 1.0, 3]])
    colors = np.array([[0.2, 0.2, 0.2], [0.0, 0.5, 1.0], [0.3, 0.3, 0.3]])
    sizes = np.array([0.01, 0.02, 0.04])
    imgs = torch.full((views, 3, 8, 10), value)
    viewmats = torch.eye(4).repeat(views, 1, 1)
    viewmats[:, 0, 3] = torch.arange(views, dtype=torch.float32)
    Ks = torch.tensor([[5.0, 0, 5], [0, 5.0, 4], [0, 0, 1]]).repeat(views, 1, 1)
    return means, colors, sizes, imgs, viewmats, Ks


def test_the_initial_gaussians_are_the_points_with_isotropic_sizes_and_half_opacity(gsplat):
    means, colors, sizes, imgs, viewmats, Ks = splat_inputs()
    params = script.fit_splats(means, colors, sizes, imgs, viewmats, Ks, 0, "cpu")["params"]
    np.testing.assert_allclose(params["means"].numpy(), means, rtol=1e-6)
    np.testing.assert_allclose(params["log_scales"].numpy(), np.log(sizes)[:, None].repeat(3, 1), rtol=1e-6)
    np.testing.assert_array_equal(params["quats"].numpy(), [[1, 0, 0, 0]] * 3)
    np.testing.assert_array_equal(params["opacity_logits"].sigmoid().numpy(), 0.5)
    np.testing.assert_allclose(params["colors_logit"].sigmoid().numpy(), colors.clip(0.01, 0.99), atol=1e-6)


def test_the_fitted_parameters_are_returned_without_gradients(gsplat):
    params = script.fit_splats(*splat_inputs(), 3, "cpu")["params"]
    assert not any(p.requires_grad for p in params.values())


def test_each_step_renders_one_view_in_turn_with_its_own_camera(gsplat):
    means, colors, sizes, imgs, viewmats, Ks = splat_inputs(views=2)
    script.fit_splats(means, colors, sizes, imgs, viewmats, Ks, 5, "cpu")
    steps, final = gsplat[:5], gsplat[5:]
    assert [float(c["view"][0, 0, 3]) for c in steps] == [0, 1, 0, 1, 0]
    assert [float(c["view"][0, 0, 3]) for c in final] == [0, 1]         # the training-view PSNR: every view once
    assert all(c["size"] == (10, 8) and c["mode"] == "RGB" and c["view"].shape == (1, 4, 4)
               and c["K"].shape == (1, 3, 3) for c in gsplat)
    assert all(torch.allclose(c["quat_norm"], torch.ones(3)) for c in gsplat)


def test_the_training_view_psnr_is_measured_on_every_frame(gsplat):
    means, colors, sizes, imgs, viewmats, Ks = splat_inputs(views=3)
    psnr = script.fit_splats(means, colors, sizes, imgs, viewmats, Ks, 0, "cpu")["train_psnr"]
    mse = float(((torch.tensor(colors.clip(0.01, 0.99)).mean(0) - 0.8) ** 2).mean())
    assert psnr == pytest.approx([-10 * np.log10(mse)] * 3, rel=1e-4)


def test_fitting_moves_the_colours_towards_the_frames(gsplat):
    before = script.fit_splats(*splat_inputs(), 0, "cpu")
    after = script.fit_splats(*splat_inputs(), 60, "cpu")
    assert np.mean(after["train_psnr"]) > np.mean(before["train_psnr"]) + 1
    assert (after["params"]["colors_logit"] > before["params"]["colors_logit"]).all()     # the frames are brighter


def test_the_returned_render_draws_any_view(gsplat):
    means, colors, sizes, imgs, viewmats, Ks = splat_inputs()
    fit = script.fit_splats(means, colors, sizes, imgs, viewmats, Ks, 0, "cpu")
    image = fit["render"](torch.eye(4), Ks[0])
    assert image.shape == (3, 8, 10)


# ----------------------------------------------------------------------------- PLY files
def test_splat_ply_has_the_3dgs_fields_with_sh_colour_and_normalised_rotations(tmp_path):
    p = {"means": torch.tensor([[1.0, 2, 3], [4, 5, 6]]),
         "colors_logit": torch.logit(torch.tensor([[0.5, 0.25, 0.75], [0.9, 0.1, 0.5]])),
         "opacity_logits": torch.tensor([0.0, 2.0]), "log_scales": torch.tensor([[-1.0, -2, -3], [0, 0, 0]]),
         "quats": torch.tensor([[2.0, 0, 0, 0], [0, 0, 3.0, 4.0]])}
    script.write_splat_ply(tmp_path / "splats.ply", p)
    vertex = plyfile.PlyData.read(str(tmp_path / "splats.ply"))["vertex"]
    assert [prop.name for prop in vertex.properties] == [
        "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
        "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.stack([vertex[prop.name] for prop in vertex.properties], 1)
    np.testing.assert_allclose(data[:, :3], [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(data[:, 3:6], 0)
    c0 = 0.28209479177387814
    np.testing.assert_allclose(data[:, 6:9], (np.array([[0.5, 0.25, 0.75], [0.9, 0.1, 0.5]]) - 0.5) / c0, atol=1e-5)
    np.testing.assert_allclose(data[:, 9], [0.0, 2.0])
    np.testing.assert_allclose(data[:, 10:13], [[-1, -2, -3], [0, 0, 0]])
    np.testing.assert_allclose(data[:, 13:], [[1, 0, 0, 0], [0, 0, 0.6, 0.8]], atol=1e-6)


def test_point_ply_stores_positions_and_clipped_8_bit_colours(tmp_path):
    pts = np.array([[0.5, -1.0, 2.0], [3.0, 4.0, 5.0]])
    rgb = np.array([[-0.5, 0.5, 1.5], [0.0, 1.0, 0.2]])
    script.write_point_ply(tmp_path / "points.ply", pts, rgb)
    vertex = plyfile.PlyData.read(str(tmp_path / "points.ply"))["vertex"]
    np.testing.assert_allclose(np.stack([vertex["x"], vertex["y"], vertex["z"]], 1), pts)
    assert np.stack([vertex["red"], vertex["green"], vertex["blue"]], 1).tolist() == [[0, 127, 255], [0, 255, 51]]
    assert vertex["red"].dtype == np.uint8


# ----------------------------------------------------------------------------- look_at, novel_path
def test_look_at_along_z_with_up_minus_y_is_the_identity_camera():
    c2w = script.look_at(np.zeros(3), np.array([0.0, 0, 5]), np.array([0.0, -1, 0]))
    np.testing.assert_allclose(c2w, np.eye(4), atol=1e-12)


def test_look_at_gives_an_opencv_camera_at_the_eye_facing_the_target():
    eye, target, up = np.array([1.0, -2, 0.5]), np.array([4.0, 1, 3]), np.array([0.0, 0, 1])
    c2w = script.look_at(eye, target, up)
    R = c2w[:3, :3]
    np.testing.assert_allclose(c2w[:3, 3], eye)
    np.testing.assert_allclose(R[:, 2], (target - eye) / np.linalg.norm(target - eye))
    np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1.0)
    assert R[:, 0] @ up == pytest.approx(0.0, abs=1e-12) and R[:, 1] @ up < 0      # x level, y pointing down


def line_path(xs) -> np.ndarray:
    """Cameras with identity orientation (up is -y) at x = ``xs``."""
    return cameras([[x, 0.0, 0.0] for x in xs])


TARGET = np.array([1.0, 0.0, 10.0])


def test_novel_path_has_n_cameras_all_looking_at_the_target():
    path = script.novel_path(line_path([0, 1, 2]), TARGET, 9)
    assert path.shape == (9, 4, 4)
    for c2w in path:
        direction = TARGET - c2w[:3, 3]
        np.testing.assert_allclose(c2w[:3, 2], direction / np.linalg.norm(direction), atol=1e-12)


def test_novel_path_overshoots_both_ends_along_the_path():
    path = script.novel_path(line_path([0, 1, 2]), TARGET, 5, overshoot=0.12, sway=0.0)
    np.testing.assert_allclose(path[:, :3, 3], [[2 * t, 0, 0] for t in np.linspace(-0.12, 1.12, 5)], atol=1e-12)


def test_without_overshoot_the_path_starts_and_ends_at_the_end_cameras():
    path = script.novel_path(line_path([0, 1, 2]), TARGET, 4, overshoot=0.0, sway=0.0)
    np.testing.assert_allclose(path[[0, -1], :3, 3], [[0, 0, 0], [2, 0, 0]], atol=1e-12)


def test_novel_path_passes_the_keyframes_at_equal_steps_whatever_their_spacing():
    path = script.novel_path(line_path([0, 1, 3]), TARGET, 5, overshoot=0.0, sway=0.0)
    np.testing.assert_allclose(path[:, 0, 3], [0, 0.5, 1, 2, 3], atol=1e-12)


def test_the_overshoot_continues_along_each_end_segment():
    keys = cameras([[0, 0, 0], [1, 0, 0], [1, 1, 0]])
    path = script.novel_path(keys, TARGET, 3, overshoot=0.25, sway=0.0)
    np.testing.assert_allclose(path[0, :3, 3], [-0.5, 0, 0], atol=1e-12)        # back along the first segment
    np.testing.assert_allclose(path[-1, :3, 3], [1, 1.5, 0], atol=1e-12)        # on along the last one


def test_the_path_sways_along_the_up_direction_by_a_share_of_its_length():
    still = script.novel_path(line_path([0, 1, 2]), TARGET, 5, overshoot=0.1, sway=0.0)
    swaying = script.novel_path(line_path([0, 1, 2]), TARGET, 5, overshoot=0.1, sway=0.05)
    offset = swaying[:, :3, 3] - still[:, :3, 3]
    up = np.array([0.0, -1, 0])                                                  # minus the cameras' y axis
    np.testing.assert_allclose(offset, np.outer(0.05 * 2 * np.sin(np.linspace(0, 2 * np.pi, 5)), up), atol=1e-12)
