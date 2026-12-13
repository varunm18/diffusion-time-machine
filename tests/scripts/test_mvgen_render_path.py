"""Unit tests for ``scripts/mvgen/render_path.py``, the camera-path renderer (one multi-view generation per date).

Covered:

* the camera paths: ``interpolate_path`` (frames strictly between keyframes, shared out by segment length with
  the remainder to the longest, positions linear, rotations slerped), ``orbit_path`` (a sideways arc that keeps
  looking at the point ahead), ``dolly_path`` (straight back and a little up, orientation kept) and
  ``order_along_path`` (keyframes sorted along their main direction);
* ``main`` with the model and the sampler replaced (``load_finetuned`` by a model that is never loaded,
  ``render_views`` by a recorder; ``tests/scripts/sampling_stand_ins.py``), on the tiny scene folder of
  ``tests/test_mvgen_trainer.py``: argument checks before anything is loaded, references by row or file key,
  keyframes, orbit and dolly cameras, the dates, validity and dropped priors each render is given, the look
  codes of the targets (a reference's, a row's, neutral, none), and every file written (frames, references,
  strips, GIFs, ``cameras.json``).

Runs in MVGenMaster's environment, from its checkout (the script imports ``timemachine.mvgen.model``).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image, ImageSequence
from scipy.spatial.transform import Rotation

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# The tiny folder; importing the module also lets the ``src`` package find MVGenMaster's modules.
from tests.test_mvgen_trainer import SIZE, write_folder  # noqa: E402
from tests.test_mvgen_look import paint, write_look  # noqa: E402
from tests.helpers import load_script  # noqa: E402
from tests.scripts.sampling_stand_ins import FakeModel, RenderRecorder, frame_value  # noqa: E402

from timemachine.mvgen.data import MVGenScene  # noqa: E402
from timemachine.mvgen.probes import to_uint8  # noqa: E402

script = load_script("mvgen/render_path")
REFS = (8, 10, 12)                  # modern views of the tiny folder: cameras at x = 1.6, 2.0, 2.4, looking along +z


def pose(x: float = 0.0, y: float = 0.0, z: float = 0.0, rotation: np.ndarray | None = None) -> np.ndarray:
    c2w = np.eye(4)
    c2w[:3, 3] = (x, y, z)
    if rotation is not None:
        c2w[:3, :3] = rotation
    return c2w


def is_rotation(matrix: np.ndarray) -> bool:
    return np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-9) and np.isclose(np.linalg.det(matrix), 1.0)


# ----------------------------------------------------------------------------- interpolate_path
def test_interpolate_path_shares_the_frames_out_by_segment_length():
    path = script.interpolate_path(np.stack([pose(0.0), pose(1.0), pose(3.0)]), 6)
    np.testing.assert_allclose(path[:, 0, 3], [1 / 3, 2 / 3, 1.4, 1.8, 2.2, 2.6])


def test_interpolate_path_never_repeats_a_keyframe():
    keys = np.stack([pose(0.0), pose(1.0), pose(2.0)])
    path = script.interpolate_path(keys, 4)
    assert not np.isclose(path[:, 0, 3][:, None], [0.0, 1.0, 2.0]).any()


def test_interpolate_path_gives_the_remainder_to_the_longest_segments():
    path = script.interpolate_path(np.stack([pose(0.0), pose(1.0), pose(2.0), pose(4.0)]), 5)
    # floor(5 / 4), floor(5 / 4) and floor(5 / 2) frames: 4, and the fifth goes to the 2-long segment
    x = path[:, 0, 3]
    assert [(x < 1).sum(), ((x > 1) & (x < 2)).sum(), (x > 2).sum()] == [1, 1, 3]


def test_interpolate_path_puts_a_single_frame_on_the_longest_segment():
    path = script.interpolate_path(np.stack([pose(0.0), pose(1.0), pose(4.0), pose(6.0)]), 1)
    np.testing.assert_allclose(path[0, :3, 3], [2.5, 0.0, 0.0])


def test_interpolate_path_moves_positions_linearly_in_3d():
    path = script.interpolate_path(np.stack([pose(0.0, 0.0, 0.0), pose(2.0, 4.0, -6.0)]), 3)
    np.testing.assert_allclose(path[:, :3, 3], [[0.5, 1.0, -1.5], [1.0, 2.0, -3.0], [1.5, 3.0, -4.5]])


def test_interpolate_path_slerps_the_rotation_between_keyframes():
    turned = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    path = script.interpolate_path(np.stack([pose(0.0), pose(1.0, rotation=turned)]), 1)
    np.testing.assert_allclose(path[0, :3, :3], Rotation.from_euler("y", 45, degrees=True).as_matrix(), atol=1e-9)
    assert np.allclose(path[0, 3], [0, 0, 0, 1])


def test_interpolate_path_gives_proper_rotations():
    rng = np.random.default_rng(0)
    keys = np.stack([pose(*rng.normal(size=3), rotation=Rotation.random(random_state=i).as_matrix()) for i in range(4)])
    path = script.interpolate_path(keys, 9)
    assert len(path) == 9 and all(is_rotation(p[:3, :3]) for p in path)


# ----------------------------------------------------------------------------- orbit_path
def test_orbit_path_moves_sideways_from_minus_to_plus_the_radius():
    path = script.orbit_path(pose(1.0, 2.0, 3.0), depth=4.0, radius=0.1, n=5)
    np.testing.assert_allclose(path[[0, -1], :3, 3], [[0.6, 2.0, 3.0], [1.4, 2.0, 3.0]])
    np.testing.assert_allclose(path[:, 2, 3], 3.0)                   # no move along the viewing direction


def test_orbit_path_arcs_upwards_in_the_middle():
    path = script.orbit_path(pose(), depth=4.0, radius=0.1, n=3)
    # OpenCV y points down: the arc rises (negative y) by a quarter of the radius times the depth
    np.testing.assert_allclose(path[:, 1, 3], [0.0, -0.1, 0.0])


def test_orbit_path_keeps_looking_at_the_point_at_depth_ahead():
    c2w = pose(1.0, 0.5, -2.0, Rotation.from_euler("xyz", [10, 30, 5], degrees=True).as_matrix())
    target = c2w[:3, 3] + 3.0 * c2w[:3, 2]
    for p in script.orbit_path(c2w, depth=3.0, radius=0.2, n=7):
        towards = (target - p[:3, 3]) / np.linalg.norm(target - p[:3, 3])
        np.testing.assert_allclose(p[:3, 2], towards, atol=1e-9)
        assert is_rotation(p[:3, :3])


def test_orbit_path_of_one_frame_is_at_the_side():
    path = script.orbit_path(pose(), depth=2.0, radius=0.5, n=1)
    np.testing.assert_allclose(path[0, :3, 3], [-1.0, 0.0, 0.0])        # linspace(-1, 1, 1) is [-1]


# ----------------------------------------------------------------------------- dolly_path
def test_dolly_path_moves_back_along_the_view_and_rises():
    path = script.dolly_path(pose(1.0, 0.0, 0.0), depth=2.0, distance=0.8, n=3, start=0.0, rise=0.25)
    np.testing.assert_allclose(path[:, :3, 3], [[1.0, 0.0, 0.0], [1.0, -0.2, -0.8], [1.0, -0.4, -1.6]])


def test_dolly_path_keeps_the_orientation_and_leaves_the_input_alone():
    rotation = Rotation.from_euler("y", 40, degrees=True).as_matrix()
    c2w = pose(0.0, 0.0, 0.0, rotation)
    before = c2w.copy()
    path = script.dolly_path(c2w, depth=1.0, distance=0.5, n=4)
    assert np.array_equal(c2w, before)
    np.testing.assert_allclose(path[:, :3, :3], np.repeat(rotation[None], 4, 0))


def test_dolly_path_starts_a_little_behind_the_camera_by_default():
    path = script.dolly_path(pose(), depth=10.0, distance=0.8, n=2)
    np.testing.assert_allclose(path[:, 2, 3], [-0.5, -8.0])
    np.testing.assert_allclose(path[:, 1, 3], [-0.075, -1.2])


# ----------------------------------------------------------------------------- order_along_path
def test_order_along_path_sorts_keyframes_along_their_main_direction():
    xs = [3.0, -1.0, 7.0, 0.5]
    order = script.order_along_path(np.stack([pose(x, 0.1 * x, 0.0) for x in xs]))
    along = np.array(xs)[order]
    assert np.all(np.diff(along) > 0) or np.all(np.diff(along) < 0)
    assert sorted(order.tolist()) == [0, 1, 2, 3]


def test_order_along_path_ignores_the_small_spread_across_the_path():
    keys = np.stack([pose(0.0, 0.05), pose(2.0, -0.05), pose(1.0, 0.04)])
    order = script.order_along_path(keys).tolist()
    assert order in ([0, 2, 1], [1, 2, 0])


# ----------------------------------------------------------------------------- main
def checkpoint(**loss) -> dict:
    return {"step": 7, "train_config": {"resolution": SIZE, "scale": "scene", "loss": {"precision": "fp32", **loss},
                                        "sampling": {"period_edges": [1970.0, 2019.2877]}}}


@pytest.fixture
def folder(tmp_path):
    return write_folder(tmp_path / "scene")


@pytest.fixture
def renders(monkeypatch) -> RenderRecorder:
    recorder = RenderRecorder()
    monkeypatch.setattr(script, "render_views", recorder)
    return recorder


def run(monkeypatch, folder, out, *extra, refs=REFS, frames=4, dates=("2016",), model=None, ckpt=None) -> dict:
    """``main`` with the model replaced; returns the ``cameras.json`` it wrote."""
    model = model if model is not None else FakeModel()
    monkeypatch.setattr(script, "load_finetuned", lambda checkpoint_path, model_dir: (model, ckpt or checkpoint()))
    monkeypatch.setattr(sys, "argv", ["render_path.py", "--checkpoint", "run/ckpt.pt", "--dataset", str(folder),
                                      "--refs", *map(str, refs), "--out", str(out), "--frames", str(frames),
                                      "--dates", *dates, *extra])
    script.main()
    return json.loads((out / "cameras.json").read_text())


def sample_of(folder, rows) -> dict:
    return MVGenScene(folder, resolution=SIZE, require_depth=False).make_sample(np.asarray(rows), 3)


def gif_duration(gif: Image.Image) -> int:
    """Milliseconds of a GIF (Pillow merges a repeated frame, such as the turning point, into one longer frame)."""
    return sum(frame.info["duration"] for frame in ImageSequence.Iterator(gif))


def frame_cameras(cameras: dict) -> list[dict]:
    return [c for c in cameras["cameras"] if c["kind"] == "frame"]


@pytest.mark.parametrize("frames", ["0", "26"])
def test_main_refuses_a_frame_count_outside_1_to_25_before_loading_anything(frames, folder, tmp_path, monkeypatch):
    monkeypatch.setattr(script, "load_finetuned", lambda *args: pytest.fail("the model was loaded"))
    monkeypatch.setattr(sys, "argv", ["render_path.py", "--checkpoint", "c.pt", "--dataset", str(folder), "--refs",
                                      "8", "9", "10", "--dates", "2016", "--frames", frames, "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="--frames: 1 to 25"):
        script.main()


def test_main_refuses_orbit_and_dolly_together(folder, tmp_path, monkeypatch, renders):
    with pytest.raises(SystemExit, match="alternatives"):
        run(monkeypatch, folder, tmp_path / "out", "--orbit", "0", "--dolly", "1")
    assert renders.calls == []


def test_main_interpolates_between_the_references_by_default(folder, tmp_path, monkeypatch, renders):
    # cameras at x = 1.6, 2.0 and 2.8: 5 frames are 1 and 3, and the remainder goes to the longer segment
    cameras = run(monkeypatch, folder, tmp_path / "out", refs=(8, 10, 14), frames=5)
    x = [c["c2w"][0][3] for c in frame_cameras(cameras)]
    np.testing.assert_allclose(sorted(x), [1.8, 2.16, 2.32, 2.48, 2.64], rtol=1e-5)
    assert np.all(np.diff(x) > 0) or np.all(np.diff(x) < 0)        # in order along the path


def test_main_gives_path_frames_the_mean_intrinsics_of_the_keyframes(folder, tmp_path, monkeypatch, renders):
    cameras = run(monkeypatch, folder, tmp_path / "out")
    mean_K = sample_of(folder, REFS + REFS)["K"][3:].mean(0).numpy()
    for camera in frame_cameras(cameras):
        np.testing.assert_allclose(camera["K"], mean_K, rtol=1e-6)


def test_main_follows_the_keyframes_when_they_are_given(folder, tmp_path, monkeypatch, renders):
    cameras = run(monkeypatch, folder, tmp_path / "out", "--keyframes", "16", "18", frames=3)
    x = sorted(c["c2w"][0][3] for c in frame_cameras(cameras))
    np.testing.assert_allclose(x, [3.3, 3.4, 3.5], rtol=1e-5)          # between rows 16 (x = 3.2) and 18 (x = 3.6)
    assert [c["file_key"] for c in cameras["cameras"][:3]] == ["view_08.png", "view_10.png", "view_12.png"]


def test_main_takes_references_by_file_key_or_row(folder, tmp_path, monkeypatch, renders):
    by_row = run(monkeypatch, folder, tmp_path / "rows")
    by_key = run(monkeypatch, folder, tmp_path / "keys", refs=("view_08.png", "10", "view_12.png"))
    assert by_key["cameras"] == by_row["cameras"]


def test_main_orbits_around_the_chosen_reference_at_its_median_depth(folder, tmp_path, monkeypatch, renders):
    cameras = run(monkeypatch, folder, tmp_path / "out", "--orbit", "1", "--orbit-radius", "0.1", frames=5)
    frames = frame_cameras(cameras)
    # reference 1 is row 10: camera at x = 2.0, depth 1 + 0.125 * 10 = 2.25 everywhere
    np.testing.assert_allclose([frames[0]["c2w"][0][3], frames[-1]["c2w"][0][3]], [2.0 - 0.225, 2.0 + 0.225], rtol=1e-6)
    np.testing.assert_allclose(frames[2]["c2w"][1][3], -0.25 * 0.225, rtol=1e-6)
    K = sample_of(folder, REFS + REFS)["K"][1].numpy()
    assert all(np.allclose(f["K"], K) for f in frames)


def test_main_dollies_back_from_the_chosen_reference(folder, tmp_path, monkeypatch, renders):
    cameras = run(monkeypatch, folder, tmp_path / "out", "--dolly", "2", "--dolly-distance", "0.8", frames=3)
    frames = frame_cameras(cameras)
    c2w = np.array([f["c2w"] for f in frames])
    # reference 2 is row 12: camera at x = 2.4, depth 2.5; back by 0.05 to 0.8 of it, rising 0.15 of the move
    np.testing.assert_allclose(c2w[:, 2, 3], [-0.125, -1.0625, -2.0], rtol=1e-5)
    np.testing.assert_allclose(c2w[:, 1, 3], 0.15 * c2w[:, 2, 3], rtol=1e-5)
    np.testing.assert_allclose(c2w[:, 0, 3], 2.4, rtol=1e-6)
    np.testing.assert_allclose(c2w[:, :3, :3], np.repeat(np.eye(3)[None], 3, 0), atol=1e-6)
    K = sample_of(folder, REFS + REFS)["K"][2].numpy()
    assert all(np.allclose(f["K"], K) for f in frames)


def test_main_writes_both_camera_matrices_of_every_view(folder, tmp_path, monkeypatch, renders):
    cameras = run(monkeypatch, folder, tmp_path / "out")
    assert [c["kind"] for c in cameras["cameras"]] == ["reference"] * 3 + ["frame"] * 4
    assert [c["index"] for c in cameras["cameras"]] == [0, 1, 2, 0, 1, 2, 3]
    for camera in cameras["cameras"]:
        np.testing.assert_allclose(np.array(camera["c2w"]) @ np.array(camera["w2c"]), np.eye(4), atol=1e-5)
        assert (camera["width"], camera["height"]) == (SIZE, SIZE)
    assert "file_key" not in cameras["cameras"][3]


def test_main_records_the_settings_in_cameras_json(folder, tmp_path, monkeypatch, renders):
    cameras = run(monkeypatch, folder, tmp_path / "out", "--seed", "3", "--guidance", "2.5", "--uncond-dates",
                  "unknown", "--look", "ref1", dates=("1890.5", "2016"))
    assert {k: cameras[k] for k in ("step", "dates", "seed", "look", "guidance", "uncond_dates",
                                    "target_priors_dropped", "scale", "checkpoint", "dataset")} == {
        "step": 7, "dates": [1890.5, 2016.0], "seed": 3, "look": "ref1", "guidance": 2.5, "uncond_dates": "unknown",
        "target_priors_dropped": False, "scale": 1.0, "checkpoint": "run/ckpt.pt", "dataset": str(folder)}
    np.testing.assert_allclose(cameras["reference_dates"], [2012.0, 2012.2, 2012.4], rtol=1e-6)
    assert "OpenCV" in cameras["convention"]


def test_main_renders_each_date_once_with_the_references_at_their_own_dates(folder, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "out", "--seed", "5", "--steps", "9", "--guidance", "3", "--uncond-dates",
        "unknown", dates=("1890", "2021.5"))
    assert len(renders.calls) == 2
    for call, date in zip(renders.calls, (1890.0, 2021.5)):
        torch.testing.assert_close(call["year"], torch.tensor([2012.0, 2012.2, 2012.4] + [date] * 4))
        assert call["valid"].all()
        assert (call["seed"], call["steps"], call["guidance"], call["uncond_dates"]) == (5, 9, 3.0, "unknown")
        assert (call["class_label"], call["precision"]) == (0, "fp32")
        assert call["dropped_prior_views"] is None and call["dropped_pixel_views"] is None
        assert call["look"] is None and call["look_known"] is None


def test_main_gives_the_pipeline_zeros_for_the_targets(folder, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "out")
    sample, real = renders.calls[0]["sample"], sample_of(folder, REFS)
    assert sample["n_ref"] == 3 and sample["images"].shape == (7, 3, SIZE, SIZE)
    torch.testing.assert_close(sample["images"][:3], real["images"])
    assert not sample["images"][3:].any() and not sample["depth"][3:].any()
    torch.testing.assert_close(sample["depth"][:3], real["depth"])


def test_main_hides_the_references_dates_when_the_run_showed_only_the_targets(folder, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "out", ckpt=checkpoint(date_views="targets"))
    assert renders.calls[0]["valid"].tolist() == [False] * 3 + [True] * 4


def test_main_drops_the_priors_of_cross_date_targets_as_the_run_was_trained(folder, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "out", dates=("1890", "2012.2"), ckpt=checkpoint(cross_date_pixels="drop_all"))
    old, same = (call["dropped_prior_views"].tolist() for call in renders.calls)
    assert old == [False] * 3 + [True] * 4 and same == [False] * 7
    assert all(call["dropped_pixel_views"] is None for call in renders.calls)


def test_main_drops_every_targets_priors_when_asked(folder, tmp_path, monkeypatch, renders):
    cameras = run(monkeypatch, folder, tmp_path / "out", "--drop-target-priors", dates=("2012.2",),
                  ckpt=checkpoint(cross_date_pixels="drop"))
    call = renders.calls[0]
    assert call["dropped_prior_views"].tolist() == [False] * 3 + [True] * 4
    assert call["dropped_pixel_views"].tolist() == [False] * 7           # same date: no cross-date pixel views
    assert cameras["target_priors_dropped"] is True


def test_main_writes_the_frames_and_references_of_each_date(folder, tmp_path, monkeypatch, renders):
    out = tmp_path / "out"
    run(monkeypatch, folder, out, dates=("1890.5", "2016"))
    assert sorted(p.name for p in (out / "1890.5").iterdir()) == [f"frame_{j:02d}.png" for j in range(4)] + [
        f"ref_{j}.png" for j in range(3)]
    for call, date in enumerate(("1890.5", "2016")):
        for j in range(4):
            frame = np.asarray(Image.open(out / date / f"frame_{j:02d}.png"))
            assert frame.shape == (SIZE, SIZE, 3) and (frame == frame_value(call, 3 + j)).all()
    real = to_uint8(sample_of(folder, REFS)["images"])
    for j in range(3):
        assert np.array_equal(np.asarray(Image.open(out / "2016" / f"ref_{j}.png")), real[j])


def test_main_writes_a_strip_and_a_fly_through_per_date(folder, tmp_path, monkeypatch, renders):
    out = tmp_path / "out"
    run(monkeypatch, folder, out)
    assert Image.open(out / "strip_2016.jpg").size == (4 * SIZE, SIZE)
    gif = Image.open(out / "path_2016.gif")
    assert gif.size == (384, 384) and gif_duration(gif) == 8 * 120     # 4 frames forward, then back


def test_main_writes_a_comparison_only_for_more_than_one_date(folder, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "one")
    assert not (tmp_path / "one" / "compare.gif").exists()
    run(monkeypatch, folder, tmp_path / "two", dates=("1890", "2016"))
    gif = Image.open(tmp_path / "two" / "compare.gif")
    assert gif.size == (2 * 384, 384) and gif_duration(gif) == 8 * 150


# ----------------------------------------------------------------------------- main: looks
@pytest.fixture
def look(folder) -> dict:
    """Textured views and their look codes, from crops of side SIZE (``tests/test_mvgen_look.py``)."""
    paint(folder)
    return write_look(folder)


def given_look(renders: RenderRecorder) -> np.ndarray:
    call = renders.calls[0]
    assert call["look_known"].all() and len(call["look_known"]) == 7
    return call["look"].numpy()


@pytest.mark.parametrize("option, row", [("ref0", REFS[0]), ("ref2", REFS[2]), ("5", 5)])
def test_main_gives_the_targets_the_look_asked_for(option, row, folder, look, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "out", "--look", option, model=FakeModel(look_stats=look["stats"]))
    codes = look["codes"]
    expected = look["stats"].standardise(np.concatenate([codes[list(REFS)], np.repeat(codes[row][None], 4, 0)]))
    np.testing.assert_allclose(given_look(renders), expected, rtol=1e-6)


def test_main_gives_the_targets_the_population_mean_look_when_neutral(folder, look, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "out", "--look", "neutral", model=FakeModel(look_stats=look["stats"]))
    given = given_look(renders)
    assert not given[3:].any()
    np.testing.assert_allclose(given[:3], look["stats"].standardise(look["codes"][list(REFS)]), rtol=1e-6)


def test_main_gives_no_look_to_a_model_without_one(folder, look, tmp_path, monkeypatch, renders):
    run(monkeypatch, folder, tmp_path / "out", model=FakeModel(look_stats=None))
    assert renders.calls[0]["look"] is None and renders.calls[0]["look_known"] is None


def test_main_gives_no_look_when_the_folder_has_no_codes(folder, tmp_path, monkeypatch, renders):
    stats = write_look(write_folder(tmp_path / "other"))["stats"]
    run(monkeypatch, folder, tmp_path / "out", model=FakeModel(look_stats=stats))
    assert renders.calls[0]["look"] is None
