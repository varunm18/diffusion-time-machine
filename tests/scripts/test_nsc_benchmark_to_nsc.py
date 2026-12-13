"""Unit tests for ``scripts/nsc/benchmark_to_nsc.py`` (benchmark view sets -> Neural Scene Chronology scenes).

Covered:

* ``as_date``: whole years, fractions of normal and leap years, and the last instant of a year (clamped to
  31 December);
* ``write_ply``: the ASCII vertex-only format NSC reads (header count, one line per point, no points), and that
  trimesh (NSC's reader) gets the vertices back when it is installed;
* ``segmentation``: the view's stored 128 px label map picked by file key, upsampled by nearest neighbour to
  512 x 512 uint8, and an unknown key;
* ``near_far``: depth percentiles of the points in front of the camera and inside its image, points behind it,
  and the fallback to every point in front when fewer than 50 fall inside the image;
* ``convert`` on a synthetic benchmark set: the scene folder layout, image names from dates, inputs before targets
  in ``cam_dict.npy`` and the split files, camera fields, semantic maps, the bounding-box point cloud (the set's
  points only, scaled, 2nd-98th percentile box, every point when no set view is in the model) and the NSC config
  (scene, dates, iteration counts, test list); and against NSC's own ``5pointz.yaml`` when the checkout exists;
* ``main``: every camera file converted in sorted order and listed in ``scenes.txt``.

NSC's config template is replaced by a small YAML file in a temporary folder (``NSC`` is monkeypatched); no NSC
code runs. Runs in the project environment (``.venv``: numpy, PyYAML, Pillow).
"""
from __future__ import annotations

import datetime
import json
import sys

import numpy as np
import pytest
import yaml
from PIL import Image

from tests.helpers import load_script

b2n = load_script("nsc/benchmark_to_nsc")

# --------------------------------------------------------------------------------------------------------------
# as_date
# --------------------------------------------------------------------------------------------------------------


def test_as_date_of_a_whole_year_is_the_first_of_january():
    assert b2n.as_date(1902.0) == datetime.date(1902, 1, 1)


def test_as_date_counts_the_fraction_in_days_of_that_year():
    assert b2n.as_date(2015.25) == datetime.date(2015, 4, 2)          # 0.25 * 365 = 91 days
    assert b2n.as_date(2000.5) == datetime.date(2000, 7, 2)           # 0.5 * 366 = 183 days (leap year)


def test_as_date_of_the_last_instant_of_a_year_is_the_thirty_first_of_december():
    assert b2n.as_date(np.nextafter(2021.0, 0)) == datetime.date(2020, 12, 31)


# --------------------------------------------------------------------------------------------------------------
# write_ply
# --------------------------------------------------------------------------------------------------------------


def test_write_ply_writes_an_ascii_vertex_header_and_one_line_per_point(tmp_path):
    b2n.write_ply(tmp_path / "p.ply", np.array([[1.0, 2.0, 3.0], [-0.5, 0.25, 1e-7]]))
    lines = (tmp_path / "p.ply").read_text().splitlines()
    assert lines[:8] == ["ply", "format ascii 1.0", "element vertex 2", "property float x", "property float y",
                         "property float z", "end_header", "1.000000 2.000000 3.000000"]
    assert lines[8:] == ["-0.500000 0.250000 0.000000"]


def test_write_ply_of_no_points_is_a_header_with_zero_vertices(tmp_path):
    b2n.write_ply(tmp_path / "p.ply", np.zeros((0, 3)))
    text = (tmp_path / "p.ply").read_text()
    assert "element vertex 0\n" in text and text.endswith("end_header\n")


def test_write_ply_is_read_back_by_trimesh(tmp_path):
    trimesh = pytest.importorskip("trimesh", reason="NSC reads the box with trimesh")
    points = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b2n.write_ply(tmp_path / "p.ply", points)
    np.testing.assert_allclose(np.asarray(trimesh.load(tmp_path / "p.ply").vertices), points)


# --------------------------------------------------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------------------------------------------------


def _class_maps(folder, keys):
    """Label maps where label = (row + 2 * column + view) % 150, at 128 px."""
    rows, cols = np.mgrid[:128, :128]
    labels = np.stack([(rows + 2 * cols + i) % 150 for i in range(len(keys))]).astype(np.uint8)
    np.savez(folder / "class_maps.npz", file_keys=np.array(keys), labels=labels)
    return labels


def test_segmentation_upsamples_the_views_label_map_to_512_by_nearest_neighbour(tmp_path):
    labels = _class_maps(tmp_path, ["a.jpg", "b.jpg"])
    seg = b2n.segmentation(tmp_path, "b.jpg")
    assert seg.shape == (512, 512) and seg.dtype == np.uint8
    np.testing.assert_array_equal(seg[::4, ::4], labels[1])
    np.testing.assert_array_equal(seg[3::4, 3::4], labels[1])


def test_segmentation_of_a_key_without_a_label_map_fails(tmp_path):
    _class_maps(tmp_path, ["a.jpg"])
    with pytest.raises(ValueError):
        b2n.segmentation(tmp_path, "missing.jpg")


# --------------------------------------------------------------------------------------------------------------
# near_far
# --------------------------------------------------------------------------------------------------------------

K = np.array([[256.0, 0, 256], [0, 256.0, 256], [0, 0, 1]])


def _on_axis(depths):
    """Points straight ahead of an identity camera (they project to the image centre)."""
    depths = np.asarray(depths, dtype=float)
    return np.stack([np.zeros_like(depths), np.zeros_like(depths), depths], axis=1)


def test_near_far_is_0_8_of_the_1st_and_1_2_of_the_99th_depth_percentile():
    depths = np.arange(1.0, 101.0)
    near, far = b2n.near_far(_on_axis(depths), np.eye(4), K)
    assert near == pytest.approx(0.8 * np.percentile(depths, 1))
    assert far == pytest.approx(1.2 * np.percentile(depths, 99))


def test_near_far_ignores_points_behind_the_camera():
    points = np.concatenate([_on_axis(np.arange(1.0, 101.0)), _on_axis(-np.arange(1.0, 101.0))])
    assert b2n.near_far(points, np.eye(4), K) == b2n.near_far(_on_axis(np.arange(1.0, 101.0)), np.eye(4), K)


def test_near_far_ignores_points_outside_the_image_when_50_or_more_are_inside():
    inside = _on_axis(np.linspace(5, 10, 60))
    outside = _on_axis(np.linspace(100, 200, 60)) + [1000.0, 0, 0]       # far off to the side
    assert b2n.near_far(np.concatenate([inside, outside]), np.eye(4), K) == b2n.near_far(inside, np.eye(4), K)


def test_near_far_uses_every_point_in_front_when_fewer_than_50_are_inside_the_image():
    inside = _on_axis(np.linspace(5, 10, 10))
    outside = _on_axis(np.linspace(100, 200, 60)) + [1000.0, 0, 0]
    depths = np.concatenate([inside, outside])[:, 2]
    near, far = b2n.near_far(np.concatenate([inside, outside]), np.eye(4), K)
    assert near == pytest.approx(0.8 * np.percentile(depths, 1))
    assert far == pytest.approx(1.2 * np.percentile(depths, 99))


def test_near_far_applies_the_world_to_camera_transform():
    w2c = np.eye(4)
    w2c[2, 3] = 10.0                                                       # the world origin is 10 units ahead
    near, _ = b2n.near_far(_on_axis(np.zeros(100)), w2c, K)
    assert near == pytest.approx(8.0)


def test_near_far_ignores_pixels_beyond_the_given_image_size():
    ahead, side = np.linspace(5, 10, 60), np.linspace(50, 60, 60)
    points = np.concatenate([_on_axis(ahead), _on_axis(side) + [20.0, 0, 0]])
    # x = 20 at depth 50-60 projects to u = 256 + 256 * 20 / z = 341-358: inside 512 px, outside 300 px
    assert b2n.near_far(points, np.eye(4), K)[1] == pytest.approx(1.2 * np.percentile(np.r_[ahead, side], 99))
    assert b2n.near_far(points, np.eye(4), K, size=300)[1] == pytest.approx(1.2 * np.percentile(ahead, 99))


# --------------------------------------------------------------------------------------------------------------
# convert and main, on a synthetic benchmark set
# --------------------------------------------------------------------------------------------------------------

TEMPLATE = {
    "task": "nsc", "scene": "5pointz", "exp_name": "base", "start_date": [2009, 8, 31], "end_date": [2013, 11, 17],
    "n_emb": 3000, "ep_iter": 1000, "save_ep": 20, "save_latest_ep": 20,
    "train": {"epoch": 800, "lr": 5e-4, "scheduler": {"decay_epochs": 1000}},
    "train_dataset": {"ann_file": "train.txt", "data_root": "chronology", "input_ratio": 1.0},
    "test_dataset": {"ann_file": "train.txt", "data_root": "chronology", "input_ratio": 0.25,
                     "input_sample": [0, -1, 10]},
}
SET = "old_to_modern/set_007"
FOLDER = "old_to_modern__set_007"
KEYS = ["r0.jpg", "r1.jpg", "t0.jpg", "t1.jpg"]
DATES = [1890.5, 1902.0, 2015.25, 2020.999]
STEMS = ["1890-07-02_r0", "1902-01-01_r1", "2015-04-02_t0", "2020-12-31_t1"]
SCALE = 2.0


def _sparse(folder, rng):
    """The set's first view sees 100 points ahead (z in 4..6); a view outside the set sees 10 far points."""
    near = np.column_stack([rng.uniform(-1, 1, 100), rng.uniform(-1, 1, 100), rng.uniform(4, 6, 100)])
    far = np.column_stack([np.zeros(10), np.zeros(10), np.full(10, 100.0)])
    ids = np.arange(1000, 1110)
    np.savez(folder / "sparse_points.npz", view_names=np.array(["r0.jpg", "other.jpg"]),
             view_starts=np.array([0, 100, 110]), view_pid=ids, p3d_ids=ids, p3d_xyz=np.concatenate([near, far]))
    return near


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A benchmark output folder with one set (2 inputs, 2 targets), its dataset folder and an NSC template."""
    root, dataset, nsc = tmp_path / "bench", tmp_path / "dataset", tmp_path / "NeuSC"
    for sub in ("inputs", "gt"):
        (root / sub / FOLDER).mkdir(parents=True)
    (root / "cameras").mkdir()
    dataset.mkdir()
    for j in range(2):
        Image.new("RGB", (512, 512), (10 * j, 0, 0)).save(root / "inputs" / FOLDER / f"r{j}.png")
        Image.new("L", (512, 512), 100 + j).save(root / "gt" / FOLDER / f"t{j}.png")
    near = _sparse(dataset, np.random.default_rng(0))
    labels = _class_maps(dataset, KEYS)
    (nsc / "configs" / "exps" / "nsc").mkdir(parents=True)
    (nsc / "configs" / "exps" / "nsc" / "5pointz.yaml").write_text(yaml.safe_dump(TEMPLATE))
    monkeypatch.setattr(b2n, "NSC", nsc)
    w2c = [np.eye(4) for _ in KEYS]
    for j, m in enumerate(w2c):
        m[0, 3] = 0.1 * j
    cams = {"set": SET, "dataset": str(dataset), "n_ref": 2, "scale": SCALE, "file_keys": KEYS, "dates": DATES,
            "K": [K.tolist()] * 4, "w2c": [m.tolist() for m in w2c]}
    return {"root": root, "workspace": tmp_path / "ws", "cams": cams, "near": near, "labels": labels,
            "dataset": dataset, "scene": tmp_path / "ws" / "chronology" / FOLDER}


def _ply_points(path):
    lines = path.read_text().splitlines()
    return np.array([[float(v) for v in line.split()] for line in lines[lines.index("end_header") + 1:]])


def test_convert_returns_the_set_name_with_slashes_replaced(bench):
    assert b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000) == FOLDER


def test_convert_names_images_by_date_inputs_r_and_targets_t(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    names = sorted(p.name for p in (bench["scene"] / "dense" / "images").iterdir())
    assert names == sorted(f"{s}.jpg" for s in STEMS)


def test_convert_copies_inputs_from_inputs_and_targets_from_gt_as_rgb(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    r1 = Image.open(bench["scene"] / "dense" / "images" / f"{STEMS[1]}.jpg")
    t1 = Image.open(bench["scene"] / "dense" / "images" / f"{STEMS[3]}.jpg")
    assert r1.mode == "RGB" and np.asarray(r1)[..., 0].mean() == pytest.approx(10, abs=2)
    assert t1.mode == "RGB" and np.asarray(t1).mean() == pytest.approx(101, abs=2)


def test_convert_lists_inputs_for_training_and_targets_for_testing(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    assert (bench["scene"] / "annots" / "train.txt").read_text() == f"{STEMS[0]}.jpg\n{STEMS[1]}.jpg\n"
    assert (bench["scene"] / "annots" / "test.txt").read_text() == f"{STEMS[2]}.jpg\n{STEMS[3]}.jpg\n"


def test_convert_writes_cam_dict_with_inputs_first_and_the_given_cameras(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    cams = np.load(bench["scene"] / "annots" / "cam_dict.npy", allow_pickle=True).item()
    assert list(cams) == [0, 1, 2, 3]
    assert [cams[j]["img_path"] for j in cams] == [f"{s}.jpg" for s in STEMS]
    np.testing.assert_array_equal(cams[3]["ext"], bench["cams"]["w2c"][3])
    np.testing.assert_array_equal(cams[3]["ixt"], K)
    assert cams[3]["ext"].dtype == np.float64 and (cams[3]["h"], cams[3]["w"]) == (512, 512)


def test_convert_gives_each_camera_the_near_far_of_the_scaled_scene_points(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    cams = np.load(bench["scene"] / "annots" / "cam_dict.npy", allow_pickle=True).item()
    expected = b2n.near_far(bench["near"] * SCALE, np.asarray(bench["cams"]["w2c"][2]), K)
    np.testing.assert_allclose(cams[2]["near_far"], expected)


def test_convert_writes_each_images_semantic_map(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    with np.load(bench["scene"] / "semantic_maps" / f"{STEMS[2]}.npz") as stored:
        seg = stored["arr_0"]
    np.testing.assert_array_equal(seg[::4, ::4], bench["labels"][2])


def test_convert_bounds_the_scene_with_only_the_points_the_sets_views_observe(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    points = _ply_points(bench["scene"] / "dense" / "meshed-poisson-clean.ply")
    assert points[:, 2].max() <= 6 * SCALE                               # none of the other view's far points
    assert points[:, 2].min() >= 4 * SCALE                               # scaled by the set's scale factor


def test_convert_keeps_only_the_2nd_to_98th_percentile_box_of_the_points(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    points = _ply_points(bench["scene"] / "dense" / "meshed-poisson-clean.ply")
    scaled = bench["near"] * SCALE
    lo, hi = np.percentile(scaled, 2, axis=0), np.percentile(scaled, 98, axis=0)
    assert len(points) == int(np.all((scaled >= lo) & (scaled <= hi), axis=1).sum()) < 100


def test_convert_uses_every_model_point_when_no_view_of_the_set_is_in_the_model(bench):
    cams = {**bench["cams"], "file_keys": ["x0.jpg", "x1.jpg", "x2.jpg", "x3.jpg"]}
    _class_maps(bench["dataset"], cams["file_keys"])
    b2n.convert(cams, bench["root"], bench["workspace"], 20000)
    points = _ply_points(bench["scene"] / "dense" / "meshed-poisson-clean.ply")
    assert points[:, 2].max() == pytest.approx(100 * SCALE)


def test_convert_writes_the_nsc_config_with_the_scene_and_its_date_range(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    config = yaml.safe_load((bench["workspace"] / "configs" / f"{FOLDER}.yaml").read_text())
    assert (config["scene"], config["exp_name"]) == (FOLDER, "sparse3")
    assert config["start_date"] == [1890, 7, 2]
    assert config["end_date"] == [2021, 1, 1]                            # the day after the last date


def test_convert_sets_iteration_counts_in_thousand_iteration_epochs(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    config = yaml.safe_load((bench["workspace"] / "configs" / f"{FOLDER}.yaml").read_text())
    assert (config["ep_iter"], config["train"]["epoch"], config["save_ep"], config["save_latest_ep"]) == (
        1000, 20, 20, 5)


def test_convert_never_sets_an_iteration_count_below_one_epoch(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 10)
    config = yaml.safe_load((bench["workspace"] / "configs" / f"{FOLDER}.yaml").read_text())
    assert (config["train"]["epoch"], config["save_ep"], config["save_latest_ep"]) == (1, 1, 1)


def test_convert_tests_on_the_targets_at_full_resolution_and_keeps_the_rest_of_the_template(bench):
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    config = yaml.safe_load((bench["workspace"] / "configs" / f"{FOLDER}.yaml").read_text())
    assert config["test_dataset"] == {"ann_file": "test.txt", "data_root": "chronology", "input_ratio": 1.0,
                                      "input_sample": [0, -1, 1]}
    assert config["train_dataset"]["ann_file"] == "train.txt"
    assert (config["n_emb"], config["train"]["lr"], config["task"]) == (3000, 5e-4, "nsc")


def test_convert_fits_nscs_own_template_when_the_checkout_exists(bench, monkeypatch):
    real = b2n.REPO / "external" / "NeuSC"
    if not (real / "configs" / "exps" / "nsc" / "5pointz.yaml").exists():
        pytest.skip("no NeuSC checkout in external/NeuSC")
    monkeypatch.setattr(b2n, "NSC", real)
    b2n.convert(bench["cams"], bench["root"], bench["workspace"], 20000)
    config = yaml.safe_load((bench["workspace"] / "configs" / f"{FOLDER}.yaml").read_text())
    assert config["scene"] == FOLDER and config["test_dataset"]["ann_file"] == "test.txt"
    assert config["train"]["epoch"] == 20


def test_main_converts_every_camera_file_and_lists_the_scenes(bench, monkeypatch):
    other = {**bench["cams"], "set": "modern_to_old/set_001"}
    for sub in ("inputs", "gt"):
        (bench["root"] / sub / "modern_to_old__set_001").symlink_to(bench["root"] / sub / FOLDER)
    (bench["root"] / "cameras" / "b.json").write_text(json.dumps(bench["cams"]))
    (bench["root"] / "cameras" / "a.json").write_text(json.dumps(other))
    monkeypatch.setattr(sys, "argv", ["benchmark_to_nsc.py", "--root", str(bench["root"]),
                                      "--workspace", str(bench["workspace"]), "--iters", "4000"])
    b2n.main()
    assert (bench["workspace"] / "scenes.txt").read_text() == f"modern_to_old__set_001\n{FOLDER}\n"
    config = yaml.safe_load((bench["workspace"] / "configs" / f"{FOLDER}.yaml").read_text())
    assert config["train"]["epoch"] == 4


def test_main_without_camera_files_writes_an_empty_scene_list(bench, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["benchmark_to_nsc.py", "--root", str(bench["root"]),
                                      "--workspace", str(bench["workspace"])])
    b2n.main()                                           # the workspace folder is made if missing
    assert (bench["workspace"] / "scenes.txt").read_text() == "\n"
