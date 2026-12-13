"""Unit tests for ``scripts/nsc/scene_to_nsc.py`` (the dense Neural Scene Chronology scene of one dataset).

Covered:

* ``cam_dict_to_npy``: ``cam_dict.json`` becomes the ``cam_dict.npy`` NSC reads (integer keys, numpy camera
  arrays, other fields kept);
* ``main --to-npy``: only that conversion, without loading the scene;
* ``main`` on a six-view synthetic scene (``MVGenScene``, ``scene_edges`` and ``load_view`` replaced by fakes,
  ``NSC`` pointed at a small config template): how the scene is loaded and its hold-out asked for, the training
  photos (usable and not held out) and test photos (scored targets of the evaluation, each once, sorted), the
  refusal of a test photo that is not held out, image names and pixels, inputs before targets in ``cam_dict.json``
  and the split files, the cameras (scaled translation, world-to-camera, near/far), the semantic maps, the
  bounding-box point cloud (training views' points only, matched by NFC-normalized name), ``test_rows.json`` and
  the NSC config (date range, 5,000-iteration epochs, rescaled learning-rate decay, ``--name``).

No real dataset, GPU or NSC code. Runs in the project environment (``.venv``), where ``timemachine.mvgen`` imports.
"""
from __future__ import annotations

import json
import sys
import unicodedata

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

import timemachine.data.dataset as dataset_module
import timemachine.mvgen.data as mvgen_data
import timemachine.mvgen.multiscene as multiscene
from tests.helpers import load_script


def _load_keeping_sys_path():
    """Load the script (it puts its own folder on ``sys.path`` to import ``benchmark_to_nsc``) and restore the path."""
    saved = list(sys.path)
    module = load_script("nsc/scene_to_nsc")
    sys.path[:] = saved
    return module


s2n = _load_keeping_sys_path()

# --------------------------------------------------------------------------------------------------------------
# cam_dict_to_npy
# --------------------------------------------------------------------------------------------------------------


def _write_cam_json(scene_dir):
    (scene_dir / "annots").mkdir(parents=True)
    stored = {"0": {"img_path": "a.jpg", "ext": np.eye(4).tolist(), "ixt": [[2.0, 0, 1], [0, 2.0, 1], [0, 0, 1]],
                    "near_far": [0.5, 9.0], "h": 512, "w": 512},
              "1": {"img_path": "b.jpg", "ext": (2 * np.eye(4)).tolist(), "ixt": np.eye(3).tolist(),
                    "near_far": [1.0, 2.0], "h": 512, "w": 512}}
    (scene_dir / "annots" / "cam_dict.json").write_text(json.dumps(stored))


def test_cam_dict_to_npy_keys_cameras_by_integer(tmp_path):
    _write_cam_json(tmp_path)
    s2n.cam_dict_to_npy(tmp_path)
    cams = np.load(tmp_path / "annots" / "cam_dict.npy", allow_pickle=True).item()
    assert list(cams) == [0, 1]


def test_cam_dict_to_npy_turns_camera_lists_into_arrays_and_keeps_the_other_fields(tmp_path):
    _write_cam_json(tmp_path)
    s2n.cam_dict_to_npy(tmp_path)
    cam = np.load(tmp_path / "annots" / "cam_dict.npy", allow_pickle=True).item()[1]
    assert all(isinstance(cam[k], np.ndarray) for k in ("ext", "ixt", "near_far"))
    np.testing.assert_array_equal(cam["ext"], 2 * np.eye(4))
    np.testing.assert_array_equal(cam["near_far"], [1.0, 2.0])
    assert (cam["img_path"], cam["h"], cam["w"]) == ("b.jpg", 512, 512)


def test_main_to_npy_only_converts_the_camera_file(tmp_path, monkeypatch):
    _write_cam_json(tmp_path / "ws" / "chronology" / "my_scene")

    def no_scene(*args, **kwargs):
        raise AssertionError("--to-npy must not load the scene")

    monkeypatch.setattr(mvgen_data, "MVGenScene", no_scene)
    monkeypatch.setattr(sys, "argv", ["scene_to_nsc.py", "--workspace", str(tmp_path / "ws"), "--eval", "x",
                                      "--name", "my_scene", "--to-npy"])
    s2n.main()
    assert (tmp_path / "ws" / "chronology" / "my_scene" / "annots" / "cam_dict.npy").is_file()


# --------------------------------------------------------------------------------------------------------------
# main, on a synthetic scene
# --------------------------------------------------------------------------------------------------------------

E_ACUTE = unicodedata.normalize("NFC", "é.jpg")
KEYS = ["a.jpg", "b.jpg", "c.jpg", "d.jpg", E_ACUTE, "f.jpg"]
DATES = [1900.0, 1950.5, 1850.0, 2015.0, 2018.0, 2020.0]
USABLE = [True, True, False, True, True, True]          # c.jpg is not usable
HELD = [3, 5]                                           # d.jpg and f.jpg are held out
TRAIN, TEST = [0, 1, 4], [3, 5]
STEMS = {0: "1900-01-01_00000", 1: "1950-07-02_00001", 4: "2018-01-01_00004", 3: "2015-01-01_00003",
         5: "2020-01-01_00005"}
PIXEL = {k: v for k, v in zip(KEYS, [-1.0, 1.0, 0.0, 0.2, -0.2, 0.6])}     # load_view's value per image
FACTOR, EDGES = 2.0, (1970.0,)
K = np.array([[300.0, 0, 256], [0, 300.0, 256], [0, 0, 1]])
TEMPLATE = {"scene": "5pointz", "exp_name": "base", "start_date": [2009, 8, 31], "end_date": [2013, 11, 17],
            "ep_iter": 1000, "save_ep": 20, "save_latest_ep": 20, "n_emb": 3000,
            "train": {"epoch": 800, "scheduler": {"type": "exponential", "decay_epochs": 1000}},
            "train_dataset": {"ann_file": "train.txt", "input_ratio": 1.0},
            "test_dataset": {"ann_file": "train.txt", "input_ratio": 0.25, "input_sample": [0, -1, 10]}}


def _c2ws():
    c2ws = np.tile(np.eye(4), (len(KEYS), 1, 1))
    c2ws[:, 0, 3] = np.arange(len(KEYS)) * 0.1
    c2ws[:, 2, 3] = -10.0                               # behind the points, looking along +z
    return c2ws


class FakeScene:
    """What the script reads of an ``MVGenScene``."""
    created = []

    def __init__(self, folder, config, require_depth, scale):
        self.folder, self.config, self.require_depth, self.scale = folder, config, require_depth, scale
        self.views = pd.DataFrame({"file_key": KEYS, "date_mid": DATES})
        self.usable = np.array(USABLE)
        self.c2ws = _c2ws()
        self.scale_factor = FACTOR
        self.dates = np.array(DATES)
        FakeScene.created.append(self)

    def holdout_rows(self, cfg):
        self.holdout_config = cfg
        return np.array(HELD)


def _fake_load_view(view, size):
    assert size == 512
    return torch.full((3, size, size), PIXEL[view.file_key], dtype=torch.float64), K.copy()


def _sparse(folder, rng):
    """a, b and é see 60 points each (é's off to the side, at x 10-11); the test view d sees 10 far points."""
    blocks = [np.column_stack([rng.uniform(-1, 1, 60), rng.uniform(-1, 1, 60), rng.uniform(4, 6, 60)])
              for _ in range(2)]
    blocks.append(np.column_stack([rng.uniform(10, 11, 60), rng.uniform(-1, 1, 60), rng.uniform(4, 6, 60)]))
    blocks.append(np.column_stack([np.zeros(10), np.zeros(10), np.full(10, 100.0)]))
    xyz = np.concatenate(blocks)
    ids = np.arange(500, 500 + len(xyz))
    names = ["images/a.jpg", "images/b.jpg", unicodedata.normalize("NFD", "images/é.jpg"), "images/d.jpg"]
    np.savez(folder / "sparse_points.npz", view_names=np.array(names), view_starts=np.array([0, 60, 120, 180, 190]),
             view_pid=ids, p3d_ids=ids, p3d_xyz=xyz)
    return xyz[:180]                                     # the points the training views see


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """The dataset folder, evaluation results and NSC template; returns a runner of ``main``."""
    folder, nsc, workspace = tmp_path / "dataset", tmp_path / "NeuSC", tmp_path / "ws"
    folder.mkdir()
    seen = _sparse(folder, np.random.default_rng(0))
    labels = np.stack([np.full((128, 128), i, dtype=np.uint8) for i in range(len(KEYS))])
    np.savez(folder / "class_maps.npz", file_keys=np.array(KEYS), labels=labels)
    (nsc / "configs" / "exps" / "nsc").mkdir(parents=True)
    (nsc / "configs" / "exps" / "nsc" / "5pointz.yaml").write_text(yaml.safe_dump(TEMPLATE))
    results = tmp_path / "results.json"
    results.write_text(json.dumps({"sets": [
        {"name": "old/set_0", "n_ref": 3, "rows": [0, 1, 4, 5, 3], "scored": [True, True]},
        {"name": "old/set_1", "n_ref": 3, "rows": [0, 1, 4, 3, 5], "scored": [True, False]},
    ]}))
    FakeScene.created.clear()
    monkeypatch.setattr(mvgen_data, "MVGenScene", FakeScene)
    monkeypatch.setattr(multiscene, "scene_edges", lambda f: EDGES if f == folder else None)
    monkeypatch.setattr(dataset_module, "load_view", _fake_load_view)
    monkeypatch.setattr(s2n, "NSC", nsc)

    def _run(*extra: str, eval_file=results):
        monkeypatch.setattr(sys, "argv", ["scene_to_nsc.py", "--dataset", str(folder), "--eval", str(eval_file),
                                          "--workspace", str(workspace), *extra])
        s2n.main()
        return workspace / "chronology" / "notre_dame_dense"

    _run.seen, _run.workspace, _run.tmp = seen, workspace, tmp_path
    return _run


def _cams(scene_dir):
    return {int(k): v for k, v in json.loads((scene_dir / "annots" / "cam_dict.json").read_text()).items()}


def _config(workspace, name="notre_dame_dense"):
    return yaml.safe_load((workspace / "configs" / f"{name}.yaml").read_text())


def test_main_loads_the_scene_with_depth_in_scene_units_and_its_own_period_edges(scene):
    scene()
    loaded = FakeScene.created[0]
    assert loaded.require_depth is True and loaded.scale == "scene"
    assert loaded.config.period_edges == EDGES


def test_main_asks_for_ms1s_component_hold_out_at_the_scenes_period_edges(scene):
    scene()
    cfg = FakeScene.created[0].holdout_config
    assert cfg.era_edges == EDGES
    assert (cfg.by, cfg.fraction, cfg.seed) == ("component", 0.1, 7)


def test_main_trains_on_usable_photos_that_are_not_held_out_inputs_first(scene):
    scene_dir = scene()
    assert (scene_dir / "annots" / "train.txt").read_text() == "".join(f"{STEMS[r]}.jpg\n" for r in TRAIN)
    assert [c["img_path"] for j, c in sorted(_cams(scene_dir).items())][:3] == [f"{STEMS[r]}.jpg" for r in TRAIN]


def test_main_tests_on_each_scored_target_once_in_row_order(scene):
    scene_dir = scene()
    assert (scene_dir / "annots" / "test.txt").read_text() == "".join(f"{STEMS[r]}.jpg\n" for r in TEST)
    assert json.loads((scene_dir / "test_rows.json").read_text()) == {"n_train": 3, "test_rows": TEST}


def test_main_ignores_targets_the_evaluation_did_not_score(scene):
    results = scene.tmp / "one_scored.json"
    results.write_text(json.dumps({"sets": [{"name": "s", "n_ref": 3, "rows": [0, 1, 4, 3, 5],
                                             "scored": [False, True]}]}))
    scene_dir = scene(eval_file=results)
    assert json.loads((scene_dir / "test_rows.json").read_text())["test_rows"] == [5]


def test_main_refuses_a_test_photo_that_is_not_held_out(scene):
    results = scene.tmp / "leaky.json"
    results.write_text(json.dumps({"sets": [{"name": "s", "n_ref": 3, "rows": [0, 4, 5, 1, 3],
                                             "scored": [True, True]}]}))
    with pytest.raises(SystemExit, match=r"test rows not held out by ms1: \[1\]"):
        scene(eval_file=results)


def test_main_names_images_by_date_and_row_and_writes_their_pixels(scene):
    scene_dir = scene()
    images = scene_dir / "dense" / "images"
    assert sorted(p.name for p in images.iterdir()) == sorted(f"{s}.jpg" for s in STEMS.values())
    assert np.asarray(Image.open(images / f"{STEMS[0]}.jpg")).mean() == pytest.approx(0, abs=2)
    assert np.asarray(Image.open(images / f"{STEMS[1]}.jpg")).mean() == pytest.approx(255, abs=2)
    assert np.asarray(Image.open(images / f"{STEMS[3]}.jpg")).mean() == pytest.approx(153, abs=2)


def test_main_writes_each_images_semantic_map(scene):
    scene_dir = scene()
    with np.load(scene_dir / "semantic_maps" / f"{STEMS[4]}.npz") as stored:
        seg = stored["arr_0"]
    assert seg.shape == (512, 512) and np.all(seg == KEYS.index(E_ACUTE))


def test_main_stores_world_to_camera_matrices_with_scaled_translations(scene):
    scene_dir = scene()
    cams = _cams(scene_dir)
    c2w = _c2ws()[3]
    c2w[:3, 3] *= FACTOR
    np.testing.assert_allclose(cams[3]["ext"], np.linalg.inv(c2w))       # the first test photo, row 3
    np.testing.assert_allclose(cams[3]["ixt"], K)
    assert (cams[3]["h"], cams[3]["w"]) == (512, 512)


def test_main_gives_each_camera_the_near_far_of_the_training_views_points(scene):
    scene_dir = scene()
    cam = _cams(scene_dir)[0]
    expected = s2n.near_far(scene.seen * FACTOR, np.asarray(cam["ext"]), K)
    np.testing.assert_allclose(cam["near_far"], expected)


def test_main_bounds_the_scene_with_the_training_views_points_matched_by_nfc_name(scene):
    scene_dir = scene()
    lines = (scene_dir / "dense" / "meshed-poisson-clean.ply").read_text().splitlines()
    points = np.array([[float(v) for v in line.split()] for line in lines[lines.index("end_header") + 1:]])
    assert points[:, 2].max() < 50                     # none of the test view's far points (z = 200 scaled)
    assert points[:, 0].max() > 10 * FACTOR            # é.jpg's points, though its sparse name is NFD
    scaled = scene.seen * FACTOR
    lo, hi = np.percentile(scaled, 2, axis=0), np.percentile(scaled, 98, axis=0)
    assert len(points) == int(np.all((scaled >= lo) & (scaled <= hi), axis=1).sum())


def test_main_config_spans_the_dates_of_the_training_and_test_photos(scene):
    scene()
    config = _config(scene.workspace)
    assert config["start_date"] == [1900, 1, 1]        # not 1850: that photo is not usable
    assert config["end_date"] == [2020, 1, 2]          # the day after the last date


def test_main_config_uses_5000_iteration_epochs_with_the_same_decay_per_iteration(scene):
    scene("--iters", "120000")
    config = _config(scene.workspace)
    assert (config["ep_iter"], config["train"]["epoch"], config["save_ep"], config["save_latest_ep"]) == (
        5000, 24, 2, 1)
    assert config["train"]["scheduler"] == {"type": "exponential", "decay_epochs": 200}


def test_main_config_trains_for_at_least_one_epoch(scene):
    scene("--iters", "10")
    assert _config(scene.workspace)["train"]["epoch"] == 1


def test_main_config_names_the_scene_and_tests_on_the_test_list_at_full_resolution(scene):
    scene()
    config = _config(scene.workspace)
    assert (config["scene"], config["exp_name"], config["n_emb"]) == ("notre_dame_dense", "dense", 3000)
    assert config["test_dataset"] == {"ann_file": "test.txt", "input_ratio": 1.0, "input_sample": [0, -1, 1]}
    assert config["train_dataset"]["ann_file"] == "train.txt"


def test_main_writes_under_the_given_scene_name(scene):
    scene("--name", "other_scene")
    assert (scene.workspace / "chronology" / "other_scene" / "test_rows.json").is_file()
    assert _config(scene.workspace, "other_scene")["scene"] == "other_scene"
