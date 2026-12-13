"""Unit tests for ``scripts/mvgen/prepare_look.py``: a dataset folder's class maps and look codes.

``tests/test_mvgen_look.py::test_prepare_look_writes_codes_from_cached_class_maps_and_refuses_to_overwrite`` runs
``main`` on cached class maps with a tone-labels file. What is left, and is here:

* the helpers: ``has_image``, ``crop`` (the 512 crop of ``make_sample`` in [0, 1]), ``stored_class_maps`` (used
  only when made for this view table with this model at this revision), ``segformer`` (local files, the study's
  revision, eval mode, the device), ``class_labels`` (ImageNet normalisation, argmax as uint8, the map size
  checked), ``read_tone_labels`` (its label names and every refusal) and the command line's defaults;
* ``main`` running SegFormer (a stand-in with fixed logits; no weights): the class-map file it writes, the
  batches, ``--recompute-class-maps``, a cache for another model, views without an image file, the changed
  regions left out of the codes, the tones from the rule, statistics of the usable views only, the threads,
  ``--overwrite``.

The folder is the 24-view one of ``tests/test_mvgen_trainer.py``, painted by ``tests/test_mvgen_look.py``.
Runs in MVGenMaster's environment (OpenCV, transformers), from its checkout::

    cd external/MVGenMaster && .venv/bin/python -m pytest -o addopts="" -q ../../tests/scripts/test_mvgen_prepare_look.py
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# The tiny folder and its painter (importing the trainer's tests also lets ``src`` find MVGenMaster's modules).
from tests.test_mvgen_trainer import N, folder  # noqa: E402, F401
from tests.test_mvgen_look import paint  # noqa: E402
from tests.helpers import load_script  # noqa: E402

from timemachine.data.dataset import load_view  # noqa: E402
from timemachine.mvgen.data import write_region_file  # noqa: E402
from timemachine.mvgen.look import (  # noqa: E402
    CLASS_MAP_FILE, CLASS_MAP_SIZE, IMAGENET_MEAN, IMAGENET_STD, LOOK_FILE, SEGFORMER, SEGFORMER_REVISION, LookStats,
    grown_cells, read_look, to_image,
)

script = load_script("mvgen/prepare_look")

ADE_CLASSES = 6                 # the stand-in SegFormer's number of classes (ADE20K 1: building, 2: sky)
NO_IMAGE = 6                    # a view whose image file is missing in ``no_image_folder``


# ----------------------------------------------------------------------------- the helpers
def keys_of(folder: Path) -> np.ndarray:
    return pd.read_parquet(folder / "views.parquet")["file_key"].to_numpy().astype(str)


def write_class_maps(folder: Path, labels=None, keys=None, model=SEGFORMER, revision=SEGFORMER_REVISION) -> np.ndarray:
    labels = np.full((N, CLASS_MAP_SIZE, CLASS_MAP_SIZE), 1, dtype=np.uint8) if labels is None else labels
    np.savez(folder / CLASS_MAP_FILE, labels=labels, file_keys=keys_of(folder) if keys is None else keys,
             model=model, revision=revision, computed=np.ones(N, dtype=bool), resolution=512)
    return labels


def test_has_image_tells_which_image_files_exist(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    views = pd.DataFrame({"image_path": [str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg"), str(tmp_path)]})
    assert script.has_image(views).tolist() == [True, False, False]          # a folder is not an image file


def test_crop_is_the_512_crop_of_make_sample_in_zero_to_one(folder):
    views = pd.read_parquet(folder / "views.parquet")
    image = script.crop(views, 7)
    assert image.shape == (512, 512, 3) and image.dtype == np.float32
    np.testing.assert_allclose(image, to_image(load_view(views.iloc[7], 512)[0]))
    np.testing.assert_allclose(image[0, 0], np.array([70, 100, 200]) / 255, atol=1e-6)


def test_stored_class_maps_are_none_without_a_file(folder):
    assert script.stored_class_maps(folder / CLASS_MAP_FILE, keys_of(folder)) is None


def test_stored_class_maps_are_used_when_made_for_this_table_and_model(folder):
    labels = write_class_maps(folder, labels=np.random.default_rng(0).integers(0, 150, (N, 128, 128), dtype=np.uint8))
    np.testing.assert_array_equal(script.stored_class_maps(folder / CLASS_MAP_FILE, keys_of(folder)), labels)


@pytest.mark.parametrize("field, value", [("keys", None), ("model", "nvidia/segformer-b5"), ("revision", "0000000")])
def test_stored_class_maps_are_not_used_for_another_table_model_or_revision(folder, field, value):
    keys = keys_of(folder)
    write_class_maps(folder, **{field: keys[::-1] if field == "keys" else value})
    assert script.stored_class_maps(folder / CLASS_MAP_FILE, keys) is None


def test_segformer_is_loaded_from_local_files_at_the_studys_revision_in_eval_mode(monkeypatch):
    import transformers

    seen = {}

    class Model:
        @classmethod
        def from_pretrained(cls, name, **kwargs):
            seen["name"], seen["kwargs"] = name, kwargs
            return cls()

        def eval(self):
            seen["eval"] = True
            return self

        def to(self, device):
            seen["device"] = device
            return self
    monkeypatch.setattr(transformers, "SegformerForSemanticSegmentation", Model)
    assert isinstance(script.segformer("cpu"), Model)
    assert seen["name"] == SEGFORMER and seen["kwargs"] == {"revision": SEGFORMER_REVISION, "local_files_only": True}
    assert seen["eval"] and seen["device"] == "cpu"


class FakeSegFormer:
    """SegFormer's call: ``model(pixel_values=...)`` gives logits ``[n, ADE_CLASSES, side, side]`` whose argmax is sky
    (2) in the top quarter and building (1) elsewhere. Records the inputs it was given."""

    def __init__(self, side: int = CLASS_MAP_SIZE):
        self.side, self.inputs = side, []

    def __call__(self, pixel_values):
        self.inputs.append(pixel_values.clone())
        logits = torch.zeros(len(pixel_values), ADE_CLASSES, self.side, self.side)
        logits[:, 1] = 1.0
        logits[:, 2, : self.side // 4] = 2.0
        return SimpleNamespace(logits=logits)


def test_class_labels_normalise_the_crops_with_imagenets_mean_and_sd():
    model = FakeSegFormer()
    crops = [np.full((8, 8, 3), 0.5, dtype=np.float32), np.zeros((8, 8, 3), dtype=np.float32)]
    script.class_labels(model, crops, "cpu")
    given = model.inputs[0]
    assert given.shape == (2, 3, 8, 8)
    mean, sd = np.array(IMAGENET_MEAN), np.array(IMAGENET_STD)
    np.testing.assert_allclose(given[0, :, 0, 0].numpy(), (0.5 - mean) / sd, rtol=1e-6)
    np.testing.assert_allclose(given[1, :, 0, 0].numpy(), -mean / sd, rtol=1e-6)


def test_class_labels_are_the_argmax_classes_as_uint8():
    labels = script.class_labels(FakeSegFormer(), [np.zeros((8, 8, 3), dtype=np.float32)] * 3, "cpu")
    assert labels.shape == (3, CLASS_MAP_SIZE, CLASS_MAP_SIZE) and labels.dtype == np.uint8
    assert np.all(labels[:, :32] == 2) and np.all(labels[:, 32:] == 1)


def test_class_labels_refuse_maps_of_another_size():
    with pytest.raises(ValueError, match="expected 128"):
        script.class_labels(FakeSegFormer(side=64), [np.zeros((8, 8, 3), dtype=np.float32)], "cpu")


def write_tones(path: Path, rows, tones) -> Path:
    np.savez(path, rows=np.asarray(rows), tone=np.asarray(tones))
    return path


def test_read_tone_labels_name_bw_and_grey_alike(folder, tmp_path):
    views = pd.read_parquet(folder / "views.parquet")
    given = script.read_tone_labels(write_tones(tmp_path / "t.npz", [0, 3, 5, 9], ["bw", "grey", "toned", "colour"]),
                                    views)
    assert given == {0: "grey", 3: "grey", 5: "toned", 9: "colour"}


@pytest.mark.parametrize("rows, tones", [([0, 1], ["grey"]), ([-1], ["grey"]), ([N], ["grey"])])
def test_read_tone_labels_refuse_rows_that_do_not_fit_the_table(folder, tmp_path, rows, tones):
    views = pd.read_parquet(folder / "views.parquet")
    with pytest.raises(ValueError, match="one length and name rows of the view table"):
        script.read_tone_labels(write_tones(tmp_path / "t.npz", rows, tones), views)


def test_read_tone_labels_refuse_unknown_tones(folder, tmp_path):
    views = pd.read_parquet(folder / "views.parquet")
    with pytest.raises(ValueError, match="unknown tone labels") as refused:
        script.read_tone_labels(write_tones(tmp_path / "t.npz", [0, 1, 2], ["sepia", "grey", "night"]), views)
    named = str(refused.value).split("unknown tone labels")[1]
    assert "night" in named and "sepia" in named and "grey" not in named


def test_read_tone_labels_of_the_study_must_cover_exactly_the_usable_rows(folder, tmp_path):
    views = pd.read_parquet(folder / "views.parquet")
    views.loc[4, "usable"] = False
    study = tmp_path / "design_minimal"
    study.mkdir()
    usable = np.flatnonzero(views["usable"].to_numpy(bool))
    assert len(script.read_tone_labels(write_tones(study / "codes.npz", usable, ["colour"] * len(usable)), views)) == 23
    every = np.arange(N)
    with pytest.raises(ValueError, match="the table was rebuilt since"):
        script.read_tone_labels(write_tones(study / "codes.npz", every, ["colour"] * N), views)


def test_read_tone_labels_of_another_file_may_name_any_rows(folder, tmp_path):
    views = pd.read_parquet(folder / "views.parquet")
    views.loc[4, "usable"] = False
    assert script.read_tone_labels(write_tones(tmp_path / "mine.npz", [4], ["toned"]), views) == {4: "toned"}


def test_parse_args_defaults_to_notre_dame_on_four_cpu_threads():
    args = script.parse_args([])
    assert args.dataset == script.DEFAULT_DATASET and args.tone_labels is None
    assert not args.overwrite and not args.recompute_class_maps
    assert (args.batch, args.threads, args.device) == (4, 4, "cpu")


# ----------------------------------------------------------------------------- main, running SegFormer
@pytest.fixture
def run(monkeypatch) -> SimpleNamespace:
    """``main`` with SegFormer replaced by the stand-in; records the model's device and the threads asked for."""
    seen = SimpleNamespace(model=FakeSegFormer(), devices=[], threads=[])

    def segformer(device):
        seen.devices.append(device)
        return seen.model
    monkeypatch.setattr(script, "segformer", segformer)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: seen.threads.append(n))
    seen.main = script.main
    return seen


@pytest.fixture
def painted(folder) -> Path:
    paint(folder)
    return folder


def test_main_runs_segformer_and_writes_the_class_maps_when_none_are_stored(painted, run, capsys):
    run.main(["--dataset", str(painted)])
    assert "running nvidia/segformer-b2" in capsys.readouterr().out
    with np.load(painted / CLASS_MAP_FILE) as stored:
        assert np.all(stored["labels"][:, :32] == 2) and np.all(stored["labels"][:, 32:] == 1)
        np.testing.assert_array_equal(stored["file_keys"], keys_of(painted))
        assert (str(stored["model"]), str(stored["revision"])) == (SEGFORMER, SEGFORMER_REVISION)
        assert stored["computed"].all() and int(stored["resolution"]) == 512
    assert not (painted / (CLASS_MAP_FILE + ".tmp")).exists()


def test_main_feeds_segformer_the_crops_in_batches(painted, run):
    run.main(["--dataset", str(painted), "--batch", "5", "--device", "cpu"])
    assert [len(x) for x in run.model.inputs] == [5, 5, 5, 5, 4]
    assert all(x.shape[1:] == (3, 512, 512) for x in run.model.inputs) and run.devices == ["cpu"]


def test_main_codes_the_views_with_the_class_maps_segformer_made(painted, run):
    run.main(["--dataset", str(painted)])
    look = read_look(painted, keys_of(painted))
    assert look["shown"].tolist() == [[True, True, False, False, False]] * N       # sky and building
    with np.load(painted / CLASS_MAP_FILE) as stored:
        assert look["config"]["class_maps_sha256"] == hashlib.sha256(stored["labels"].tobytes()).hexdigest()


def test_main_runs_segformer_again_when_asked_to_even_with_fitting_maps(painted, run, capsys):
    write_class_maps(painted)                               # building everywhere
    run.main(["--dataset", str(painted), "--recompute-class-maps"])
    assert run.model.inputs and "running" in capsys.readouterr().out
    with np.load(painted / CLASS_MAP_FILE) as stored:
        assert stored["labels"][0, 0, 0] == 2                                    # replaced by the stand-in's


def test_main_runs_segformer_when_the_stored_maps_are_of_another_model(painted, run):
    write_class_maps(painted, model="nvidia/segformer-b5")
    run.main(["--dataset", str(painted)])
    assert run.model.inputs
    with np.load(painted / CLASS_MAP_FILE) as stored:
        assert str(stored["model"]) == SEGFORMER


def test_main_uses_fitting_stored_maps_without_loading_segformer(painted, run):
    write_class_maps(painted)
    run.main(["--dataset", str(painted)])
    assert run.devices == [] and not run.model.inputs


@pytest.fixture
def no_image_folder(painted) -> Path:
    views = pd.read_parquet(painted / "views.parquet")
    views.loc[NO_IMAGE, "image_path"] = str(painted / "images" / "gone.png")
    views.to_parquet(painted / "views.parquet", index=False)
    return painted


def test_main_gives_a_view_without_an_image_no_code(no_image_folder, run, capsys):
    run.main(["--dataset", str(no_image_folder)])
    look = read_look(no_image_folder, keys_of(no_image_folder))
    assert not look["computed"][NO_IMAGE] and look["computed"].sum() == N - 1
    assert np.isnan(look["codes"][NO_IMAGE]).all() and not look["shown"][NO_IMAGE].any()
    assert look["tone"][NO_IMAGE] == "" and look["tone_source"][NO_IMAGE] == ""
    assert f"{N} views, {N - 1} with an image" in capsys.readouterr().out


def test_main_leaves_a_view_without_an_image_out_of_segformer_and_its_class_map(no_image_folder, run):
    run.main(["--dataset", str(no_image_folder)])
    assert sum(len(x) for x in run.model.inputs) == N - 1
    with np.load(no_image_folder / CLASS_MAP_FILE) as stored:
        assert np.all(stored["labels"][NO_IMAGE] == 255) and not stored["computed"][NO_IMAGE]


def test_main_takes_the_statistics_from_the_usable_views_with_an_image_only(no_image_folder, run):
    views = pd.read_parquet(no_image_folder / "views.parquet")
    views.loc[[0, 1], "usable"] = False
    views.to_parquet(no_image_folder / "views.parquet", index=False)
    run.main(["--dataset", str(no_image_folder)])
    look = read_look(no_image_folder, keys_of(no_image_folder))
    kept = np.ones(N, dtype=bool)
    kept[[0, 1, NO_IMAGE]] = False
    assert look["stats"] == LookStats.from_codes(look["codes"][kept])


def test_main_gives_views_without_a_tone_label_the_tone_rule(painted, run):
    run.main(["--dataset", str(painted)])
    look = read_look(painted, keys_of(painted))
    assert set(look["tone_source"]) == {"rule"} and look["config"]["tone_labels"] is None
    assert look["tone"][5] == "grey"                       # the painted grey print


def test_main_leaves_the_grown_changed_region_out_of_the_codes(painted, run, capsys):
    cells = np.zeros((N, 64, 64), dtype=np.uint8)
    cells[10, 8:16, 8:16] = 64
    write_region_file(painted, cells, keys_of(painted).tolist(), cells.reshape(N, -1).mean(1) / 64, resolution=512,
                      min_share=0.0, edge=2019.2877, config={})
    run.main(["--dataset", str(painted)])
    look = read_look(painted, keys_of(painted))
    np.testing.assert_array_equal(look["region"][10], grown_cells(cells[10] > 0))
    assert look["region"][10].sum() == 10 * 10 and not look["region"][np.arange(N) != 10].any()
    assert look["config"]["regions"] == "changed_regions.npz"
    assert "1 views have a region left out of their code" in capsys.readouterr().out


def test_main_without_a_regions_file_codes_whole_frames(painted, run, capsys):
    run.main(["--dataset", str(painted)])
    look = read_look(painted, keys_of(painted))
    assert look["region"].shape == (N, 64, 64) and not look["region"].any() and look["config"]["regions"] is None
    assert "changed regions: none" in capsys.readouterr().out


def test_main_uses_the_number_of_threads_it_is_given(painted, run):
    run.main(["--dataset", str(painted), "--threads", "2"])
    assert run.threads == [2]


def test_main_replaces_an_existing_look_file_with_overwrite(painted, run):
    (painted / LOOK_FILE).write_bytes(b"old")
    run.main(["--dataset", str(painted), "--overwrite"])
    assert read_look(painted, keys_of(painted))["computed"].all()
