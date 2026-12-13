"""Unit tests for ``scripts/mvgen/benchmark_render.py``, which renders the benchmark's view sets with MVGenMaster variants.

Covered, with the models replaced (``load_mvgen`` / ``load_finetuned`` by models that are never loaded,
``render_views`` by a recorder, ``view_looks`` by a recorder; ``tests/scripts/sampling_stand_ins.py``) on a tiny
scene folder of 512 x 512 crops (the script's fixed resolution; ``tests/test_mvgen_trainer.write_folder``):

* the files every set gets: the real targets and references as the model sees them, the cameras file another
  method needs, and one render per method, seed and target;
* which model each method is rendered with (the released model alone, the checkpoint once for the others) and
  which look (none, the references', each target's own);
* the dates each target is asked for: its own, the references' median (``ours_input_date``), shifted by
  ``--date-offset`` or replaced by ``--date-fixed`` (date-conditioned methods only), and the dates' validity;
* ``renders.json``: one record per method (and ``--tag``), earlier records kept, the old single-record format
  converted;
* ``safe``.

Runs in MVGenMaster's environment, from its checkout (the script imports ``timemachine.mvgen.model``).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# The tiny folder; importing the module also lets the ``src`` package find MVGenMaster's modules.
from tests.test_mvgen_trainer import write_folder  # noqa: E402
from tests.helpers import load_script  # noqa: E402
from tests.scripts.sampling_stand_ins import FakeModel, RenderRecorder, frame_value  # noqa: E402

from timemachine.mvgen.data import MVGenScene  # noqa: E402
from timemachine.mvgen.look import LookStats, LOOK_DIM  # noqa: E402
from timemachine.mvgen.probes import to_uint8  # noqa: E402

script = load_script("mvgen/benchmark_render")
SIZE = 512                              # the script renders 512 x 512 crops
# Rows of the tiny folder: 0-7 dated 1900 + 0.5 i, 8-15 2012 + 0.1 i, 16-23 2020 + 0.1 i.
FUTURE = (0, 1, 2, 16, 17)              # old references, targets after the fire
PAST = (16, 18, 20, 0, 4)               # references after the fire, old targets


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return write_folder(tmp_path_factory.mktemp("bench") / "scene", size=SIZE)


@pytest.fixture
def sets_file(folder, tmp_path):
    sets = [{"name": "scene/p2", "dataset": str(folder), "rows": list(FUTURE), "n_ref": 3},
            {"name": "scene/p0", "dataset": str(folder), "rows": list(PAST), "n_ref": 3}]
    path = tmp_path / "sets.json"
    path.write_text(json.dumps(sets))
    return path


class StandIns:
    """The loaders, the renderer and the look maker of the script, replaced; what they were asked is kept."""

    def __init__(self, monkeypatch, ckpt: dict):
        self.renders = RenderRecorder()
        self.released, self.finetuned = FakeModel(), FakeModel(look_stats=LookStats.from_codes(np.zeros((2, LOOK_DIM))))
        self.loads, self.looks = [], []
        monkeypatch.setattr(script, "render_views", self.renders)
        monkeypatch.setattr(script, "load_mvgen", lambda model_dir: self.loads.append("released") or self.released)
        monkeypatch.setattr(script, "load_finetuned", lambda checkpoint, model_dir: self.loads.append(
            ("finetuned", str(checkpoint))) or (self.finetuned, ckpt))
        monkeypatch.setattr(script, "view_looks", self.view_looks)

    def view_looks(self, kind, rows, n_ref, sample, inputs):
        """A recognisable look per kind: 1 for the references' look, 2 for the targets' own."""
        self.looks.append(dict(kind=kind, rows=list(rows), n_ref=n_ref, inputs=inputs))
        look = torch.full((len(rows), LOOK_DIM), 1.0 if kind == "references" else 2.0)
        return None, look, torch.ones(len(rows), dtype=torch.bool)

    def calls(self, model=None) -> list[dict]:
        return [c for c in self.renders.calls if model is None or c["model"] is model]


@pytest.fixture
def stand_ins(monkeypatch) -> StandIns:
    return StandIns(monkeypatch, {"step": 1234, "train_config": {"loss": {"precision": "fp32", "class_label": 1}}})


def run(monkeypatch, sets_file, out, *extra) -> dict:
    monkeypatch.setattr(sys, "argv", ["benchmark_render.py", "--sets", str(sets_file), "--checkpoint", "run/ck.pt",
                                      "--out", str(out), "--steps", "4", *extra])
    script.main()
    return json.loads((out / "renders.json").read_text())


def sample_of(folder, rows) -> dict:
    return MVGenScene(folder, resolution=SIZE, require_depth=False).make_sample(np.asarray(rows), 3)


def targets_asked(call: dict) -> list[float]:
    return call["year"][3:].tolist()


# ----------------------------------------------------------------------------- safe
def test_safe_names_have_no_slashes():
    assert script.safe("131955_model0/p1") == "131955_model0__p1" and script.safe("plain") == "plain"


# ----------------------------------------------------------------------------- the files of every set
def test_main_saves_the_real_targets_and_references_as_the_model_sees_them(folder, sets_file, tmp_path, monkeypatch,
                                                                           stand_ins):
    out = tmp_path / "out"
    run(monkeypatch, sets_file, out, "--methods", "released", "--seeds", "0")
    real = to_uint8(sample_of(folder, FUTURE)["images"])
    for j in range(3):
        assert np.array_equal(np.asarray(Image.open(out / "inputs" / "scene__p2" / f"r{j}.png")), real[j])
    for j in range(2):
        assert np.array_equal(np.asarray(Image.open(out / "gt" / "scene__p2" / f"t{j}.png")), real[3 + j])
    assert sorted(p.name for p in (out / "gt").iterdir()) == ["scene__p0", "scene__p2"]


def test_main_writes_the_cameras_another_method_needs(folder, sets_file, tmp_path, monkeypatch, stand_ins):
    out = tmp_path / "out"
    run(monkeypatch, sets_file, out, "--methods", "released", "--seeds", "0")
    cameras = json.loads((out / "cameras" / "scene__p0.json").read_text())
    sample = sample_of(folder, PAST)
    assert {k: cameras[k] for k in ("set", "rows", "n_ref", "file_keys", "width", "height", "dataset", "scale")} == {
        "set": "scene/p0", "rows": list(PAST), "n_ref": 3, "file_keys": [f"view_{r:02d}.png" for r in PAST],
        "width": 512, "height": 512, "dataset": str(folder), "scale": 1.0}
    np.testing.assert_allclose(cameras["dates"], sample["date_mid"].numpy(), rtol=1e-6)
    np.testing.assert_allclose(cameras["K"], sample["K"].numpy())
    np.testing.assert_allclose(cameras["w2c"], sample["w2c"].numpy())


def test_main_saves_every_seed_of_every_target_of_every_method(sets_file, tmp_path, monkeypatch, stand_ins):
    out = tmp_path / "out"
    run(monkeypatch, sets_file, out, "--methods", "released", "ours", "--seeds", "0", "3")
    for method in ("released", "ours"):
        for name in ("scene__p2", "scene__p0"):
            assert sorted(p.name for p in (out / method / name).iterdir()) == ["s0_t0.png", "s0_t1.png", "s3_t0.png",
                                                                               "s3_t1.png"]
    # the files hold the targets of the render that made them: released, set p2, seed 3 is the second call
    saved = np.asarray(Image.open(out / "released" / "scene__p2" / "s3_t1.png"))
    assert (saved == frame_value(1, 4)).all()


# ----------------------------------------------------------------------------- models and looks
def test_main_renders_the_released_model_first_and_loads_the_checkpoint_once(sets_file, tmp_path, monkeypatch,
                                                                              stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--seeds", "0")
    assert stand_ins.loads == ["released", ("finetuned", "run/ck.pt")]
    assert [c["model"] for c in stand_ins.calls()[:2]] == [stand_ins.released] * 2
    assert len(stand_ins.calls(stand_ins.finetuned)) == 2 * 3          # two sets, three date-conditioned methods
    assert stand_ins.released.unet.eval_calls == 1 and stand_ins.finetuned.unet.eval_calls == 1
    assert stand_ins.released.pipelines[0].progress_bar == {"disable": True}


def test_main_loads_no_released_model_when_it_is_not_asked_for(sets_file, tmp_path, monkeypatch, stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "ours", "--seeds", "0")
    assert stand_ins.loads == [("finetuned", "run/ck.pt")]


def test_main_renders_the_released_model_without_a_look_at_its_own_settings(sets_file, tmp_path, monkeypatch,
                                                                             stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "released", "--seeds", "2", "--guidance", "3")
    call = stand_ins.calls()[0]
    assert call["look"] is None and call["look_known"] is None and stand_ins.looks == []
    assert (call["seed"], call["steps"], call["guidance"]) == (2, 4, 3.0)
    assert (call["class_label"], call["precision"]) == (0, "bf16")         # LossConfig's defaults: no checkpoint
    assert call["dropped_prior_views"] is None and call["dropped_pixel_views"] is None


def test_main_renders_a_checkpoint_with_its_training_settings(sets_file, tmp_path, monkeypatch, stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "ours", "--seeds", "0")
    call = stand_ins.calls()[0]
    assert (call["class_label"], call["precision"]) == (1, "fp32")


@pytest.mark.parametrize("method, kind", [("ours", "references"), ("ours_own_look", "own"),
                                          ("ours_input_date", "own")])
def test_main_gives_each_method_its_look(method, kind, sets_file, tmp_path, monkeypatch, stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", method, "--seeds", "0")
    asked = stand_ins.looks[0]
    assert (asked["kind"], asked["rows"], asked["n_ref"]) == (kind, list(FUTURE), 3)
    assert asked["inputs"].stats is stand_ins.finetuned.look_stats and asked["inputs"].look is None   # no codes here
    call = stand_ins.calls()[0]
    assert call["look_known"].all() and (call["look"] == (1.0 if kind == "references" else 2.0)).all()


# ----------------------------------------------------------------------------- dates
def test_main_asks_for_each_targets_true_date(folder, sets_file, tmp_path, monkeypatch, stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "released", "ours", "--seeds", "0")
    true = sample_of(folder, FUTURE)["date_mid"]
    for call in stand_ins.calls()[0::2]:                                # set p2 of each method
        torch.testing.assert_close(call["year"], true)
        assert call["valid"].all()


def test_main_asks_for_the_references_median_date_in_the_date_ablation(sets_file, tmp_path, monkeypatch, stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "ours_input_date", "--seeds", "0")
    future, past = stand_ins.calls()
    np.testing.assert_allclose(targets_asked(future), [1900.5] * 2, rtol=1e-6)        # rows 0, 1, 2
    np.testing.assert_allclose(targets_asked(past), [2020.2] * 2, rtol=1e-6)          # rows 16, 18, 20
    np.testing.assert_allclose(future["year"][:3].numpy(), [1900.0, 1900.5, 1901.0])  # the references keep theirs


def test_main_shifts_only_the_date_conditioned_targets_by_the_offset(sets_file, tmp_path, monkeypatch, stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "released", "ours", "--seeds", "0",
        "--date-offset", "2.5")
    released, ours = stand_ins.calls()[0], stand_ins.calls()[2]
    np.testing.assert_allclose(targets_asked(released), [2020.0, 2020.1], rtol=1e-6)
    np.testing.assert_allclose(targets_asked(ours), [2022.5, 2022.6], rtol=1e-6)
    np.testing.assert_allclose(ours["year"][:3].numpy(), [1900.0, 1900.5, 1901.0])


def test_main_asks_every_target_for_the_fixed_date_instead(sets_file, tmp_path, monkeypatch, stand_ins):
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "ours_input_date", "--seeds", "0",
        "--date-fixed", "1950", "--date-offset", "7")
    assert all(targets_asked(call) == [1950.0, 1950.0] for call in stand_ins.calls())


def test_main_hides_the_references_dates_when_the_run_showed_only_the_targets(sets_file, tmp_path, monkeypatch):
    stand_ins = StandIns(monkeypatch, {"step": 1, "train_config": {"loss": {"date_views": "targets"}}})
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "ours", "--seeds", "0")
    assert stand_ins.calls()[0]["valid"].tolist() == [False] * 3 + [True] * 2


def test_main_drops_the_priors_of_cross_date_targets_as_the_run_was_trained(sets_file, tmp_path, monkeypatch):
    stand_ins = StandIns(monkeypatch, {"step": 1, "train_config": {"loss": {"cross_date_pixels": "drop"}}})
    run(monkeypatch, sets_file, tmp_path / "out", "--methods", "ours", "--seeds", "0")
    call = stand_ins.calls()[0]
    assert call["dropped_prior_views"] is None and call["dropped_pixel_views"].tolist() == [False] * 3 + [True] * 2


# ----------------------------------------------------------------------------- renders.json
def test_main_records_what_each_method_was_rendered_with(sets_file, tmp_path, monkeypatch, stand_ins):
    records = run(monkeypatch, sets_file, tmp_path / "out", "--methods", "released", "ours", "--seeds", "0", "1",
                  "--guidance", "2.5", "--date-offset", "1")
    common = {"sets": str(sets_file), "checkpoint": "run/ck.pt", "seeds": [0, 1], "steps": 4, "guidance": 2.5,
              "date_offset": 1.0, "date_fixed": None}
    assert records == {"released": common, "ours": {**common, "step": 1234}}


def test_main_keeps_the_records_of_methods_it_does_not_render(sets_file, tmp_path, monkeypatch, stand_ins):
    out = tmp_path / "out"
    run(monkeypatch, sets_file, out, "--methods", "released", "--seeds", "0")
    records = run(monkeypatch, sets_file, out, "--methods", "ours", "--seeds", "0", "--tag", "_shift+2",
                  "--date-offset", "2")
    assert sorted(records) == ["ours_shift+2", "released"] and records["ours_shift+2"]["date_offset"] == 2.0
    assert (out / "ours_shift+2" / "scene__p2" / "s0_t0.png").exists() and not (out / "ours").exists()


def test_main_converts_the_old_single_record_format(sets_file, tmp_path, monkeypatch, stand_ins):
    out = tmp_path / "out"
    out.mkdir()
    (out / "renders.json").write_text(json.dumps({"methods": ["released", "nsc"], "seeds": [0], "steps": 50}))
    records = run(monkeypatch, sets_file, out, "--methods", "ours", "--seeds", "0")
    assert records["nsc"] == {"seeds": [0], "steps": 50} and records["released"] == {"seeds": [0], "steps": 50}
    assert records["ours"]["step"] == 1234


def test_main_refuses_an_unknown_method(sets_file, tmp_path, monkeypatch, stand_ins):
    with pytest.raises(SystemExit):
        run(monkeypatch, sets_file, tmp_path / "out", "--methods", "nsc")
    assert stand_ins.loads == []
