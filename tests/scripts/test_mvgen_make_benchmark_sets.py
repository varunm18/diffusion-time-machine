"""Unit tests for ``scripts/mvgen/make_benchmark_sets.py``, the view sets of the benchmark against Neural Scene Chronology.

Covered:

* ``heldout_scene_sets`` on the tiny scene folder of ``tests/test_mvgen_trainer.py`` (rows 0-7 before 1970, the rest
  after): one set per target period, every reference from another period, the set's record (name, rows,
  direction, scored targets, dates, source), the same sets for the same seed; and, with the scene replaced by a
  scripted one, the sampler settings asked for, a period without anchors, references of the targets' period
  drawn again, a period given up after 200 draws, and the ``mixed`` direction;
* ``notre_dame_sets`` on a hand-made ``look1_eval_sets.json``: the two cells across the fire, their directions,
  the set index, the scored flags and the dates read from the view table;
* ``main``: the held-out list, ``--scenes``, ``--seed``, ``--nd-index`` and the file written.

``REPO`` and ``ND`` are pointed at temporary folders: nothing of ``data/`` or ``configs/`` is read. Runs in
MVGenMaster's environment, from its checkout (for the tiny folder of ``tests/test_mvgen_trainer.py``; the script
itself needs only ``timemachine.mvgen.data``).
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

from tests.test_mvgen_trainer import write_folder  # noqa: E402
from tests.helpers import load_script  # noqa: E402

from timemachine.mvgen.data import SCENE_FILE  # noqa: E402

script = load_script("mvgen/make_benchmark_sets")
DATES = np.concatenate([1900 + 0.5 * np.arange(8), 2012 + 0.1 * np.arange(8), 2020 + 0.1 * np.arange(8)])


@pytest.fixture
def folder(tmp_path):
    return write_folder(tmp_path / "1234_model0")


# ----------------------------------------------------------------------------- heldout_scene_sets, on the tiny folder
def test_heldout_scene_sets_draw_one_set_per_period_with_every_reference_from_another(folder):
    sets = script.heldout_scene_sets(folder, seed=101)
    assert [s["name"] for s in sets] == ["1234_model0/p0", "1234_model0/p1"]
    for period, s in enumerate(sets):
        rows = np.array(s["rows"])
        targets_old, refs_old = rows[3:] < 8, rows[:3] < 8
        assert (targets_old == (period == 0)).all() and (refs_old == (period == 1)).all()
        assert len(set(s["rows"])) == 8 and s["n_ref"] == 3


def test_heldout_scene_sets_name_the_direction_of_time(folder):
    old_targets, modern_targets = script.heldout_scene_sets(folder, seed=101)
    assert old_targets["direction"] == "inputs_after" and modern_targets["direction"] == "inputs_before"


def test_heldout_scene_sets_record_what_another_method_needs(folder):
    s = script.heldout_scene_sets(folder, seed=101)[0]
    assert s["dataset"] == str(folder) and s["scored"] == [True] * 5
    assert s["source"] == "sampler seed 101, target period 0"
    assert s["dates"] == [round(float(DATES[r]), 3) for r in s["rows"]]
    assert all(type(r) is int for r in s["rows"]) and type(s["n_ref"]) is int
    json.dumps(s)                                                   # nothing that JSON cannot hold


def test_heldout_scene_sets_are_the_same_for_the_same_seed(folder):
    assert script.heldout_scene_sets(folder, seed=7) == script.heldout_scene_sets(folder, seed=7)


def test_heldout_scene_sets_follow_the_scenes_own_period_edges(folder):
    scene = json.loads((folder / SCENE_FILE).read_text())
    (folder / SCENE_FILE).write_text(json.dumps({**scene, "period_edges": [2015.0]}))
    sets = script.heldout_scene_sets(folder, seed=101)              # 1900 and 2012 views | 2020 views
    assert [s["name"] for s in sets] == ["1234_model0/p0", "1234_model0/p1"]
    assert all(r >= 16 for r in sets[1]["rows"][3:]) and all(r < 16 for r in sets[1]["rows"][:3])


# ----------------------------------------------------------------------------- heldout_scene_sets, scripted scene
class ScriptedScene:
    """In place of ``MVGenScene``: periods, anchors and dates given, and ``draw`` returning the rows of ``draws``
    in turn (the last one again once they run out). Every scene made is kept in ``made``."""

    made: list = []

    def __init__(self, folder, config, seed, require_depth, scale):
        self.config, self.seed, self.require_depth, self.scale = config, seed, require_depth, scale
        self.configs, self.draws_asked = [], []
        ScriptedScene.made.append(self)

    def draw(self, attempt, epoch, seed):
        self.configs.append(self.config)
        self.draws_asked.append((attempt, epoch, seed))
        return np.array(self.draws[min(attempt, len(self.draws) - 1)]), 2


@pytest.fixture
def scripted(monkeypatch):
    """A scene of six views in three periods (rows 0-1, 2-3, 4-5; dates 1900, 1901, 2000, 2001, 2030, 2031)."""
    ScriptedScene.made = []

    def setup(draws, anchors=(0, 1, 2, 3, 4, 5)):
        ScriptedScene.period = np.array([0, 0, 1, 1, 2, 2])
        ScriptedScene.anchors = np.array(anchors)
        ScriptedScene.dates = np.array([1900.0, 1901.0, 2000.0, 2001.0, 2030.0, 2031.0])
        ScriptedScene.draws = draws
        monkeypatch.setattr(script, "MVGenScene", ScriptedScene)
        monkeypatch.setattr(script, "scene_edges", lambda folder: (1950.0, 2020.0))
        return ScriptedScene

    return setup


def test_heldout_scene_sets_ask_the_sampler_for_cross_period_sets_anchored_in_each_period(scripted, tmp_path):
    scripted(draws=[[4, 5, 0, 1]])
    script.heldout_scene_sets(tmp_path / "s", seed=5)
    (scene,) = ScriptedScene.made
    assert (scene.seed, scene.require_depth, scene.scale) == (5, True, "scene")
    assert scene.config.cross_period_prob == 1.0 and scene.config.period_edges == (1950.0, 2020.0)
    weights = [c.anchor_period_weights for c in scene.configs]
    assert weights[0] == (1.0, 0.0, 0.0) and (0.0, 1.0, 0.0) in weights and (0.0, 0.0, 1.0) in weights
    assert scene.draws_asked[0] == (0, 0, 5)


def test_heldout_scene_sets_skip_a_period_without_anchors(scripted, tmp_path):
    scripted(draws=[[4, 5, 2, 3]], anchors=(2, 3))
    sets = script.heldout_scene_sets(tmp_path / "s", seed=5)
    assert [s["name"] for s in sets] == ["s/p1"]


def test_heldout_scene_sets_draw_again_until_no_reference_is_of_the_targets_period(scripted, tmp_path):
    scripted(draws=[[0, 4, 1, 5], [4, 1, 0, 5], [2, 4, 0, 1]], anchors=(0, 1))
    (s,) = script.heldout_scene_sets(tmp_path / "s", seed=5)
    assert s["rows"] == [2, 4, 0, 1] and ScriptedScene.made[0].draws_asked[-1] == (2, 0, 5)


def test_heldout_scene_sets_give_up_a_period_after_200_draws(scripted, tmp_path):
    scripted(draws=[[0, 4, 1, 5]], anchors=(0, 1))                  # a reference of period 0 every time
    assert script.heldout_scene_sets(tmp_path / "s", seed=5) == []
    assert len(ScriptedScene.made[0].draws_asked) == 200


def test_heldout_scene_sets_call_overlapping_dates_mixed(scripted, tmp_path):
    scripted(draws=[[0, 4, 2, 3]], anchors=(2, 3))                  # references 1900 and 2030, targets 2000-2001
    (s,) = script.heldout_scene_sets(tmp_path / "s", seed=5)
    assert s["direction"] == "mixed" and s["dates"] == [1900.0, 2030.0, 2000.0, 2001.0] and s["n_ref"] == 2


# ----------------------------------------------------------------------------- notre_dame_sets
@pytest.fixture
def notre_dame(tmp_path, monkeypatch, folder):
    """``configs/look1_eval_sets.json`` with two sets per cell, in a temporary repository; the tiny folder as ND."""
    def cell(name, rows):
        return {"sets": [{"name": f"{name}/{k}", "rows": rows[k], "n_ref": 3, "scored": [True, k == 1]}
                         for k in range(2)]}

    plan = {"period_edges": [1970.0, 2019.2877],
            "cells": {"modern->after": cell("modern->after", [[8, 9, 10, 16, 17], [11, 12, 13, 18, 19]]),
                      "after->modern": cell("after->modern", [[16, 17, 18, 8, 9], [20, 21, 22, 14, 15]]),
                      "old->modern": cell("old->modern", [[0, 1, 2, 8, 9], [3, 4, 5, 10, 11]])}}
    (tmp_path / "repo" / "configs").mkdir(parents=True)
    (tmp_path / "repo" / "configs" / "look1_eval_sets.json").write_text(json.dumps(plan))
    monkeypatch.setattr(script, "REPO", tmp_path / "repo")
    monkeypatch.setattr(script, "ND", folder)
    return folder


def test_notre_dame_sets_take_the_two_cells_across_the_fire(notre_dame):
    sets = script.notre_dame_sets(1)
    assert [(s["name"], s["direction"]) for s in sets] == [("25512_model0_v2/modern->after/1", "inputs_before"),
                                                          ("25512_model0_v2/after->modern/1", "inputs_after")]
    assert [s["rows"] for s in sets] == [[11, 12, 13, 18, 19], [20, 21, 22, 14, 15]]


def test_notre_dame_sets_keep_the_scored_flags_and_read_the_dates(notre_dame):
    first = script.notre_dame_sets(0)[0]
    assert first["scored"] == [True, False] and first["n_ref"] == 3 and first["dataset"] == str(notre_dame)
    assert first["dates"] == [round(float(DATES[r]), 3) for r in (8, 9, 10, 16, 17)]
    assert first["source"] == "configs/look1_eval_sets.json modern->after set 0"


def test_notre_dame_sets_refuse_a_set_index_the_plan_does_not_have(notre_dame):
    with pytest.raises(IndexError):
        script.notre_dame_sets(2)


# ----------------------------------------------------------------------------- main
@pytest.fixture
def plan_repo(notre_dame, tmp_path):
    """The temporary repository with a held-out list of two scenes."""
    other = write_folder(tmp_path / "5678_model1")
    plan = tmp_path / "repo" / "data" / "multiscene_plan"
    plan.mkdir(parents=True)
    (plan / "scenes_heldout.txt").write_text(f"{tmp_path / '1234_model0'}\n{other}\n")
    return SimpleNamespace(repo=tmp_path / "repo", scenes=["1234_model0", "5678_model1"])


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["make_benchmark_sets.py", *argv])
    script.main()


def test_main_writes_the_held_out_sets_then_the_notre_dame_sets(plan_repo, tmp_path, monkeypatch, capsys):
    out = tmp_path / "bench" / "nsc" / "sets.json"
    run(monkeypatch, "--out", str(out))
    sets = json.loads(out.read_text())
    assert [s["name"] for s in sets] == ["1234_model0/p0", "1234_model0/p1", "5678_model1/p0", "5678_model1/p1",
                                         "25512_model0_v2/modern->after/1", "25512_model0_v2/after->modern/1"]
    assert "6 sets, 24 scored targets" in capsys.readouterr().out              # 4 x 5, and 2 of each look1 set


def test_main_keeps_only_the_scenes_named(plan_repo, tmp_path, monkeypatch):
    out = tmp_path / "sets.json"
    run(monkeypatch, "--out", str(out), "--scenes", "5678_model1", "--nd-index", "0")
    names = [s["name"] for s in json.loads(out.read_text())]
    assert names == ["5678_model1/p0", "5678_model1/p1", "25512_model0_v2/modern->after/0",
                     "25512_model0_v2/after->modern/0"]


def test_main_draws_with_the_seed_given(plan_repo, tmp_path, monkeypatch):
    run(monkeypatch, "--out", str(tmp_path / "a.json"), "--seed", "3", "--scenes", "1234_model0")
    sets = json.loads((tmp_path / "a.json").read_text())
    assert sets[0]["source"] == "sampler seed 3, target period 0"
    assert sets[:2] == script.heldout_scene_sets(tmp_path / "1234_model0", 3)
