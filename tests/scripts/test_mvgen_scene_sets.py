"""Unit tests of ``scripts/mvgen/scene_sets.py``, which draws cross-period view sets of a scene for date sweeps.

Covered, one behaviour per test: every set's targets share one period and its references all come from another;
sets are distinct, at most ``per_period`` per period, references first; a period without anchors gets a note
instead of a set; the scene's sampling settings are restored; drawing is reproducible per seed; ``--heldout-only``
draws only among the views the multi-scene run holds out; the command line writes the rows file and the notes.

The scene is the 24-view stand-in of ``tests/test_mvgen_trainer.py`` (rows 0-7 from 1900-1903, 8-15 from 2012,
16-23 from 2020; one period edge, 1970). Runs in MVGenMaster's environment, from its checkout:

    cd external/MVGenMaster && .venv/bin/python -m pytest ../../tests/scripts/test_mvgen_scene_sets.py
"""
import json
import sys

import numpy as np
import pytest

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

from tests.test_mvgen_trainer import SIZE, write_folder  # noqa: E402  (first: lets ``src`` find MVGenMaster's modules)
from tests.helpers import load_script  # noqa: E402
from timemachine.data.holdout import HoldoutConfig  # noqa: E402
from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig  # noqa: E402

scene_sets = load_script("mvgen/scene_sets")


@pytest.fixture
def folder(tmp_path):
    return write_folder(tmp_path / "scene", size=SIZE)


def open_scene(folder, **config) -> MVGenScene:
    sampling = ViewSamplingConfig(period_edges=(1970.0,), cross_period_prob=1.0, **config)
    return MVGenScene(folder, sampling, resolution=SIZE, require_depth=True, scale="scene")


def test_targets_share_one_period_and_references_come_from_another(folder):
    scene = open_scene(folder)
    sets, _ = scene_sets.draw_sets(scene, per_period=3)
    assert sets
    for rows in sets:
        refs, targets = np.array(rows[:3]), np.array(rows[3:])
        assert len(set(scene.period[targets])) == 1
        assert not np.isin(scene.period[refs], scene.period[targets]).any()


def test_at_most_per_period_distinct_sets_per_period(folder):
    scene = open_scene(folder)
    sets, _ = scene_sets.draw_sets(scene, per_period=2)
    periods = [int(scene.period[rows[-1]]) for rows in sets]
    assert sorted(periods) == [0, 0, 1, 1]
    assert len({tuple(rows) for rows in sets}) == len(sets)


def test_each_set_has_a_note_with_its_period_and_dates(folder):
    sets, notes = scene_sets.draw_sets(open_scene(folder), per_period=1)
    assert len(notes) == len(sets) == 2
    assert notes[0].startswith("set 0: targets period 0 dates [19") and "references dates [20" in notes[0]
    assert notes[1].startswith("set 1: targets period 1 dates [20")


def test_a_period_without_anchors_gets_a_note_and_no_set(folder):
    scene = open_scene(folder)
    scene.hold_out(np.arange(8))                     # no old view can anchor (or be a reference) any more
    sets, notes = scene_sets.draw_sets(scene, per_period=1)
    assert notes[0] == "period 0: no anchor, no set"
    assert all(scene.period[rows[-1]] == 1 for rows in sets)


def test_the_scenes_sampling_settings_are_restored(folder):
    scene = open_scene(folder)
    before = scene.config
    scene_sets.draw_sets(scene, per_period=1)
    assert scene.config == before


def test_drawing_is_reproducible_and_depends_on_the_seed(folder):
    first = scene_sets.draw_sets(open_scene(folder), per_period=3, seed=0)[0]
    assert first == scene_sets.draw_sets(open_scene(folder), per_period=3, seed=0)[0]
    assert first != scene_sets.draw_sets(open_scene(folder), per_period=3, seed=1)[0]


def test_heldout_only_keeps_exactly_the_views_the_multi_scene_run_holds_out(folder, monkeypatch):
    # The stand-in is too small for its real 10% to anchor a sample: the run's hold-out is stood in for by
    # the old views and half the modern ones, and the test checks the rule asked for and the views kept.
    scene = open_scene(folder)
    asked = []

    def holdout_rows(cfg, extra_rows=()):
        asked.append(cfg)
        return np.arange(16)

    monkeypatch.setattr(scene, "holdout_rows", holdout_rows)
    scene_sets.keep_only_heldout(scene)
    assert asked == [HoldoutConfig(fraction=0.1, seed=7)]
    np.testing.assert_array_equal(np.flatnonzero(scene.target_ok), np.arange(16))


def test_the_command_line_writes_the_rows_file_and_the_notes(folder, tmp_path, monkeypatch, capsys):
    out = tmp_path / "sets" / "scene.json"
    monkeypatch.setattr(sys, "argv", ["scene_sets.py", "--dataset", str(folder), "--out", str(out),
                                      "--per-period", "1"])
    scene_sets.main()
    sets = json.loads(out.read_text())
    assert len(sets) == 2 and all(len(rows) == 8 for rows in sets)
    assert out.with_suffix(".txt").read_text().count("set ") == 2
    assert "2 sets written to" in capsys.readouterr().out
