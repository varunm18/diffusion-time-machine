"""Unit tests of ``timemachine.mvgen.multiscene``: many scene folders as one stream of training samples.

Covered, one behaviour per test:

* ``scene_edges``: the period edges of ``scene.json``, the known edges of scenes built before the file named
  them (Notre-Dame's fire), and the 1970 default;
* ``old_first_weights``: the anchor-period weights of ``--old-anchor-share`` and every case where it leaves
  the scene alone (too few old anchors, no other period, a natural share already large enough);
* ``SceneMixture``: square-root scene shares and fixed shares; which hold-out each scene gets (by component
  for a scene with changed regions, 10% of views per era otherwise); scenes left out when nothing can be
  drawn; the old-anchor weights reaching each scene; the deterministic per-number pick and samples; the
  summary table; one look standardisation for all scenes and the borrowed tone curves.

The scene folders are the 24-view stand-ins of ``tests/test_mvgen_trainer.py`` (rows 0-7 from 1900-1903,
8-15 from 2012, 16-23 from 2020), with look codes written as ``tests/test_mvgen_look.py`` does. Runs in
MVGenMaster's environment, from its checkout:

    cd external/MVGenMaster && .venv/bin/python -m pytest ../../tests/test_mvgen_multiscene.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# The folder builder first: importing it lets the ``src`` package find MVGenMaster's modules.
from tests.test_mvgen_trainer import SIZE, write_folder  # noqa: E402
from tests.test_mvgen_look import paint, write_look  # noqa: E402
from timemachine.data.holdout import HoldoutConfig  # noqa: E402
from timemachine.mvgen import multiscene  # noqa: E402
from timemachine.mvgen.data import SCENE_FILE, MVGenScene, ViewSamplingConfig  # noqa: E402
from timemachine.mvgen.look import LOOK_FILE, LookStats, write_look_file  # noqa: E402
from timemachine.mvgen.multiscene import (  # noqa: E402
    DEFAULT_EDGES, KNOWN_EDGES, LOOK1_HOLDOUT, MIN_OLD_ANCHORS, LookSettings, SceneMixture, old_first_weights,
    scene_edges,
)


# ----------------------------------------------------------------------------- scene folders
def scene_folder(root: Path, name: str, scene_id: int = 0, edges=None, unusable=()) -> Path:
    """A 24-view stand-in folder named ``name``; ``edges``: the period edges written into ``scene.json``;
    ``unusable``: rows marked not usable (a smaller scene)."""
    folder = write_folder(root / name, size=SIZE)
    scene = json.loads((folder / SCENE_FILE).read_text())
    scene["scene_id"] = scene_id
    if edges is not None:
        scene["period_edges"] = list(edges)
    (folder / SCENE_FILE).write_text(json.dumps(scene))
    if len(unusable):
        views = pd.read_parquet(folder / "views.parquet")
        views.loc[list(unusable), "usable"] = False
        views.to_parquet(folder / "views.parquet", index=False)
    return folder


def mixture(folders, **options) -> SceneMixture:
    return SceneMixture(folders, ViewSamplingConfig(), resolution=SIZE, **options)


def no_holdout(monkeypatch) -> list[HoldoutConfig]:
    """Make every scene hold nothing out (shares then depend on the usable views only) and record the
    hold-out settings the mixture asked for."""
    asked = []

    def holdout_rows(self, cfg, extra_rows=()):
        asked.append(cfg)
        return np.array([], dtype=int)

    monkeypatch.setattr(MVGenScene, "holdout_rows", holdout_rows)
    return asked


@pytest.fixture
def two(tmp_path) -> list[Path]:
    """A full scene and one with 16 of its 24 views usable."""
    return [scene_folder(tmp_path, "big"), scene_folder(tmp_path, "small", unusable=range(16, 24))]


# ----------------------------------------------------------------------------- scene_edges
def test_scene_edges_reads_the_edges_scene_json_names(tmp_path):
    folder = scene_folder(tmp_path, "s", edges=[1945, 2001.5])
    assert scene_edges(folder) == (1945.0, 2001.5)


def test_scene_edges_default_to_1970_when_scene_json_names_none(tmp_path):
    assert scene_edges(scene_folder(tmp_path, "s", scene_id=4)) == DEFAULT_EDGES == (1970.0,)


def test_notre_dame_built_before_scene_json_named_edges_gets_the_fire_edge(tmp_path):
    assert scene_edges(scene_folder(tmp_path, "nd", scene_id=25512)) == KNOWN_EDGES[25512]


def test_edges_in_scene_json_win_over_the_known_edges(tmp_path):
    assert scene_edges(scene_folder(tmp_path, "nd", scene_id=25512, edges=[1900])) == (1900.0,)


def test_scene_edges_are_floats(tmp_path):
    edges = scene_edges(scene_folder(tmp_path, "s", edges=[1970]))
    assert all(isinstance(edge, float) for edge in edges)


# ----------------------------------------------------------------------------- old_first_weights
def test_old_first_weights_give_period_zero_the_share_and_keep_the_other_proportions():
    periods = np.array([0] * 10 + [1] * 60 + [2] * 30)
    weights = old_first_weights(periods, 3, share=0.25, min_old=10)
    assert weights[0] == 0.25
    np.testing.assert_allclose(weights[1:], [0.75 * 60 / 90, 0.75 * 30 / 90])
    assert sum(weights) == pytest.approx(1.0)


def test_old_first_weights_leave_a_scene_with_too_few_old_anchors_alone():
    periods = np.array([0] * 9 + [1] * 90)
    assert old_first_weights(periods, 2, share=0.3, min_old=10) is None


def test_old_first_weights_default_minimum_is_the_module_constant():
    periods = np.array([0] * (MIN_OLD_ANCHORS - 1) + [1] * 200)
    assert old_first_weights(periods, 2, share=0.3) is None
    periods = np.array([0] * MIN_OLD_ANCHORS + [1] * 200)
    assert old_first_weights(periods, 2, share=0.3) is not None


def test_old_first_weights_need_another_period_to_take_the_rest_from():
    assert old_first_weights(np.zeros(50, dtype=int), 2, share=0.3, min_old=1) is None


def test_old_first_weights_do_nothing_when_old_anchors_are_already_drawn_often_enough():
    periods = np.array([0] * 40 + [1] * 60)
    assert old_first_weights(periods, 2, share=0.4, min_old=1) is None      # natural share 0.4 already
    assert old_first_weights(periods, 2, share=0.41, min_old=1) is not None


def test_old_first_weights_have_one_weight_per_period_even_for_an_empty_one():
    periods = np.array([0] * 10 + [2] * 90)                 # period 1 has no anchor
    weights = old_first_weights(periods, 3, share=0.2, min_old=1)
    assert len(weights) == 3 and weights[1] == 0.0


# ----------------------------------------------------------------------------- shares
def test_shares_are_proportional_to_the_square_root_of_the_training_views(two, monkeypatch):
    no_holdout(monkeypatch)
    mix = mixture(two)
    expected = np.sqrt([24.0, 16.0]) / np.sqrt([24.0, 16.0]).sum()
    np.testing.assert_allclose(mix.shares, expected)


def test_a_fixed_share_is_kept_exactly_and_the_rest_split_by_size(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    folders = [scene_folder(tmp_path, "nd"), scene_folder(tmp_path, "a"),
               scene_folder(tmp_path, "b", unusable=range(16, 24))]
    mix = mixture(folders, fixed_shares={"nd": 0.15})
    assert mix.shares[0] == pytest.approx(0.15)
    rest = np.sqrt([24.0, 16.0]) / np.sqrt([24.0, 16.0]).sum() * 0.85
    np.testing.assert_allclose(mix.shares[1:], rest)
    assert mix.shares.sum() == pytest.approx(1.0)


def test_a_fixed_share_of_a_scene_not_in_the_mixture_changes_nothing(two, monkeypatch):
    no_holdout(monkeypatch)
    np.testing.assert_allclose(mixture(two, fixed_shares={"absent": 0.5}).shares, mixture(two).shares)


def test_fixed_shares_that_leave_nothing_for_the_others_are_refused(two, monkeypatch):
    no_holdout(monkeypatch)
    with pytest.raises(ValueError, match="leave nothing"):
        mixture(two, fixed_shares={"big": 1.0})


# ----------------------------------------------------------------------------- hold-out
def test_a_scene_without_changed_regions_holds_out_ten_percent_of_its_views_per_era(two, monkeypatch):
    asked = no_holdout(monkeypatch)
    mixture(two, holdout_fraction=0.1)
    assert asked == [HoldoutConfig(fraction=0.1, seed=7)] * 2


def test_a_scene_with_changed_regions_is_held_out_by_component_with_look1s_settings(tmp_path, monkeypatch):
    asked = no_holdout(monkeypatch)
    monkeypatch.setattr(MVGenScene, "has_regions", property(lambda self: self.dataset_dir.name == "nd"))
    mixture([scene_folder(tmp_path, "nd", edges=[1970, 2019.2877]), scene_folder(tmp_path, "other")])
    assert asked[0] == HoldoutConfig(**{**LOOK1_HOLDOUT, "era_edges": (1970.0, 2019.2877)})
    assert asked[1].by == "view"


def test_held_out_views_are_never_training_views_of_the_mixture(two):
    mix = mixture(two)
    for scene in mix.scenes:
        assert scene.heldout.any()
        assert not (scene.target_ok & scene.heldout).any()


def test_each_scene_keeps_its_own_period_edges(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    mix = mixture([scene_folder(tmp_path, "a", edges=[1950]), scene_folder(tmp_path, "b", edges=[1970, 2015])])
    assert [s.config.period_edges for s in mix.scenes] == [(1950.0,), (1970.0, 2015.0)]


def test_a_scene_with_nothing_left_to_draw_is_left_out_and_named(tmp_path, monkeypatch, capsys):
    no_holdout(monkeypatch)
    kept = scene_folder(tmp_path, "kept")
    empty = scene_folder(tmp_path, "empty")
    real_hold_out = MVGenScene.hold_out

    def hold_out(self, rows):
        real_hold_out(self, rows)
        if self.dataset_dir.name == "empty":
            self.anchors = np.array([], dtype=int)

    monkeypatch.setattr(MVGenScene, "hold_out", hold_out)
    mix = mixture([kept, empty])
    assert mix.names == ["kept"] and len(mix.scenes) == 1
    assert "empty: no sample can be drawn" in capsys.readouterr().out


def test_a_mixture_without_any_drawable_scene_is_refused(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    real_hold_out = MVGenScene.hold_out

    def hold_out(self, rows):
        real_hold_out(self, rows)
        self.anchors = np.array([], dtype=int)

    monkeypatch.setattr(MVGenScene, "hold_out", hold_out)
    with pytest.raises(ValueError, match="no scene"):
        mixture([scene_folder(tmp_path, "a")])


# ----------------------------------------------------------------------------- old anchors
def test_old_anchor_share_off_leaves_the_scenes_natural_anchor_weights(two, monkeypatch):
    no_holdout(monkeypatch)
    assert all(scene.config.anchor_period_weights is None for scene in mixture(two).scenes)


def test_old_anchor_share_reaches_each_scene_with_its_own_anchor_periods(two, monkeypatch):
    no_holdout(monkeypatch)
    calls = []

    def weights(anchor_period, n_periods, share):
        calls.append((anchor_period.copy(), n_periods, share))
        return old_first_weights(anchor_period, n_periods, share, min_old=1)

    monkeypatch.setattr(multiscene, "old_first_weights", weights)
    mix = mixture(two, old_anchor_share=0.6)         # old anchors: 8 of 24 and 8 of 16
    assert [c[1:] for c in calls] == [(2, 0.6), (2, 0.6)]
    for scene, (periods, _, _) in zip(mix.scenes, calls):
        np.testing.assert_array_equal(periods, scene.period[scene.anchors])
        assert scene.config.anchor_period_weights == pytest.approx((0.6, 0.4))


def test_old_anchor_share_leaves_a_scene_with_few_old_anchors_alone(two, monkeypatch):
    no_holdout(monkeypatch)                 # 8 old views: fewer than MIN_OLD_ANCHORS can anchor
    assert all(s.config.anchor_period_weights is None for s in mixture(two, old_anchor_share=0.5).scenes)


# ----------------------------------------------------------------------------- samples
def test_the_pick_depends_on_the_seed_and_number_alone(two, monkeypatch):
    no_holdout(monkeypatch)
    first, again = mixture(two, seed=3), mixture(two, seed=3)
    assert [first.pick(n) for n in range(50)] == [again.pick(n) for n in range(50)]
    assert [first.pick(n) for n in range(50)] != [mixture(two, seed=4).pick(n) for n in range(50)]


def test_scenes_are_picked_in_proportion_to_their_shares(two, monkeypatch):
    no_holdout(monkeypatch)
    mix = mixture(two, fixed_shares={"small": 0.2})
    picked = np.array([mix.pick(n)[0] for n in range(4000)])
    assert np.mean(picked == 1) == pytest.approx(0.2, abs=0.025)


def test_the_index_inside_a_scene_is_one_of_its_samples(two, monkeypatch):
    no_holdout(monkeypatch)
    mix = mixture(two)
    for number in range(100):
        scene, index = mix.pick(number)
        assert 0 <= index < len(mix.scenes[scene])


def test_a_sample_comes_from_its_scene_and_carries_its_period_edges(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    mix = mixture([scene_folder(tmp_path, "a", edges=[1950]), scene_folder(tmp_path, "b", edges=[1970, 2015])])
    for number in range(6):
        s, index = mix.pick(number)
        sample = mix[number]
        assert sample["scene"] == s
        assert sample["period_edges"] == mix.scenes[s].config.period_edges


def test_the_same_number_gives_the_same_sample(two, monkeypatch):
    no_holdout(monkeypatch)
    a, b = mixture(two)[7], mixture(two)[7]
    assert a.keys() == b.keys()
    for key, value in a.items():
        if hasattr(value, "shape"):
            np.testing.assert_array_equal(np.asarray(value), np.asarray(b[key]))
        else:
            assert value == b[key]


def test_the_summary_lists_every_scene_with_its_share_and_old_anchors(two, monkeypatch):
    no_holdout(monkeypatch)
    mix = mixture(two)
    lines = mix.summary().splitlines()
    assert lines[0].split()[:3] == ["scene", "training", "held"]
    assert [line.split()[0] for line in lines[1:]] == ["big", "small"]
    assert f"{mix.shares[0]:6.3f}".strip() in lines[1]
    assert "anchor period weights" not in mix.summary()


def test_the_summary_shows_anchor_period_weights_when_set(two, monkeypatch):
    no_holdout(monkeypatch)
    monkeypatch.setattr(multiscene, "old_first_weights", lambda periods, n, share: (share, 1 - share))
    assert "anchor period weights [0.3, 0.7]" in mixture(two, old_anchor_share=0.3).summary()


# ----------------------------------------------------------------------------- look codes
def look_scene_folder(root: Path, name: str, toned: bool = True) -> Path:
    """A stand-in folder with textured views and look codes; ``toned=False``: no toned print of its own."""
    folder = scene_folder(root, name)
    paint(folder)
    write_look(folder)
    if not toned:
        with np.load(folder / LOOK_FILE) as stored:
            arrays = {key: stored[key] for key in stored.files if key != "config"}
            config = json.loads(str(stored["config"]))
        arrays["toned_rows"] = np.array([], dtype=np.int64)
        arrays["toned_curves"] = np.zeros((0, *arrays["toned_curves"].shape[1:]), dtype=np.float32)
        arrays["tone"] = np.where(arrays["tone"] == "toned", "colour", arrays["tone"])
        write_look_file(folder, arrays, config)
    return folder


def test_looks_need_look_codes_in_every_scene(two, monkeypatch):
    no_holdout(monkeypatch)
    with pytest.raises(ValueError, match="no look codes in \\['big', 'small'\\]"):
        mixture(two, look=LookSettings())


def test_one_look_standardisation_is_computed_from_every_scenes_training_views(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    folders = [look_scene_folder(tmp_path, "a"), look_scene_folder(tmp_path, "b")]
    mix = mixture(folders, look=LookSettings(grey=0.0, toned=0.0))
    codes = np.concatenate([np.asarray(s.look["codes"])[s.target_ok & np.asarray(s.look["computed"], bool)]
                            for s in mix.scenes])
    expected = LookStats.from_codes(codes)
    np.testing.assert_allclose(mix.look_stats.mean, expected.mean)
    np.testing.assert_allclose(mix.look_stats.sd, expected.sd)
    assert all(look.stats is mix.look_stats for look in mix.looks)


def test_fixed_look_statistics_are_kept(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    folders = [look_scene_folder(tmp_path, "a")]
    fixed = LookStats(mean=np.zeros(24, dtype=np.float32), sd=np.ones(24, dtype=np.float32))
    assert mixture(folders, look=LookSettings(grey=0.0, toned=0.0), look_stats_fixed=fixed).look_stats is fixed


def test_a_scene_without_toned_prints_borrows_the_pooled_tone_curves(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    folders = [look_scene_folder(tmp_path, "own"), look_scene_folder(tmp_path, "none", toned=False)]
    mix = mixture(folders, look=LookSettings(grey=0.1, toned=0.05))
    own, borrowed = mix.looks
    assert own.toned == borrowed.toned == 0.05
    np.testing.assert_array_equal(borrowed.curves, np.asarray(mix.scenes[0].look["toned_curves"]))


def test_without_the_medium_conversion_no_curves_are_borrowed(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    folders = [look_scene_folder(tmp_path, "own"), look_scene_folder(tmp_path, "none", toned=False)]
    mix = mixture(folders, look=LookSettings(grey=0.0, toned=0.0))
    assert all(look.toned == 0.0 for look in mix.looks)


def test_a_sample_with_looks_carries_the_look_inputs(tmp_path, monkeypatch):
    no_holdout(monkeypatch)
    plain = mixture([look_scene_folder(tmp_path, "a")])[3]
    looked = mixture([look_scene_folder(tmp_path / "x", "a")], look=LookSettings(grey=0.0, toned=0.0))[3]
    assert set(looked) > set(plain)
