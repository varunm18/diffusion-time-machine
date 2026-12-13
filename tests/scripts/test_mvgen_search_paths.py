"""Unit tests for ``scripts/mvgen/search_paths.py``, the search of held-out scenes for camera paths whose dates differ most.

Covered:

* the choice of inputs on small hand-made scenes: ``triples`` (photos of one era with reliable depth, seeds by
  co-visibility or by a score, two partners sharing more than 30 points, no set twice, at most ``k``),
  ``best_other`` (the most co-visible usable photo with a look code of another era) and ``car_share`` (the share
  of car, bus, truck and van pixels in each photo's class map);
* ``score`` (content change beyond tone, colour, flicker, sharpness) on images with known values;
* ``frames_of`` with the sampler replaced by a recorder (``tests/scripts/sampling_stand_ins.py``) on the tiny
  scene folder of ``tests/test_mvgen_trainer.py`` at 512 px with look codes: the orbit, dolly and path cameras,
  the dates, looks, validity and dropped priors the targets are rendered with;
* ``main`` with the model replaced as well: candidate names and files, the dates and looks of the ``future`` and
  ``past`` directions, the donor fallbacks, ``--past-year``, ``--past-looks``, ``--future-looks``,
  ``--target-priors``, ``--seed-by cars``, renders shared between variants, and resuming from ``scores.json``.

Runs in MVGenMaster's environment, from its checkout (the script imports ``timemachine.mvgen.model``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# The tiny folder; importing the module also lets the ``src`` package find MVGenMaster's modules.
from tests.test_mvgen_trainer import write_folder  # noqa: E402
from tests.test_mvgen_look import write_look  # noqa: E402
from tests.helpers import load_script  # noqa: E402
from tests.scripts.sampling_stand_ins import FakeModel, FakePipeline, RenderRecorder, frame_value  # noqa: E402

from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig  # noqa: E402
from timemachine.mvgen.multiscene import scene_edges  # noqa: E402
from timemachine.mvgen.step import LossConfig  # noqa: E402

script = load_script("mvgen/search_paths")
render_path = sys.modules["render_path"]            # the path functions, as the script imports them
SIZE = 512                                          # the script opens scenes at their default resolution


# ----------------------------------------------------------------------------- triples, best_other, car_share
def covis_scene(depth_ok=(True,) * 5 + (False,)) -> SimpleNamespace:
    """Six photos; photo 5 shares most with photo 0 but has no reliable depth.

    Row sums among photos 0-4: 190, 230, 205, 116, 31; photo 4 shares more than 30 points with photo 3 only.
    """
    covis = np.array([[400, 100, 80, 10, 0, 500],
                      [100, 400, 90, 40, 0, 0],
                      [80, 90, 400, 35, 0, 0],
                      [10, 40, 35, 400, 31, 0],
                      [0, 0, 0, 31, 400, 0],
                      [500, 0, 0, 0, 0, 400]], dtype=np.uint16)
    return SimpleNamespace(covis=covis, usable=np.ones(6, dtype=bool), depth_ok=np.array(depth_ok),
                           look={"computed": np.ones(6, dtype=bool)})


def test_triples_seed_with_the_best_connected_photo_and_its_two_most_covisible_partners():
    assert script.triples(covis_scene(), np.ones(6, dtype=bool), k=1) == [[1, 0, 2]]


def test_triples_skip_a_set_already_found_and_a_seed_without_two_partners():
    # seeds 1, 2, 0, 3, 4: seeds 2 and 0 give the set of seed 1 again; seed 4 shares more than 30 points with 3 only
    assert script.triples(covis_scene(), np.ones(6, dtype=bool), k=10) == [[1, 0, 2], [3, 1, 2]]


def test_triples_leave_out_photos_without_reliable_depth_or_not_usable():
    scene = covis_scene()
    scene.usable[1] = False
    # photos 0, 2, 3, 4 are left: seeds 2, 0, 3, 4; seed 0 shares more than 30 points with photo 2 only
    assert script.triples(scene, np.ones(6, dtype=bool), k=10) == [[2, 0, 3], [3, 2, 4]]


def test_triples_need_partners_sharing_more_than_30_points():
    scene = covis_scene()
    scene.covis = np.full((6, 6), 30, dtype=np.uint16)
    assert script.triples(scene, np.ones(6, dtype=bool), k=3) == []


def test_triples_stay_inside_the_era():
    era = np.array([True, True, True, False, False, False])
    assert script.triples(covis_scene(), era, k=5) == [[1, 0, 2]]


def test_triples_of_an_era_with_fewer_than_three_photos_are_none():
    assert script.triples(covis_scene(), np.array([True, True, False, False, False, True]), k=5) == []


def test_triples_seed_by_the_score_when_given():
    score = np.array([0.1, 0.2, 0.3, 0.9, 0.5, 1.0])        # photo 5 scores highest but has no reliable depth
    assert script.triples(covis_scene(), np.ones(6, dtype=bool), k=5, seed_score=score) == [[3, 1, 2], [2, 1, 0]]


def test_best_other_is_the_most_covisible_photo_of_the_era():
    era = np.array([False, True, True, True, True, False])
    assert script.best_other(covis_scene(), 0, era) == 1


def test_best_other_needs_a_usable_photo_with_a_look_code():
    scene, era = covis_scene(), np.array([False, True, True, False, False, True])
    scene.look["computed"][5] = False                       # shares 500 points with photo 0, but has no code
    scene.usable[1] = False
    assert script.best_other(scene, 0, era) == 2


def test_best_other_is_the_first_candidate_when_none_shares_a_point():
    assert script.best_other(covis_scene(), 4, np.array([False, True, True, False, False, False])) == 1


def test_best_other_is_none_without_a_candidate():
    scene = covis_scene()
    scene.look["computed"][:] = False
    assert script.best_other(scene, 0, np.ones(6, dtype=bool)) is None


def test_car_share_counts_cars_buses_trucks_and_vans(tmp_path):
    labels = np.zeros((3, 4, 4), dtype=np.uint8)
    labels[0, 0, :] = script.CAR_CLASSES[0]                 # a quarter of photo a: cars
    labels[1, :2] = 80                                      # half of photo b: a bus
    labels[1, 2, 0] = 102                                   # and one van pixel
    labels[2] = 81                                          # photo c: not a vehicle class
    np.savez(tmp_path / "class_maps.npz", labels=labels, file_keys=np.array(["a.jpg", "b.jpg", "c.jpg"]))
    scene = SimpleNamespace(dataset_dir=tmp_path, views=pd.DataFrame({"file_key": ["b.jpg", "x.jpg", "a.jpg",
                                                                                   "c.jpg"]}))
    np.testing.assert_allclose(script.car_share(scene), [9 / 16, 0.0, 0.25, 0.0])    # x.jpg has no class map


# ----------------------------------------------------------------------------- score
def frames(*values, size=8) -> np.ndarray:
    """Flat RGB frames ``[len(values), size, size, 3]``; a value may be a grey level or an (r, g, b)."""
    return np.stack([np.broadcast_to(np.asarray(v, dtype=np.uint8), (size, size, 3)) for v in values]).copy()


def gradient(n=3, size=8) -> np.ndarray:
    ramp = np.linspace(0, 200, size)[None, :, None] + np.linspace(0, 40, size)[:, None, None]
    return np.repeat(np.broadcast_to(ramp, (size, size, 3))[None], n, 0).astype(np.uint8)


def test_score_of_two_identical_paths_changes_nothing():
    a = gradient()
    result = script.score(a, a.copy())
    assert result["change"] == 0.0 and result["colour"] == 0.0


def test_score_change_ignores_brightness_and_contrast():
    a = gradient()
    b = (a.astype(np.float32) * 0.5 + 30).astype(np.uint8)
    assert script.score(a, b)["change"] < 0.05


def test_score_change_sees_a_different_picture():
    a = gradient()
    assert script.score(a, a[:, :, ::-1])["change"] > 1.0


def test_score_colour_is_the_difference_of_mean_saturation():
    assert script.score(frames(128, 128), frames((255, 0, 0), (255, 0, 0)))["colour"] == pytest.approx(1.0)


def test_score_flicker_is_the_mean_change_between_consecutive_frames_of_both_dates():
    assert script.score(frames(0, 0, 0), frames(0, 51, 102))["flicker"] == pytest.approx(0.1)


def test_score_sharpness_is_the_mean_laplacian_magnitude_of_both_dates():
    board = (np.indices((8, 8)).sum(0) % 2 * 255).astype(np.uint8)
    checker = np.repeat(np.repeat(board[None, :, :, None], 3, -1), 2, 0)
    assert script.score(checker, frames(9, 9))["sharp"] == pytest.approx(4 * 255 / 2)


# ----------------------------------------------------------------------------- frames_of
@pytest.fixture(scope="module")
def look_folder(tmp_path_factory) -> Path:
    """The tiny folder at 512 px (rows 0-7 dated 1900 + 0.5 i, 8-15 2012 + 0.1 i, 16-23 2020 + 0.1 i) with codes."""
    folder = write_folder(tmp_path_factory.mktemp("search") / "scene", size=SIZE)
    write_look(folder, size=SIZE)
    return folder


@pytest.fixture(scope="module")
def scene(look_folder) -> MVGenScene:
    return MVGenScene(look_folder, ViewSamplingConfig(period_edges=scene_edges(look_folder)), require_depth=True,
                      scale="scene")


@pytest.fixture
def renders(monkeypatch) -> RenderRecorder:
    recorder = RenderRecorder()
    monkeypatch.setattr(script, "render_views", recorder)
    return recorder


REFS = [8, 10, 12]                  # cameras at x = 1.6, 2.0, 2.4, looking along +z; depth 2.0, 2.25, 2.5


def render_frames(scene, mode, renders, n=3, year=1890.0, loss=None, **options) -> dict:
    model = FakeModel(look_stats=scene.look["stats"])
    code = np.asarray(scene.look["codes"])[20]
    out = script.frames_of(model, FakePipeline(), loss or LossConfig(), scene, REFS, mode, n, year, code, 7, 2.5,
                           **options)
    call = renders.calls[-1]
    assert out.shape == (n, SIZE, SIZE, 3)
    return call


def test_frames_of_orbit_goes_around_the_first_input_at_its_median_depth(scene, renders):
    call = render_frames(scene, "orbit", renders)
    c2w = np.linalg.inv(call["sample"]["w2c"][3:].double().numpy())
    first = np.linalg.inv(call["sample"]["w2c"][0].double().numpy())
    np.testing.assert_allclose(c2w, render_path.orbit_path(first, 2.0, 0.1, 3), atol=1e-5)
    torch.testing.assert_close(call["sample"]["K"][3:], call["sample"]["K"][:1].repeat(3, 1, 1))


def test_frames_of_dolly_moves_back_from_the_first_input(scene, renders):
    call = render_frames(scene, "dolly", renders, dolly_distance=0.5)
    c2w = np.linalg.inv(call["sample"]["w2c"][3:].double().numpy())
    first = np.linalg.inv(call["sample"]["w2c"][0].double().numpy())
    np.testing.assert_allclose(c2w, render_path.dolly_path(first, 2.0, 0.5, 3), atol=1e-5)


def test_frames_of_path_interpolates_between_the_inputs_with_their_mean_intrinsics(scene, renders):
    call = render_frames(scene, "path", renders, n=4)
    x = np.sort(np.linalg.inv(call["sample"]["w2c"][3:].double().numpy())[:, 0, 3])
    assert (x > 1.6).all() and (x < 2.4).all() and len(x) == 4
    torch.testing.assert_close(call["sample"]["K"][3:], call["sample"]["K"][:3].mean(0, keepdim=True).repeat(4, 1, 1))


def test_frames_of_gives_the_pipeline_the_inputs_and_zeros_for_the_targets(scene, renders):
    call = render_frames(scene, "orbit", renders)
    sample, real = call["sample"], scene.make_sample(np.asarray(REFS), 3)
    torch.testing.assert_close(sample["images"][:3], real["images"])
    assert not sample["images"][3:].any() and not sample["depth"][3:].any() and sample["n_ref"] == 3


def test_frames_of_renders_the_targets_at_the_year_with_the_look_given(scene, renders):
    call = render_frames(scene, "orbit", renders, year=1890.0)
    torch.testing.assert_close(call["year"], torch.tensor([2012.0, 2012.2, 2012.4, 1890.0, 1890.0, 1890.0]))
    codes = np.asarray(scene.look["codes"])
    expected = scene.look["stats"].standardise(np.concatenate([codes[REFS], np.repeat(codes[20][None], 3, 0)]))
    np.testing.assert_allclose(call["look"].numpy(), expected, rtol=1e-6)
    assert call["look_known"].all() and call["valid"].all()
    assert (call["seed"], call["guidance"], call["uncond_dates"]) == (7, 2.5, "unknown")


def test_frames_of_drops_the_priors_as_the_run_was_trained_or_all_target_priors(scene, renders):
    trained = render_frames(scene, "orbit", renders, loss=LossConfig(cross_date_pixels="drop_all"))
    assert trained["dropped_prior_views"].tolist() == [False] * 3 + [True] * 3     # 1890 is in another period
    dropped = render_frames(scene, "orbit", renders, year=2012.2, drop_target_priors=True)
    assert dropped["dropped_prior_views"].tolist() == [False] * 3 + [True] * 3
    kept = render_frames(scene, "orbit", renders, year=2012.2)
    assert kept["dropped_prior_views"] is None and kept["dropped_pixel_views"] is None


def test_frames_of_hides_the_inputs_dates_when_the_run_showed_only_the_targets(scene, renders):
    call = render_frames(scene, "orbit", renders, loss=LossConfig(date_views="targets"))
    assert call["valid"].tolist() == [False] * 3 + [True] * 3


# ----------------------------------------------------------------------------- main
def run(monkeypatch, look_folder, out, *extra) -> dict:
    """``main`` on the tiny folder (one triple per direction, two orbit frames); returns ``scores.json``."""
    model = FakeModel(look_stats=MVGenScene(look_folder, require_depth=False).look["stats"])
    monkeypatch.setattr(script, "load_finetuned", lambda checkpoint, model_dir: (model, {
        "train_config": {"loss": {"precision": "fp32"}}}))
    monkeypatch.setattr(sys, "argv", ["search_paths.py", "--checkpoint", "ck.pt", "--out", str(out), "--scenes",
                                      str(look_folder), "--donor-fallback", str(look_folder), "3", "--frames", "2",
                                      "--per-direction", "1", "--modes", "orbit", *extra])
    script.main()
    return json.loads((out / "scores.json").read_text())


def years_of(call) -> list[float]:
    return sorted(set(call["year"][3:].tolist()))


def test_main_renders_each_triple_at_two_dates_and_writes_its_frames(look_folder, tmp_path, monkeypatch, renders):
    out = tmp_path / "out"
    scores = run(monkeypatch, look_folder, out, "--directions", "future", "--guidance", "3")
    (name, meta), = scores.items()
    refs = meta["refs"]
    assert name == f"scene__future__{'-'.join(map(str, refs))}__orbit__g3" and all(r < 8 for r in refs)
    old_year = float(np.round(np.median(1900 + 0.5 * np.array(refs))))
    assert [d["year"] for d in meta["dates"]] == [old_year, 2015.0] and len(renders.calls) == 2
    for year in (f"{old_year:.0f}", "2015"):
        assert sorted(p.name for p in (out / name / year).iterdir()) == ["f00.jpg", "f01.jpg"]
    assert sorted(p.name for p in (out / name).glob("input*.jpg")) == ["input0.jpg", "input1.jpg", "input2.jpg"]
    assert json.loads((out / name / "meta.json").read_text()) == meta
    assert meta["input_dates"] == [round(1900 + 0.5 * r, 2) for r in refs] and meta["guidance"] == 3.0


def test_main_scores_the_two_renders_of_a_candidate(look_folder, tmp_path, monkeypatch, renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "future")
    (meta,) = scores.values()
    first, second = (np.stack([np.full((SIZE, SIZE, 3), frame_value(call, view), np.uint8) for view in (3, 4)])
                     for call in (0, 1))
    assert meta["score"] == pytest.approx(script.score(first, second))


def test_main_gives_2015_the_look_of_the_modern_photo_that_sees_most_of_the_first_input(look_folder, tmp_path,
                                                                                       monkeypatch, renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "future")
    (meta,) = scores.values()
    codes = MVGenScene(look_folder, require_depth=False).look["codes"]
    donor = script.best_other(MVGenScene(look_folder), meta["refs"][0], np.arange(24) >= 8)
    assert [d["look"] for d in meta["dates"]] == ["inputs", f"row {donor}"]
    stats = MVGenScene(look_folder, require_depth=False).look["stats"]
    np.testing.assert_allclose(renders.calls[0]["look"][3:].numpy(), np.repeat(
        stats.standardise(codes[meta["refs"][0]])[None], 2, 0), rtol=1e-6)
    np.testing.assert_allclose(renders.calls[1]["look"][3:].numpy(), np.repeat(
        stats.standardise(codes[donor])[None], 2, 0), rtol=1e-6)


def test_main_uses_the_fallback_look_for_2015_when_the_scene_has_no_modern_donor(look_folder, tmp_path, monkeypatch,
                                                                                renders):
    monkeypatch.setattr(script, "best_other", lambda scene, row, era: None)
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "future")
    (meta,) = scores.values()
    assert meta["dates"][1] == {"year": 2015.0, "look": "fallback"}
    scene_look = MVGenScene(look_folder, require_depth=False).look
    np.testing.assert_allclose(renders.calls[1]["look"][3].numpy(), scene_look["stats"].standardise(
        scene_look["codes"][3]), rtol=1e-6)                         # row 3 of the --donor-fallback folder


def test_main_renders_the_past_at_the_old_donors_date_with_its_look(look_folder, tmp_path, monkeypatch, renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "past")
    (name, meta), = scores.items()
    donor = script.best_other(MVGenScene(look_folder), meta["refs"][0], np.arange(24) < 8)
    assert "__past__" in name and all(r >= 8 for r in meta["refs"])
    assert meta["dates"] == [{"year": 2015.0, "look": "inputs"},
                             {"year": float(np.round(1900 + 0.5 * donor)), "look": f"row {donor}"}]


def test_main_renders_the_past_at_the_year_given(look_folder, tmp_path, monkeypatch, renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "past", "--past-year", "1875")
    (meta,) = scores.values()
    assert meta["dates"][1]["year"] == 1875.0 and years_of(renders.calls[1]) == [1875.0]


def test_main_renders_the_past_of_a_scene_without_old_photos_in_1930_with_the_inputs_look(look_folder, tmp_path,
                                                                                         monkeypatch, renders):
    monkeypatch.setattr(script, "best_other", lambda scene, row, era: None)
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "past")
    (name, meta), = scores.items()
    assert meta["dates"] == [{"year": 2015.0, "look": "inputs"}, {"year": 1930.0, "look": "inputs"}]
    assert not name.endswith("own")                                 # no suffix: the only variant


def test_main_makes_one_candidate_per_past_look_and_renders_the_shared_date_once(look_folder, tmp_path, monkeypatch,
                                                                                 renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "past", "--past-looks", "donor", "own")
    assert sorted(name.rsplit("__", 1)[1] for name in scores) == ["look-donor", "look-own"]
    assert len(renders.calls) == 3                                  # 2015 with the inputs' look serves both
    own = next(meta for name, meta in scores.items() if name.endswith("look-own"))
    assert [d["look"] for d in own["dates"]] == ["inputs", "inputs"]


def test_main_makes_one_candidate_per_future_look(look_folder, tmp_path, monkeypatch, renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "future", "--future-looks", "own")
    (name, meta), = scores.items()
    assert name.endswith("__look-own") and [d["look"] for d in meta["dates"]] == ["inputs", "inputs"]


def test_main_renders_each_prior_setting_as_its_own_candidate(look_folder, tmp_path, monkeypatch, renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "future", "--target-priors", "keep",
                 "drop")
    assert sorted(name.rsplit("__", 1)[1] for name in scores) == ["priors-drop", "priors-keep"]
    assert [c["dropped_prior_views"] is None for c in renders.calls] == [True, True, False, False]
    assert {meta["target_priors"] for meta in scores.values()} == {"keep", "drop"}


def test_main_renders_each_guidance_and_mode(look_folder, tmp_path, monkeypatch, renders):
    scores = run(monkeypatch, look_folder, tmp_path / "out", "--directions", "future", "--guidance", "1.5", "4",
                 "--modes", "orbit", "dolly")
    assert sorted(name.split("__", 3)[3] for name in scores) == ["dolly__g1.5", "dolly__g4", "orbit__g1.5",
                                                                 "orbit__g4"]
    assert len(renders.calls) == 8 and {c["guidance"] for c in renders.calls} == {1.5, 4.0}


def test_main_skips_the_candidates_already_scored(look_folder, tmp_path, monkeypatch, renders):
    out = tmp_path / "out"
    first = run(monkeypatch, look_folder, out, "--directions", "future")
    calls = len(renders.calls)
    again = run(monkeypatch, look_folder, out, "--directions", "future", "past")
    assert len(renders.calls) == calls + 2 and set(first) < set(again) and len(again) == 2


def test_main_seeds_the_triples_by_cars_when_asked(look_folder, tmp_path, monkeypatch, renders):
    seen, real = [], script.triples
    monkeypatch.setattr(script, "triples", lambda scene, era, k, seed_score=None: seen.append(seed_score) or
                        real(scene, era, k, seed_score))
    monkeypatch.setattr(script, "car_share", lambda scene: np.arange(24, dtype=float))
    run(monkeypatch, look_folder, tmp_path / "cars", "--directions", "future", "--seed-by", "cars")
    assert seen[-1].tolist() == list(range(24))
    run(monkeypatch, look_folder, tmp_path / "covis", "--directions", "future")
    assert seen[-1] is None


def test_main_reads_the_held_out_list_when_no_scenes_are_given(look_folder, tmp_path, monkeypatch, renders):
    plan = tmp_path / "repo" / "data" / "multiscene_plan"
    plan.mkdir(parents=True)
    (plan / "scenes_heldout.txt").write_text(f"{look_folder}\n")
    monkeypatch.setattr(script, "REPO", tmp_path / "repo")
    model = FakeModel(look_stats=MVGenScene(look_folder, require_depth=False).look["stats"])
    monkeypatch.setattr(script, "load_finetuned", lambda checkpoint, model_dir: (model, {}))
    monkeypatch.setattr(sys, "argv", ["search_paths.py", "--checkpoint", "ck.pt", "--out", str(tmp_path / "out"),
                                      "--donor-fallback", str(look_folder), "0", "--frames", "2", "--per-direction",
                                      "1", "--modes", "orbit", "--directions", "past"])
    script.main()
    assert len(json.loads((tmp_path / "out" / "scores.json").read_text())) == 1
