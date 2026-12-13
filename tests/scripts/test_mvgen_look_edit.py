"""Unit tests for ``scripts/mvgen/look_edit.py``, which re-renders one photo with class colours of its look code changed.

Covered:

* ``parse_variant`` (``name:class=r,g,b;...``: names, colours, empty edits, unknown classes refused) and ``label``
  (white text, one swatch per changed colour, right to left, on a copy);
* ``main`` with the model replaced (``load_finetuned`` by a model that is never loaded, ``render_views`` by a
  recorder; ``tests/scripts/sampling_stand_ins.py``) on the tiny scene folder of ``tests/test_mvgen_trainer.py``
  at the script's 512 px crops, with class maps and look codes (``tests/test_mvgen_look.write_look``): the
  baseline and every variant rendered once per prior setting; the references' own code and the targets' edited
  code; ``--consistent-global`` (the mean colour moved by the class's share of the pixels, not for a class the
  photo does not show); ``--look-guidance``; dropped target priors; the photo's own date for every view; and
  the files (``input.png``, ``meta.json``, one image per variant, the sheet), with ``--tag``.

Runs in MVGenMaster's environment, from its checkout (the script imports ``timemachine.mvgen.model``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageFont

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# The tiny folder; importing the module also lets the ``src`` package find MVGenMaster's modules.
from tests.test_mvgen_trainer import write_folder  # noqa: E402
from tests.test_mvgen_look import write_look  # noqa: E402
from tests.helpers import load_script  # noqa: E402
from tests.scripts.sampling_stand_ins import FakeModel, RenderRecorder, frame_value  # noqa: E402

from timemachine.mvgen.data import MVGenScene  # noqa: E402
from timemachine.mvgen.look import LOOK_CLASSES, class_slice  # noqa: E402
from timemachine.mvgen.probes import to_uint8  # noqa: E402

script = load_script("mvgen/look_edit")
SIZE = 512                          # the script opens the scene at its default resolution
ROW = 8                             # a modern view of the tiny folder (2012.0); its class map has sky and vegetation
SKY, VEG, WATER = (class_slice(LOOK_CLASSES.index(name)) for name in ("sky", "vegetation", "water"))
ORANGE, BROWN = [0.95, 0.58, 0.32], [0.62, 0.38, 0.12]


@pytest.fixture(autouse=True)
def any_font(monkeypatch):
    """The labels use DejaVu from /usr/share/fonts, which not every node has: Pillow's own font stands in."""
    real_truetype = ImageFont.truetype

    def stand_in(font, size=10, *args, **kwargs):          # load_default itself calls truetype with its own font
        if isinstance(font, (str, Path)) and not Path(font).exists():
            return ImageFont.load_default(size)
        return real_truetype(font, size, *args, **kwargs)

    monkeypatch.setattr(script.ImageFont, "truetype", stand_in)


@pytest.fixture(scope="module")
def scene_folder(tmp_path_factory) -> tuple[Path, dict]:
    """The tiny folder at 512 px with class maps (sky on top, vegetation in every second view) and look codes."""
    folder = write_folder(tmp_path_factory.mktemp("edit") / "scene", size=SIZE)
    return folder, write_look(folder, size=SIZE)


@pytest.fixture
def renders(monkeypatch) -> RenderRecorder:
    recorder = RenderRecorder()
    monkeypatch.setattr(script, "render_views", recorder)
    return recorder


def run(monkeypatch, scene_folder, out, *extra, ckpt=None) -> FakeModel:
    folder, look = scene_folder
    model = FakeModel(look_stats=look["stats"])
    monkeypatch.setattr(script, "load_finetuned", lambda checkpoint, model_dir: (model, ckpt or {
        "step": 99, "train_config": {"loss": {"precision": "fp32"}}}))
    monkeypatch.setattr(sys, "argv", ["look_edit.py", "--checkpoint", "run/ck.pt", "--dataset", str(folder), "--row",
                                      str(ROW), "--out", str(out), *extra])
    script.main()
    return model


def edited(own: np.ndarray, *edits: tuple[slice, list[float]]) -> np.ndarray:
    """``own`` with each (class entries, colour) of ``edits`` put in."""
    code = own.copy()
    for where, rgb in edits:
        code[where] = rgb
    return code


# ----------------------------------------------------------------------------- parse_variant
def test_parse_variant_reads_the_name_and_each_class_colour():
    name, edits = script.parse_variant("dusk:sky=0.95,0.58,0.32;vegetation=0.62,0.38,0.12")
    assert name == "dusk" and list(edits) == ["sky", "vegetation"]
    np.testing.assert_allclose(edits["sky"], ORANGE, rtol=1e-6)
    np.testing.assert_allclose(edits["vegetation"], BROWN, rtol=1e-6)
    assert edits["sky"].dtype == np.float32


def test_parse_variant_without_edits_is_the_unedited_code():
    assert script.parse_variant("plain") == ("plain", {}) and script.parse_variant("plain:") == ("plain", {})


def test_parse_variant_ignores_an_empty_part():
    _, edits = script.parse_variant("x:water=0,0,1;")
    assert list(edits) == ["water"]


def test_parse_variant_refuses_an_unknown_class():
    with pytest.raises(SystemExit, match="unknown class 'roof'"):
        script.parse_variant("x:roof=1,0,0")


# ----------------------------------------------------------------------------- label
def test_label_draws_one_swatch_per_colour_from_the_right_and_leaves_the_image_alone():
    image = Image.new("RGB", (200, 100), (0, 0, 0))
    out = script.label(image, "own", [np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])])
    assert np.asarray(image).max() == 0                                # a copy is drawn on
    assert out.getpixel((200 - 40 + 14, 24)) == (255, 0, 0)            # the first swatch, rightmost
    assert out.getpixel((200 - 76 + 14, 24)) == (0, 0, 255)            # the second, to its left
    assert out.getpixel((200 - 40, 10)) == (255, 255, 255)             # white outline


def test_label_writes_the_text_in_white_at_the_top_left():
    out = np.asarray(script.label(Image.new("RGB", (200, 100), (0, 0, 0)), "own", []))
    assert (out[:40, :80] == 255).all(axis=-1).any() and out[:, 100:].max() == 0      # no swatch without colours


# ----------------------------------------------------------------------------- main: renders
def test_main_renders_the_baseline_and_each_variant_once_per_prior_setting(scene_folder, tmp_path, monkeypatch,
                                                                           renders):
    run(monkeypatch, scene_folder, tmp_path / "out", "--variant", "a:sky=1,0,0", "--variant", "b:water=0,0,1")
    assert len(renders.calls) == 2 * 3
    assert [c["dropped_prior_views"] for c in renders.calls[:3]] == [None] * 3
    assert all(c["dropped_prior_views"].tolist() == [False] * 3 + [True] * 5 for c in renders.calls[3:])


def test_main_renders_only_the_prior_settings_asked_for(scene_folder, tmp_path, monkeypatch, renders):
    out = tmp_path / "out"
    run(monkeypatch, scene_folder, out, "--target-priors", "drop")
    assert len(renders.calls) == 1 and renders.calls[0]["dropped_prior_views"] is not None
    assert (out / "drop").is_dir() and not (out / "keep").exists()


def test_main_renders_eight_copies_of_the_photo_at_its_own_date(scene_folder, tmp_path, monkeypatch, renders):
    folder, _ = scene_folder
    run(monkeypatch, scene_folder, tmp_path / "out", "--target-priors", "keep", "--seed", "4", "--guidance", "3")
    call = renders.calls[0]
    sample = MVGenScene(folder, require_depth=True).make_sample(np.array([ROW] * 8), 3)
    torch.testing.assert_close(call["sample"]["images"], sample["images"])
    torch.testing.assert_close(call["year"], torch.full((8,), 2012.0))
    assert call["valid"].all() and (call["seed"], call["guidance"], call["uncond_dates"]) == (4, 3.0, "same")
    assert (call["class_label"], call["precision"]) == (0, "fp32") and call["look_known"].all()


def test_main_hides_the_references_dates_when_the_run_showed_only_the_targets(scene_folder, tmp_path, monkeypatch,
                                                                              renders):
    run(monkeypatch, scene_folder, tmp_path / "out", "--target-priors", "keep",
        ckpt={"train_config": {"loss": {"date_views": "targets"}}})
    assert renders.calls[0]["valid"].tolist() == [False] * 3 + [True] * 5


# ----------------------------------------------------------------------------- main: look codes
def test_main_gives_the_references_the_own_code_and_the_targets_the_edited_one(scene_folder, tmp_path, monkeypatch,
                                                                                renders):
    _, look = scene_folder
    run(monkeypatch, scene_folder, tmp_path / "out", "--target-priors", "keep", "--variant",
        "dusk:sky=0.95,0.58,0.32;vegetation=0.62,0.38,0.12")
    own = look["codes"][ROW]
    baseline, dusk = (call["look"].numpy() for call in renders.calls)
    stats = look["stats"]
    np.testing.assert_allclose(baseline, stats.standardise(np.stack([own] * 8)), rtol=1e-6)
    expected = stats.standardise(np.stack([own] * 3 + [edited(own, (SKY, ORANGE), (VEG, BROWN))] * 5))
    np.testing.assert_allclose(dusk, expected, rtol=1e-5, atol=1e-6)


def test_main_moves_the_mean_colour_by_the_edited_class_share_with_consistent_global(scene_folder, tmp_path,
                                                                                    monkeypatch, renders):
    _, look = scene_folder
    own = look["codes"][ROW].astype(np.float32)
    assert np.isfinite(own[SKY]).all()
    run(monkeypatch, scene_folder, tmp_path / "out", "--target-priors", "keep", "--consistent-global",
        "--variant", "dusk:sky=0.95,0.58,0.32")
    expected = edited(own, (SKY, ORANGE))
    expected[0:3] += 0.25 * (np.float32(ORANGE) - own[SKY])            # sky is the top quarter of the class map
    np.testing.assert_allclose(renders.calls[1]["look"].numpy()[3],
                               look["stats"].standardise(expected), rtol=1e-5, atol=1e-6)


def test_main_leaves_the_mean_colour_alone_for_a_class_the_photo_does_not_show(scene_folder, tmp_path, monkeypatch,
                                                                              renders):
    _, look = scene_folder
    own = look["codes"][ROW]
    assert np.isnan(own[WATER]).all()
    run(monkeypatch, scene_folder, tmp_path / "out", "--target-priors", "keep", "--consistent-global",
        "--variant", "flood:water=0.1,0.2,0.9")
    target = renders.calls[1]["look"].numpy()[3]
    np.testing.assert_allclose(target, look["stats"].standardise(edited(own, (WATER, [0.1, 0.2, 0.9]))),
                               rtol=1e-5, atol=1e-6)


def test_main_gives_the_unconditional_half_the_own_look_only_with_look_guidance(scene_folder, tmp_path, monkeypatch,
                                                                                renders):
    _, look = scene_folder
    run(monkeypatch, scene_folder, tmp_path / "plain", "--target-priors", "keep", "--variant", "a:sky=1,0,0")
    assert all(call["look_uncond"] is None for call in renders.calls)
    run(monkeypatch, scene_folder, tmp_path / "guided", "--target-priors", "keep", "--variant", "a:sky=1,0,0",
        "--look-guidance")
    own = look["stats"].standardise(np.stack([look["codes"][ROW]] * 8))
    for call in renders.calls[2:]:
        np.testing.assert_allclose(call["look_uncond"].numpy(), own, rtol=1e-6)


def test_main_refuses_a_variant_of_an_unknown_class(scene_folder, tmp_path, monkeypatch, renders):
    with pytest.raises(SystemExit, match="unknown class"):
        run(monkeypatch, scene_folder, tmp_path / "out", "--variant", "x:roof=1,0,0")
    assert renders.calls == []


# ----------------------------------------------------------------------------- main: files
def test_main_saves_the_input_photo_and_the_first_target_of_each_variant(scene_folder, tmp_path, monkeypatch,
                                                                         renders):
    folder, _ = scene_folder
    out = tmp_path / "out"
    run(monkeypatch, scene_folder, out, "--variant", "a:sky=1,0,0")
    photo = to_uint8(MVGenScene(folder).make_sample(np.array([ROW]), 1)["images"])[0]
    assert np.array_equal(np.asarray(Image.open(out / "input.png")), photo)
    assert sorted(p.name for p in (out / "keep").iterdir()) == ["a.png", "own.png"]
    for call, path in enumerate([out / "keep" / "own.png", out / "keep" / "a.png", out / "drop" / "own.png",
                                 out / "drop" / "a.png"]):
        assert (np.asarray(Image.open(path)) == frame_value(call, 3)).all()


def test_main_writes_a_sheet_of_the_input_the_baseline_and_the_variants(scene_folder, tmp_path, monkeypatch,
                                                                        renders):
    out = tmp_path / "out"
    run(monkeypatch, scene_folder, out, "--variant", "a:sky=1,0,0", "--variant", "b:sky=0,1,0", "--tag", "_t")
    assert Image.open(out / "sheet_keep_t.jpg").size == (4 * 512, 512)
    assert Image.open(out / "sheet_drop_t.jpg").size == (4 * 512, 512)
    assert sorted(p.name for p in (out / "keep_t").iterdir()) == ["a.png", "b.png", "own.png"]


def test_main_records_the_photo_and_the_variants_in_meta_json(scene_folder, tmp_path, monkeypatch, renders):
    folder, look = scene_folder
    out = tmp_path / "out"
    run(monkeypatch, scene_folder, out, "--target-priors", "keep", "--variant", "dusk:sky=0.95,0.58,0.32",
        "--seed", "2", "--guidance", "1.5")
    meta = json.loads((out / "meta.json").read_text())
    assert {k: meta[k] for k in ("checkpoint", "step", "dataset", "row", "file_key", "date", "guidance", "seed")} == {
        "checkpoint": "run/ck.pt", "step": 99, "dataset": str(folder), "row": ROW, "file_key": "view_08.png",
        "date": 2012.0, "guidance": 1.5, "seed": 2}
    assert list(meta["variants"]) == ["own", "dusk"] and meta["variants"]["own"] == {}
    np.testing.assert_allclose(meta["variants"]["dusk"]["sky"], ORANGE, rtol=1e-6)
    np.testing.assert_allclose(meta["own_code"], look["codes"][ROW], rtol=1e-6, equal_nan=True)
