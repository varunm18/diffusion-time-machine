"""Unit tests for ``scripts/mvgen/mark_heldout_leaks.py``, which excludes from new scene folders every photo a run holds out.

Covered:

* ``nfc`` and ``read_list`` (blank lines and comments skipped);
* ``heldout_keys`` on tiny scene folders of ``tests/test_mvgen_trainer.py`` (their file keys made distinct): the
  held-out views of the training scenes, as the run's ``SceneMixture`` holds them out, and every view of the
  held-out scenes, each with where it is held out (the first reason kept), keys compared in NFC; a training
  scene that cannot be opened stops the script;
* ``main``: folders already in a list refused; usable views whose file is held out set to
  ``excluded = "heldout_leak"``, ``usable = False``, rows neither moved nor renumbered; views already excluded
  keeping their reason; ``--dry-run``; ``--report``; a folder without leaks left untouched.

Runs in MVGenMaster's environment, from its checkout (for the tiny folder of ``tests/test_mvgen_trainer.py``; the
script itself needs only ``timemachine.mvgen``'s data code).
"""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

from tests.test_mvgen_trainer import write_folder  # noqa: E402
from tests.helpers import load_script  # noqa: E402

from timemachine.mvgen.data import ViewSamplingConfig  # noqa: E402
from timemachine.mvgen.multiscene import SceneMixture  # noqa: E402

script = load_script("mvgen/mark_heldout_leaks")
CATHEDRAL = "b_Cathédrale.jpg"                       # a key of the held-out scene with an accent (NFC)


def keyed_folder(root: Path, prefix: str, renamed: dict[int, str] | None = None) -> Path:
    """The tiny folder with every file key prefixed (so that two folders do not share files), some renamed."""
    folder = write_folder(root)
    for name in ("views.parquet", "depth_stats.parquet"):
        table = pd.read_parquet(folder / name)
        table["file_key"] = prefix + table["file_key"]
        for row, key in (renamed or {}).items():
            table.loc[row, "file_key"] = key
        table.to_parquet(folder / name, index=False)
    return folder


@pytest.fixture
def run_lists(tmp_path) -> SimpleNamespace:
    """A run of one training scene (``a_`` keys) and one held-out scene (``b_`` keys), with its two list files."""
    train = keyed_folder(tmp_path / "train_scene", "a_")
    held = keyed_folder(tmp_path / "held_scene", "b_", {1: CATHEDRAL})
    train_list, held_list = tmp_path / "train.txt", tmp_path / "heldout.txt"
    train_list.write_text(f"# the run's training scenes\n{train}\n\n")
    held_list.write_text(f"{held}\n")
    mixture = SceneMixture([train], ViewSamplingConfig())
    heldout_a = mixture.scenes[0].views["file_key"][mixture.scenes[0].heldout].tolist()
    assert heldout_a and len(heldout_a) < 24                       # the run holds some views of it out, not all
    kept_a = sorted(set(mixture.scenes[0].views["file_key"]) - set(heldout_a))
    return SimpleNamespace(train=train, held=held, train_list=train_list, held_list=held_list,
                           heldout_a=heldout_a, kept_a=kept_a)


def new_folder(root: Path, rows: list[tuple[str, bool, str]]) -> Path:
    """A new scene folder whose view table has these (file key, usable, excluded) rows."""
    root.mkdir(parents=True)
    keys, usable, excluded = zip(*rows)
    pd.DataFrame({"file_key": keys, "usable": usable, "excluded": excluded,
                  "date_mid": [2000.0 + k for k in range(len(rows))]}).to_parquet(root / "views.parquet", index=False)
    return root


# ----------------------------------------------------------------------------- nfc, read_list
def test_nfc_composes_decomposed_accents():
    assert script.nfc("Cathédrale.jpg") == "Cathédrale.jpg" == script.nfc("Cathédrale.jpg")


def test_nfc_takes_any_value_as_text():
    assert script.nfc(12) == "12"


def test_read_list_skips_blank_lines_and_comments(tmp_path):
    listing = tmp_path / "scenes.txt"
    listing.write_text("# held out\n/a/b_model0\n\n   \n  /c/d_model1  \n")
    assert script.read_list(listing) == [Path("/a/b_model0"), Path("/c/d_model1")]


# ----------------------------------------------------------------------------- heldout_keys
def test_heldout_keys_hold_out_the_views_the_run_holds_out_of_its_training_scenes(run_lists):
    keys = script.heldout_keys([run_lists.train], [])
    assert sorted(keys) == sorted(run_lists.heldout_a)
    assert set(keys.values()) == {"held-out view of train_scene"}


def test_heldout_keys_hold_out_every_view_of_a_held_out_scene(run_lists):
    keys = script.heldout_keys([run_lists.train], [run_lists.held])
    held = {k for k, where in keys.items() if where == "view of held-out scene held_scene"}
    assert len(held) == 24 and CATHEDRAL in held and not set(run_lists.kept_a) & set(keys)


def test_heldout_keys_are_compared_in_nfc(run_lists):
    table = pd.read_parquet(run_lists.held / "views.parquet")
    table.loc[1, "file_key"] = unicodedata.normalize("NFD", CATHEDRAL)
    table.to_parquet(run_lists.held / "views.parquet", index=False)
    keys = script.heldout_keys([run_lists.train], [run_lists.held])
    assert CATHEDRAL in keys and unicodedata.normalize("NFD", CATHEDRAL) not in keys


def test_heldout_keys_keep_the_first_place_a_file_is_held_out(run_lists, tmp_path):
    again = keyed_folder(tmp_path / "again_scene", "a_")             # the training scene's files once more
    keys = script.heldout_keys([run_lists.train], [again])
    assert all(keys[k] == "held-out view of train_scene" for k in run_lists.heldout_a)
    assert all(keys[k] == "view of held-out scene again_scene" for k in run_lists.kept_a)


def test_heldout_keys_refuse_a_hold_out_with_a_training_scene_missing(run_lists, monkeypatch):
    real = SceneMixture

    def leaves_one_out(folders, sampling):
        mixture = real(folders[:1], sampling)
        return mixture

    monkeypatch.setattr(script, "SceneMixture", leaves_one_out)
    with pytest.raises(SystemExit, match="1 training scenes could not be opened"):
        script.heldout_keys([run_lists.train, run_lists.held], [])


# ----------------------------------------------------------------------------- main
def run(monkeypatch, lists, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["mark_heldout_leaks.py", "--train-list", str(lists.train_list),
                                      "--heldout-list", str(lists.held_list), *argv])
    script.main()


@pytest.fixture
def leaky(run_lists, tmp_path) -> Path:
    """A new folder: a view of the held-out scene, one the training scene holds out, one already excluded that is
    held out too, the accented key decomposed (NFD), and two views of its own."""
    return new_folder(tmp_path / "new_scene", [
        ("b_view_00.png", True, ""), (run_lists.heldout_a[0], True, ""), ("own_1.jpg", True, ""),
        ("b_view_05.png", False, "duplicate"), (unicodedata.normalize("NFD", CATHEDRAL), True, ""),
        ("own_2.jpg", False, "rolled")])


def test_main_excludes_the_usable_views_whose_file_is_held_out(run_lists, leaky, monkeypatch):
    before = pd.read_parquet(leaky / "views.parquet")
    run(monkeypatch, run_lists, "--new", str(leaky))
    after = pd.read_parquet(leaky / "views.parquet")
    assert after["excluded"].tolist() == ["heldout_leak", "heldout_leak", "", "duplicate", "heldout_leak", "rolled"]
    assert after["usable"].tolist() == [False, False, True, False, False, False]
    pd.testing.assert_frame_equal(after.drop(columns=["excluded", "usable"]),
                                  before.drop(columns=["excluded", "usable"]))      # rows neither moved nor renamed
    assert not (leaky / "views.parquet.tmp").exists()


def test_main_reports_what_it_excluded_and_where_it_is_held_out(run_lists, leaky, tmp_path, monkeypatch, capsys):
    report = tmp_path / "report.json"
    run(monkeypatch, run_lists, "--new", str(leaky), "--report", str(report))
    assert json.loads(report.read_text()) == {"new_scene": {
        "views": 6, "held_out_files": 4, "newly_excluded": 3,
        "where": ["held-out view of train_scene", "view of held-out scene held_scene"]}}
    printed = capsys.readouterr().out
    assert "held-out files (1 training scenes, 1 held-out scenes)" in printed
    assert "new_scene: 4 held-out files, 3 usable views excluded" in printed


def test_main_changes_nothing_in_a_dry_run(run_lists, leaky, tmp_path, monkeypatch):
    before = pd.read_parquet(leaky / "views.parquet")
    report = tmp_path / "report.json"
    run(monkeypatch, run_lists, "--new", str(leaky), "--dry-run", "--report", str(report))
    pd.testing.assert_frame_equal(pd.read_parquet(leaky / "views.parquet"), before)
    assert json.loads(report.read_text())["new_scene"]["newly_excluded"] == 3


def test_main_leaves_a_folder_without_leaks_as_it_was(run_lists, tmp_path, monkeypatch):
    clean = new_folder(tmp_path / "clean_scene", [("own_1.jpg", True, ""), ("b_view_03.png", False, "duplicate")])
    written = (clean / "views.parquet").stat().st_mtime_ns
    run(monkeypatch, run_lists, "--new", str(clean))
    assert (clean / "views.parquet").stat().st_mtime_ns == written    # one held-out file, but already excluded


def test_main_handles_several_new_folders(run_lists, leaky, tmp_path, monkeypatch):
    second = new_folder(tmp_path / "second_scene", [(run_lists.heldout_a[-1], True, ""), ("x.jpg", True, "")])
    report = tmp_path / "report.json"
    run(monkeypatch, run_lists, "--new", str(leaky), str(second), "--report", str(report))
    assert sorted(json.loads(report.read_text())) == ["new_scene", "second_scene"]
    assert pd.read_parquet(second / "views.parquet")["usable"].tolist() == [False, True]


@pytest.mark.parametrize("listed", ["train", "held"])
def test_main_refuses_a_folder_that_is_already_in_a_list(listed, run_lists, monkeypatch):
    folder = getattr(run_lists, listed)
    before = pd.read_parquet(folder / "views.parquet")
    spelled_otherwise = folder.parent / "." / folder.name               # the same folder by another path
    with pytest.raises(SystemExit, match="already in a list"):
        run(monkeypatch, run_lists, "--new", str(spelled_otherwise))
    pd.testing.assert_frame_equal(pd.read_parquet(folder / "views.parquet"), before)


def test_main_needs_the_new_folders(run_lists, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, run_lists)
