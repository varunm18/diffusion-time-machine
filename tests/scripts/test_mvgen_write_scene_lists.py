"""Unit tests of ``scripts/mvgen/write_scene_lists.py``, which lists the multi-scene run's training and held-out scenes.

Covered, one behaviour per test: when a scene folder is ready (built, look codes, a depth record for every
loadable view; a view is loadable when its image exists and its lens coefficients are finite); the default
mode (Notre-Dame first, ready folders split by ``selection.csv``'s ``held_out``, folders not ready left out);
the ``--base``/``--add-ids`` mode (base list kept, ready added scenes appended once, the others named) and
its refusals.

Scene folders are hand-built in a temporary folder; the plan folder and Notre-Dame's path are pointed there.
Runs in the core environment:

    .venv/bin/python -m pytest tests/scripts/test_mvgen_write_scene_lists.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.helpers import load_script

lists = load_script("mvgen/write_scene_lists")


def scene(root: Path, name: str, n_views: int = 4, depth_rows: int | None = None, look: bool = True,
          missing_images=(), bad_lens=()) -> Path:
    """A scene folder: ``n_views`` views (images written except ``missing_images``; NaN lens at ``bad_lens``),
    ``depth_rows`` depth records (default: one per view), look codes unless ``look=False``."""
    folder = root / name
    (folder / "images").mkdir(parents=True)
    paths = []
    for i in range(n_views):
        path = folder / "images" / f"{i}.jpg"
        if i not in missing_images:
            path.write_bytes(b"jpg")
        paths.append(str(path))
    k1 = np.zeros(n_views)
    k1[list(bad_lens)] = np.nan
    pd.DataFrame({"image_path": paths, "k1": k1, "k2": 0.0}).to_parquet(folder / "views.parquet")
    (folder / "build_summary.json").write_text("{}")
    rows = n_views if depth_rows is None else depth_rows
    pd.DataFrame({"row": np.arange(rows)}).to_parquet(folder / "depth_stats.parquet")
    if look:
        (folder / "look_codes.npz").write_bytes(b"npz")
    return folder


# ----------------------------------------------------------------------------- ready
def test_a_built_folder_with_depth_for_every_view_and_look_codes_is_ready(tmp_path):
    assert lists.ready(scene(tmp_path, "1_model0"))


@pytest.mark.parametrize("missing", ["build_summary.json", "depth_stats.parquet", "look_codes.npz"])
def test_a_folder_missing_a_build_step_is_not_ready(tmp_path, missing):
    folder = scene(tmp_path, "1_model0")
    (folder / missing).unlink()
    assert not lists.ready(folder)


def test_a_folder_with_depth_for_only_some_views_is_not_ready(tmp_path):
    assert not lists.ready(scene(tmp_path, "1_model0", n_views=4, depth_rows=3))


def test_views_whose_image_is_missing_need_no_depth(tmp_path):
    assert lists.ready(scene(tmp_path, "1_model0", n_views=4, depth_rows=3, missing_images=[2]))


def test_views_with_unusable_lens_coefficients_need_no_depth(tmp_path):
    assert lists.ready(scene(tmp_path, "1_model0", n_views=4, depth_rows=2, bad_lens=[0, 3]))


# ----------------------------------------------------------------------------- default mode
@pytest.fixture
def plan(tmp_path, monkeypatch) -> Path:
    """A plan folder whose selection holds scene 2 out; Notre-Dame's folder path pointed into tmp_path."""
    plan = tmp_path / "plan"
    (plan / "scene_pool").mkdir(parents=True)
    pd.DataFrame({"scene_id": [1, 2, 3], "held_out": [False, True, False]}).to_csv(
        plan / "scene_pool" / "selection.csv", index=False)
    monkeypatch.setattr(lists, "PLAN", plan)
    monkeypatch.setattr(lists, "NOTRE_DAME", tmp_path / "25512_model0_v2")
    return plan


def run_main(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["write_scene_lists.py", *argv])
    lists.main()


def read_list(path: Path) -> list[str]:
    return [Path(line).name for line in path.read_text().splitlines()]


def test_ready_folders_are_split_into_training_and_held_out_with_notre_dame_first(tmp_path, plan, monkeypatch, capsys):
    root = tmp_path / "datasets"
    for name in ("1_model0", "2_model0", "3_model0"):
        scene(root, name)
    train, held = tmp_path / "train.txt", tmp_path / "held.txt"
    run_main(monkeypatch, "--root", str(root), "--train-out", str(train), "--heldout-out", str(held))
    assert read_list(train) == ["25512_model0_v2", "1_model0", "3_model0"]
    assert read_list(held) == ["2_model0"]
    assert "training scenes 3 (with Notre-Dame), held-out scenes 1, not ready 0" in capsys.readouterr().out


def test_folders_not_ready_are_listed_nowhere_and_named(tmp_path, plan, monkeypatch, capsys):
    root = tmp_path / "datasets"
    scene(root, "1_model0")
    scene(root, "3_model0", look=False)
    (root / "notes.txt").write_text("not a folder")
    train, held = tmp_path / "train.txt", tmp_path / "held.txt"
    run_main(monkeypatch, "--root", str(root), "--train-out", str(train), "--heldout-out", str(held))
    assert read_list(train) == ["25512_model0_v2", "1_model0"] and read_list(held) == []
    assert "not ready 1: 3_model0" in capsys.readouterr().out


def test_base_and_add_ids_must_be_given_together(tmp_path, plan, monkeypatch):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--base", str(tmp_path / "base.txt"))


# ----------------------------------------------------------------------------- --base / --add-ids
@pytest.fixture
def extension(tmp_path) -> dict:
    root = tmp_path / "datasets"
    base_folder = scene(root, "1_model0")
    scene(root, "4_model0")                             # ready
    scene(root, "5_model0", depth_rows=1)               # not ready
    scene(root, "6_model0")
    scene(root, "6_model1")                             # two models: ambiguous
    base = tmp_path / "base.txt"
    base.write_text(f"/nd/25512_model0_v2\n{base_folder}\n\n")
    ids = tmp_path / "ids.txt"
    ids.write_text("4 5\n6\n7\n1\n")                    # 7 has no folder; 1 is already in the base
    return dict(root=root, base=base, ids=ids)


def test_an_extended_list_is_the_base_then_the_ready_added_scenes(tmp_path, plan, monkeypatch, extension, capsys):
    out = tmp_path / "train_ms2.txt"
    run_main(monkeypatch, "--root", str(extension["root"]), "--base", str(extension["base"]),
             "--add-ids", str(extension["ids"]), "--train-out", str(out))
    assert read_list(out) == ["25512_model0_v2", "1_model0", "4_model0"]
    printed = capsys.readouterr().out
    assert "2 base + 1 added = 3 training scenes" in printed
    assert "5(1 folders) 6(2 folders) 7(0 folders) 1(1 folders)" in printed


@pytest.mark.parametrize("target", ["base", "default"])
def test_an_extended_list_never_overwrites_the_base_or_the_default_list(tmp_path, plan, monkeypatch, extension, target):
    out = extension["base"] if target == "base" else plan / "scenes_train.txt"
    with pytest.raises(SystemExit, match="NEW list"):
        run_main(monkeypatch, "--root", str(extension["root"]), "--base", str(extension["base"]),
                 "--add-ids", str(extension["ids"]), "--train-out", str(out))
