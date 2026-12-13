"""Unit tests for ``scripts/data/census.py`` (step 4: summarize every processed scene, go/no-go gate).

Covered: which scenes are summarized (only ``tables/dates/<scene id>.parquet``, not backups such as
``<id>_before_audit.parquet``, in id order); the two CSV files written (one row per scene with the gate
columns, one row per COLMAP model of at least 50 files, scenes without such a model left out); scene names
taken from the scene table (empty when a scene is missing there); the gate thresholds ``--n-old`` and
``--n-modern``; the printed headline numbers; and a census in which no scene has a large enough model. The
per-scene loader is replaced by a fake that returns hand-built file tables; the summary, model census and
gate are the real library functions. No network.

Runs in the core environment (``.venv``).
"""
from __future__ import annotations

import sys

import pandas as pd
import pytest

from tests.helpers import load_script
from timemachine.config import DataPaths

census = load_script("data/census")


def files_of_scene(scene_id: int, n_old: int, n_modern: int, n_undated: int, registered: bool) -> pd.DataFrame:
    """A scene's file table as ``load_scene`` returns it: photos of two eras, optionally in COLMAP model 0."""
    eras = ["pre-1900"] * n_old + ["2000+"] * n_modern + ["undated"] * n_undated
    n = len(eras)
    models = [[0] if registered and era != "undated" else [] for era in eras]
    return pd.DataFrame({
        "scene_id": scene_id,
        "file_key": [f"{scene_id}_{i}" for i in range(n)],
        "era": eras,
        "photographic": True,
        "medium": ["photograph"] * (n - 1) + ["painting"],
        "models": models,
        "registered": [bool(m) for m in models],
    })


SCENE_FILES = {
    1: files_of_scene(1, n_old=12, n_modern=48, n_undated=5, registered=True),     # model 0 has 60 files
    2: files_of_scene(2, n_old=3, n_modern=7, n_undated=0, registered=False),      # nothing posed
}


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    """A data root with a scene table and date tables for scenes 1 and 2 (plus a backup to ignore)."""
    paths = DataPaths(tmp_path)
    (paths.tables / "dates").mkdir(parents=True)
    pd.DataFrame({"scene_id": [1.0, 2.0, None], "scene": ["One_Tower", None, "Orphan"]}).to_parquet(
        paths.scene_table, index=False)
    for name in ("2", "1", "1_before_audit"):
        pd.DataFrame({"file_key": ["x"]}).to_parquet(paths.tables / "dates" / f"{name}.parquet")
    loaded: list[int] = []

    def fake_load_scene(p, sid):
        loaded.append(sid)
        return SCENE_FILES[sid].copy()

    monkeypatch.setattr(census, "DataPaths", lambda: paths)
    monkeypatch.setattr(census, "load_scene", fake_load_scene)
    return paths, loaded


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["census.py", *argv])
    census.main()


def test_only_numeric_date_tables_are_summarized_in_id_order(data_root, monkeypatch):
    paths, loaded = data_root
    run(monkeypatch)
    assert loaded == [1, 2]


def test_the_scene_csv_has_one_row_per_scene_with_names_from_the_scene_table(data_root, monkeypatch):
    paths, _ = data_root
    run(monkeypatch)
    scenes = pd.read_csv(paths.tables / "census_scenes.csv", keep_default_na=False)
    assert scenes["scene_id"].tolist() == [1, 2]
    assert scenes["scene"].tolist() == ["One_Tower", ""]       # scene 2 has no name in the scene table


def test_the_scene_csv_counts_photographic_and_posed_files_per_era(data_root, monkeypatch):
    paths, _ = data_root
    run(monkeypatch)
    one = pd.read_csv(paths.tables / "census_scenes.csv").set_index("scene_id").loc[1]
    assert (one["files"], one["photo_pre-1970"], one["photo_2000+"], one["posed_pre-1970"]) == (65, 12, 48, 12)
    assert (one["best_model"], one["best_model_pre-1970"], one["best_model_2000+"]) == (0, 12, 48)


def test_the_model_csv_lists_only_models_of_at_least_fifty_files(data_root, monkeypatch):
    paths, _ = data_root
    run(monkeypatch)
    models = pd.read_csv(paths.tables / "census_models.csv")
    assert models[["scene_id", "model", "model_files"]].values.tolist() == [[1, 0, 60]]
    assert models["scene"].tolist() == ["One_Tower"]


def test_the_gate_uses_the_default_thresholds_of_ten(data_root, monkeypatch):
    paths, _ = data_root
    run(monkeypatch)
    gates = pd.read_csv(paths.tables / "census_scenes.csv").set_index("scene_id")[["gate_posed", "gate_any"]]
    assert gates.loc[1].tolist() == [True, True]
    assert gates.loc[2].tolist() == [False, False]


def test_the_gate_thresholds_come_from_the_command_line(data_root, monkeypatch):
    paths, _ = data_root
    run(monkeypatch, "--n-old", "13", "--n-modern", "5")
    gates = pd.read_csv(paths.tables / "census_scenes.csv").set_index("scene_id")
    assert not gates.loc[1, "gate_posed"] and not gates.loc[1, "gate_any"]    # 12 old photos < 13


def test_the_printed_headline_counts_unique_files_and_gate_passes(data_root, monkeypatch, capsys):
    run(monkeypatch)
    out = capsys.readouterr().out
    assert "2 scenes, 75 unique files (100% photographic or unknown type)" in out
    assert "already posed in one COLMAP model: 1 / 2 scenes" in out
    assert "dated at all (needs our own posing): 1 / 2 scenes" in out
    assert "{'photograph': 73, 'painting': 2}" in out


def test_a_census_without_any_large_model_writes_an_empty_model_table(data_root, monkeypatch):
    paths, _ = data_root
    (paths.tables / "dates" / "1.parquet").unlink()      # leave only scene 2, which has no posed files
    run(monkeypatch)
    assert (paths.tables / "census_models.csv").read_text().strip() == ""
    assert len(pd.read_csv(paths.tables / "census_scenes.csv")) == 1
