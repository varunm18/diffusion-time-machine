"""Unit tests for ``scripts/data/make_splits.py`` (train / val / test splits without near-duplicate leaks).

Covered: the file written (``splits.parquet`` next to ``views.parquet``, or ``--out``) and its columns and row
order; near-duplicate views (same date, same camera) sharing one group and one split; the tolerances,
fractions and seed passed from the command line to the library; a split that would put one group in two
splits stopping the run before anything is written; the printed group summary; and the required
``--dataset`` argument. The grouping and splitting are the real ``timemachine.eval.splits`` functions run
on a hand-built 20-view table (identity rotations, cameras 10 units apart). No network.

Runs in the core environment (``.venv``).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import pytest

from tests.helpers import load_script

make_splits = load_script("data/make_splits")


def write_views(folder) -> pd.DataFrame:
    """20 views, 10 per era; views 0 and 1 (and 12 and 13) are near-duplicates: same date and position."""
    n = 20
    x = np.arange(n) * 10.0
    x[1], x[13] = x[0], x[12]
    dates = np.r_[np.linspace(1880, 1895, 10), np.linspace(2005, 2020, 10)]
    dates[1], dates[13] = dates[0], dates[12]
    views = pd.DataFrame({
        "file_key": [f"view_{i:02d}" for i in range(n)],
        "date_mid": dates,
        "era": ["pre-1900"] * 10 + ["2000+"] * 10,
        "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0,
        "tx": -x, "ty": 0.0, "tz": 0.0,          # world-to-camera t = -R c with R = I
    })
    folder.mkdir(parents=True, exist_ok=True)
    views.to_parquet(folder / "views.parquet", index=False)
    return views


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["make_splits.py", *argv])
    make_splits.main()


def test_splits_are_written_next_to_the_views_with_one_row_per_view(tmp_path, monkeypatch):
    views = write_views(tmp_path / "ds")
    run(monkeypatch, "--dataset", str(tmp_path / "ds"))
    splits = pd.read_parquet(tmp_path / "ds" / "splits.parquet")
    assert splits.columns.tolist() == ["file_key", "group_id", "split"]
    assert splits["file_key"].tolist() == views["file_key"].tolist()
    assert set(splits["split"]) <= {"train", "val", "test"}


def test_near_duplicate_views_share_one_group_and_one_split(tmp_path, monkeypatch):
    write_views(tmp_path / "ds")
    run(monkeypatch, "--dataset", str(tmp_path / "ds"))
    splits = pd.read_parquet(tmp_path / "ds" / "splits.parquet").set_index("file_key")
    for a, b in (("view_00", "view_01"), ("view_12", "view_13")):
        assert splits.loc[a, "group_id"] == splits.loc[b, "group_id"]
        assert splits.loc[a, "split"] == splits.loc[b, "split"]
    assert splits["group_id"].nunique() == 18


def test_every_era_reaches_val_and_test(tmp_path, monkeypatch):
    write_views(tmp_path / "ds")
    run(monkeypatch, "--dataset", str(tmp_path / "ds"), "--val-fraction", "0.2", "--test-fraction", "0.2")
    splits = pd.read_parquet(tmp_path / "ds" / "splits.parquet")
    eras = np.where(splits.index < 10, "old", "modern")
    for era in ("old", "modern"):
        assert {"train", "val", "test"} <= set(splits["split"][eras == era])


def test_out_writes_the_splits_elsewhere(tmp_path, monkeypatch):
    write_views(tmp_path / "ds")
    out = tmp_path / "elsewhere.parquet"
    run(monkeypatch, "--dataset", str(tmp_path / "ds"), "--out", str(out))
    assert out.exists()
    assert not (tmp_path / "ds" / "splits.parquet").exists()


def test_tolerances_are_passed_to_the_grouping(tmp_path, monkeypatch):
    write_views(tmp_path / "ds")
    seen = {}
    real = make_splits.near_duplicate_groups

    def spy(dates, c2ws, date_tol, pose_tol):
        seen.update(date_tol=date_tol, pose_tol=pose_tol, shape=c2ws.shape)
        return real(dates, c2ws, date_tol, pose_tol)

    monkeypatch.setattr(make_splits, "near_duplicate_groups", spy)
    run(monkeypatch, "--dataset", str(tmp_path / "ds"), "--date-tol", "0.5", "--pose-tol", "0.2")
    assert seen == {"date_tol": 0.5, "pose_tol": 0.2, "shape": (20, 4, 4)}


def test_fractions_and_seed_are_passed_to_the_split(tmp_path, monkeypatch):
    write_views(tmp_path / "ds")
    seen = {}
    real = make_splits.assign_splits

    def spy(views, groups, val, test, seed):
        seen.update(val=val, test=test, seed=seed)
        return real(views, groups, val, test, seed)

    monkeypatch.setattr(make_splits, "assign_splits", spy)
    run(monkeypatch, "--dataset", str(tmp_path / "ds"), "--val-fraction", "0.15", "--test-fraction", "0.25",
        "--seed", "3")
    assert seen == {"val": 0.15, "test": 0.25, "seed": 3}


def test_a_split_that_leaks_a_group_stops_before_writing(tmp_path, monkeypatch):
    write_views(tmp_path / "ds")
    leaky = pd.Series(["train", "test"] + ["train"] * 18)       # views 0 and 1 are one group
    monkeypatch.setattr(make_splits, "assign_splits", lambda *args: leaky)
    with pytest.raises(AssertionError, match="straddle splits"):
        run(monkeypatch, "--dataset", str(tmp_path / "ds"))
    assert not (tmp_path / "ds" / "splits.parquet").exists()


def test_the_group_summary_is_printed(tmp_path, monkeypatch, capsys):
    write_views(tmp_path / "ds")
    run(monkeypatch, "--dataset", str(tmp_path / "ds"))
    assert "20 views -> 18 near-duplicate groups (2 groups of 2+ views, largest 2)" in capsys.readouterr().out


def test_the_dataset_folder_is_required(monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch)


def test_a_dataset_folder_without_views_fails(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        run(monkeypatch, "--dataset", str(tmp_path))
