"""Unit tests of ``scripts/seva/retrieval_baseline.py``, the model-free retrieval baselines' command line.

The baselines themselves (``timemachine.eval.retrieval``) and the near-duplicate grouping (``timemachine.eval.splits``)
are tested in ``tests/test_retrieval_baseline.py`` and ``tests/test_splits.py``; here they are replaced by recorders
and the script's own wiring is checked, one behaviour per test: the dataset drawn exactly as
``seva_baseline.py`` draws it (3 inputs, 5 targets, half old targets, ``--samples``, ``--seed``, ``--resolution``);
the near-duplicate tolerances; every baseline run with ``--k-date`` and the near-duplicate groups, or none with
``--no-dedup``; the image loader handing back ``load_view``'s pixels as an array; the per-target table written as
CSV; the report (summary, near-duplicate group counts, the SEVA comparison only with ``--compare``); the default
output folder; the required ``--dataset``.

The view table is real (tiny JPEGs in ``tmp_path``). Runs in the core environment, no SEVA needed::

    .venv/bin/python -m pytest tests/scripts/test_seva_retrieval_baseline.py
"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.helpers import load_script
from tests.scripts.seva_stand_ins import view_table, write_dataset
from timemachine.data.dataset import load_view
from timemachine.data.sampling import SamplingConfig
from timemachine.eval.retrieval import BASELINES
from timemachine.eval.splits import DATE_TOL, POSE_TOL

script = load_script("seva/retrieval_baseline")

GROUPS = np.array([0, 0, 1, 2, 2, 2])             # 6 views: groups of 2, 1 and 3
TABLE = pd.DataFrame({"sample": [0, 0], "view": [3, 4], "file_key": ["a", "b"], "baseline": ["input_date"] * 2,
                      "psnr": [12.0, 14.0]})


class FakeDataset:
    """Records how the script builds the dataset; has the arrays the script reads."""

    def __init__(self, views, config, resolution, samples_per_epoch, seed):
        self.views, self.config, self.resolution = views, config, resolution
        self.samples_per_epoch, self.seed = samples_per_epoch, seed
        self.dates = views["date_mid"].to_numpy()
        self.c2ws = np.tile(np.eye(4), (len(views), 1, 1))


@pytest.fixture
def calls(monkeypatch) -> SimpleNamespace:
    """The dataset, near-duplicate grouping, baselines, summary and comparison replaced by recorders."""
    rec = SimpleNamespace(datasets=[], groups=[], runs=[], summaries=[], compares=[])

    def dataset(*args, **kwargs):
        rec.datasets.append(FakeDataset(*args, **kwargs))
        return rec.datasets[-1]

    def near_duplicate_groups(dates, c2ws, date_tol, pose_tol):
        rec.groups.append(dict(dates=dates, c2ws=c2ws, date_tol=date_tol, pose_tol=pose_tol))
        return GROUPS

    def run_baselines(dataset, n_samples, load_image, baselines, k_date, groups):
        rec.runs.append(dict(dataset=dataset, n_samples=n_samples, load_image=load_image, baselines=baselines,
                             k_date=k_date, groups=groups))
        return TABLE

    def summarize(table):
        rec.summaries.append(table)
        return {"mean_psnr": float(table["psnr"].mean())}

    def compare_with_seva(table, seva):
        rec.compares.append((table, seva))
        return {"matched_targets": len(seva)}

    monkeypatch.setattr(script, "DatedViewsDataset", dataset)
    monkeypatch.setattr(script, "near_duplicate_groups", near_duplicate_groups)
    monkeypatch.setattr(script, "run_baselines", run_baselines)
    monkeypatch.setattr(script, "summarize", summarize)
    monkeypatch.setattr(script, "compare_with_seva", compare_with_seva)
    return rec


@pytest.fixture
def dataset_dir(tmp_path):
    return write_dataset(tmp_path / "25512_model0", [1890.0, 1890.0, 1950.0, 2012.0, 2012.0, 2012.0])


def run_main(monkeypatch, dataset_dir, out, *args):
    monkeypatch.setattr(sys, "argv", ["retrieval_baseline.py", "--dataset", str(dataset_dir), "--out", str(out), *args])
    script.main()


# ----------------------------------------------------------------------------- the samples
def test_the_samples_are_drawn_as_in_the_seva_baseline(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out", "--samples", "8", "--seed", "3", "--resolution", "64")
    ds, = calls.datasets
    assert ds.config == SamplingConfig(n_inputs=3, n_targets=5, old_target_fraction=0.5)
    assert (ds.samples_per_epoch, ds.seed, ds.resolution) == (8, 3, 64)
    assert list(ds.views["file_key"]) == list(pd.read_parquet(dataset_dir / "views.parquet")["file_key"])


def test_by_default_200_samples_of_seed_0_are_scored_at_576_pixels(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out")
    ds, = calls.datasets
    assert (ds.samples_per_epoch, ds.seed, ds.resolution) == (200, 0, 576)
    assert calls.runs[0]["n_samples"] == 200


# ----------------------------------------------------------------------------- near-duplicates and baselines
def test_near_duplicates_are_grouped_with_the_default_tolerances(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out")
    grouping, = calls.groups
    assert (grouping["date_tol"], grouping["pose_tol"]) == (DATE_TOL, POSE_TOL)
    assert grouping["dates"] is calls.datasets[0].dates and grouping["c2ws"] is calls.datasets[0].c2ws


def test_the_near_duplicate_tolerances_can_be_set(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out", "--date-tol", "0.5", "--pose-tol", "0.2")
    assert (calls.groups[0]["date_tol"], calls.groups[0]["pose_tol"]) == (0.5, 0.2)


def test_every_baseline_runs_with_the_date_pool_size_and_the_near_duplicate_groups(dataset_dir, tmp_path, monkeypatch,
                                                                                   calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out", "--k-date", "7")
    run, = calls.runs
    assert run["baselines"] == tuple(BASELINES)
    assert run["k_date"] == 7 and run["groups"] is GROUPS and run["dataset"] is calls.datasets[0]


def test_without_dedup_the_pool_may_return_near_duplicates(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out", "--no-dedup")
    assert calls.runs[0]["groups"] is None


def test_the_image_loader_hands_back_load_views_pixels_as_an_array(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out", "--resolution", "16")
    row = view_table(tmp_path / "images", [2012.0]).iloc[0]
    pixels = calls.runs[0]["load_image"](row)
    assert isinstance(pixels, np.ndarray) and pixels.shape == (3, 16, 16)
    np.testing.assert_array_equal(pixels, load_view(row, 16)[0].numpy())


# ----------------------------------------------------------------------------- outputs
def test_the_per_target_table_is_written_as_csv(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out")
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "out" / "retrieval_baseline.csv"), TABLE)


def test_the_report_has_the_summary_and_the_near_duplicate_group_counts(dataset_dir, tmp_path, monkeypatch, calls):
    run_main(monkeypatch, dataset_dir, tmp_path / "out")
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report == {"mean_psnr": 13.0,
                      "near_duplicate_groups": {"views": 6, "groups": 3, "groups_of_2_plus": 2, "largest": 3}}
    assert calls.summaries[0] is TABLE and calls.compares == []


def test_compare_adds_the_seva_comparison_on_the_same_targets(dataset_dir, tmp_path, monkeypatch, calls):
    seva_csv = tmp_path / "psnr.csv"
    pd.DataFrame({"sample": [0, 0, 1], "view": [3, 4, 3], "file_key": ["a", "b", "c"], "psnr": [9.0] * 3}).to_csv(
        seva_csv, index=False)
    run_main(monkeypatch, dataset_dir, tmp_path / "out", "--compare", str(seva_csv))
    report = json.loads((tmp_path / "out" / "report.json").read_text())
    assert report["vs_seva"] == {"matched_targets": 3}
    table, seva = calls.compares[0]
    assert table is TABLE and list(seva["file_key"]) == ["a", "b", "c"]


def test_the_report_is_printed_with_the_paths_it_wrote(dataset_dir, tmp_path, monkeypatch, calls, capsys):
    run_main(monkeypatch, dataset_dir, tmp_path / "out")
    out = capsys.readouterr().out
    assert "6 views in 3 near-duplicate groups (2 groups of 2+, largest 3)" in out
    assert f"wrote {tmp_path / 'out' / 'retrieval_baseline.csv'} and {tmp_path / 'out' / 'report.json'}" in out


def test_the_default_output_folder_is_named_after_the_dataset(dataset_dir, tmp_path, monkeypatch, calls):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["retrieval_baseline.py", "--dataset", str(dataset_dir)])
    script.main()
    assert (tmp_path / "data" / "experiments" / "retrieval_baseline" / "25512_model0" / "report.json").is_file()


def test_the_dataset_is_required(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["retrieval_baseline.py"])
    with pytest.raises(SystemExit):
        script.main()
    assert "--dataset" in capsys.readouterr().err
