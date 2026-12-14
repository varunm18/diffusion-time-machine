"""Unit tests of ``scripts/mvgen/benchmark_stats.py``, which compares methods on a benchmark's scores.

Covered, one behaviour per test: the defaults (every other method, all three metrics, clustered by
place); the exit codes that make it usable as a check before a submission (a missing scores file, a
method that is not in it, a file with no per-target scores); the printed table and the
standard-error-by-level note; ``--leave-one-out``; and the two files it can write, the LaTeX table
and the JSON. Every test builds its own scores file in ``tmp_path``.

Pure NumPy, no model and no GPU: these run anywhere.
"""
import json
from pathlib import Path

import pytest

from tests.helpers import load_script

benchmark_stats = load_script("mvgen/benchmark_stats")


@pytest.fixture
def folder(tmp_path) -> Path:
    """A benchmark folder: 3 methods, 8 targets, 4 view sets, 2 places.

    ``ours_own_look`` beats ``nsc`` by 1 dB on every target and ``released`` by 3 dB, so the
    direction of every comparison is known and the tests can be exact about it.
    """
    out = tmp_path / "bench"
    out.mkdir()
    keys = [f"{place}_model0/p{s}|{i}"
            for place in ("11", "22") for s in (0, 1) for i in range(2)]
    released = {key: {"psnr": 10.0 + n * 0.5, "ssim": 0.30, "lpips": 0.62}
                for n, key in enumerate(sorted(keys))}
    nsc = {key: {"psnr": value["psnr"] + 2.0, "ssim": 0.34, "lpips": 0.70}
           for key, value in released.items()}
    ours = {key: {"psnr": value["psnr"] + 3.0, "ssim": 0.41, "lpips": 0.44}
            for key, value in released.items()}
    body = {}
    for name, targets in (("released", released), ("nsc", nsc), ("ours_own_look", ours)):
        metrics = ("psnr", "ssim", "lpips")
        body[name] = {"per_target": targets,
                      "all": {m: [sum(s[m] for s in targets.values()) / len(targets), 0.1]
                              for m in metrics}}
    (out / "scores_right.json").write_text(json.dumps(body))
    return out


def run(argv, capsys) -> tuple[int, str, str]:
    code = benchmark_stats.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# ---------------------------------------------------------------------------
# the command line
# ---------------------------------------------------------------------------
def test_the_defaults_are_the_comparison_the_write_up_needs():
    args = benchmark_stats.parse_args(["--benchmark", "data/benchmark/nsc"])
    assert args.this == "ours_own_look" and args.region == "right"
    assert args.against == [] and args.metric == [] and args.level == []


def test_the_benchmark_folder_is_required():
    with pytest.raises(SystemExit):
        benchmark_stats.parse_args([])


def test_methods_metrics_and_levels_accumulate():
    args = benchmark_stats.parse_args(["--benchmark", "b", "--against", "nsc", "--against", "released",
                                       "--metric", "psnr", "--level", "set", "--level", "place"])
    assert args.against == ["nsc", "released"]
    assert args.metric == ["psnr"] and args.level == ["set", "place"]


def test_an_unknown_metric_or_level_is_refused_by_the_parser():
    for bad in (["--metric", "fid"], ["--level", "photographer"], ["--region", "middle"]):
        with pytest.raises(SystemExit):
            benchmark_stats.parse_args(["--benchmark", "b", *bad])


# ---------------------------------------------------------------------------
# running it
# ---------------------------------------------------------------------------
def test_it_prints_the_shape_of_the_benchmark_and_one_row_per_comparison(folder, capsys):
    code, out, _ = run(["--benchmark", str(folder), "--resamples", "200"], capsys)
    assert code == 0
    assert "8 targets, 4 view sets, 2 places" in out
    for metric in ("psnr", "ssim", "lpips"):
        assert metric in out
    # every other method by default, printed by its label rather than its key
    assert "NSC, per-target embedding" in out and "Released MVGenMaster" in out


def test_it_gets_the_direction_right_for_every_metric(folder, capsys):
    code, out, _ = run(["--benchmark", str(folder), "--against", "nsc", "--resamples", "200"], capsys)
    assert code == 0
    rows = [line for line in out.splitlines() if "nsc" in line.lower() and "+" in line or "-0." in line]
    joined = "\n".join(rows)
    assert "+1.00" in joined                            # psnr, ours is 1 dB better
    assert "-0.260" in joined                           # lpips, ours is lower, which is better
    assert out.count("yes") == 3                        # all three favour ours on every target


def test_a_missing_scores_file_is_an_exit_code_not_a_traceback(tmp_path, capsys):
    code, _, err = run(["--benchmark", str(tmp_path)], capsys)
    assert code == 2 and "benchmark_score.py first" in err


def test_a_method_that_is_not_in_the_file_is_named(folder, capsys):
    code, _, err = run(["--benchmark", str(folder), "--this", "wildcat"], capsys)
    assert code == 2 and "no method 'wildcat'" in err and "ours_own_look" in err


def test_a_comparison_method_that_is_not_in_the_file_is_named(folder, capsys):
    code, _, err = run(["--benchmark", str(folder), "--against", "gaussian"], capsys)
    assert code == 2 and "gaussian" in err


def test_a_file_without_per_target_scores_is_refused_rather_than_pooled(tmp_path, capsys):
    folder = tmp_path / "bench"
    folder.mkdir()
    (folder / "scores_right.json").write_text(json.dumps({"ours": {"all": {"psnr": [1.0, 0.1]}}}))
    code, _, err = run(["--benchmark", str(folder)], capsys)
    assert code == 2 and "per-target" in err


def test_one_metric_can_be_asked_for_on_its_own(folder, capsys):
    code, out, _ = run(["--benchmark", str(folder), "--metric", "psnr", "--against", "nsc",
                        "--resamples", "100"], capsys)
    assert code == 0 and "ssim" not in out and "lpips" not in out


# ---------------------------------------------------------------------------
# the cluster levels
# ---------------------------------------------------------------------------
def test_asking_for_several_levels_prints_each_and_compares_their_errors(folder, capsys):
    code, out, _ = run(["--benchmark", str(folder), "--against", "nsc", "--resamples", "200",
                        "--level", "target", "--level", "set", "--level", "place"], capsys)
    assert code == 0
    assert out.count("A positive difference means it is better.") == 3
    assert "Standard error by what counts as one observation" in out
    assert "target" in out and "set" in out and "place" in out


def test_one_level_prints_no_comparison_note(folder, capsys):
    code, out, _ = run(["--benchmark", str(folder), "--resamples", "100"], capsys)
    assert "Standard error by what counts as one observation" not in out


def test_leave_one_out_lists_each_place(folder, capsys):
    code, out, _ = run(["--benchmark", str(folder), "--against", "nsc", "--metric", "psnr",
                        "--resamples", "100", "--leave-one-out"], capsys)
    assert code == 0 and "without 11" in out and "without 22" in out


# ---------------------------------------------------------------------------
# what it writes
# ---------------------------------------------------------------------------
def test_it_writes_a_latex_table_with_the_clustered_errors(folder, tmp_path, capsys):
    out_file = tmp_path / "sub" / "table.tex"
    code, out, _ = run(["--benchmark", str(folder), "--resamples", "100", "--latex", str(out_file)],
                       capsys)
    assert code == 0 and out_file.is_file()
    text = out_file.read_text()
    assert r"\begin{tabular}{lccc}" in text and r"\pm" in text
    assert "2 places, not 8" in text                     # the caption says what the error rests on
    assert "LaTeX table written" in out


def test_it_writes_the_whole_run_as_json(folder, tmp_path, capsys):
    out_file = tmp_path / "stats.json"
    code, _, _ = run(["--benchmark", str(folder), "--resamples", "100", "--out", str(out_file),
                      "--level", "place"], capsys)
    assert code == 0
    body = json.loads(out_file.read_text())
    assert set(body) == {"place"}
    assert body["place"]["shape"]["places"] == 2
    assert len(body["place"]["comparisons"]) == 6        # 2 methods x 3 metrics


def test_the_json_holds_one_entry_per_level_asked_for(folder, tmp_path, capsys):
    out_file = tmp_path / "stats.json"
    run(["--benchmark", str(folder), "--resamples", "100", "--out", str(out_file),
         "--level", "set", "--level", "place"], capsys)
    assert set(json.loads(out_file.read_text())) == {"set", "place"}


def test_the_run_is_reproducible_from_its_seed(folder, tmp_path, capsys):
    paths = []
    for name in ("a.json", "b.json"):
        path = tmp_path / name
        run(["--benchmark", str(folder), "--resamples", "300", "--seed", "7", "--out", str(path)],
            capsys)
        paths.append(json.loads(path.read_text()))
    assert paths[0] == paths[1]


def test_a_different_seed_moves_only_the_bootstrap(folder, tmp_path, capsys):
    bodies = []
    for name, seed in (("a.json", "1"), ("b.json", "2")):
        path = tmp_path / name
        run(["--benchmark", str(folder), "--resamples", "300", "--seed", seed, "--out", str(path)],
            capsys)
        bodies.append(json.loads(path.read_text())["place"]["comparisons"])
    first, second = bodies
    assert [c["oriented"]["mean"] for c in first] == [c["oriented"]["mean"] for c in second]
    assert [c["signs"] for c in first] == [c["signs"] for c in second]
