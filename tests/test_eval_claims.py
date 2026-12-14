"""Unit tests of ``timemachine.eval.claims`` and ``scripts/report/check_claims.py``.

Covered, one behaviour per test: a claim computes the same number the benchmark code prints; drift
is caught when the data moves and reported with the size of the move; a claim whose number has left
its document is caught separately from one whose data moved; missing data and broken files are
reported rather than raised; the registry round-trips through JSON and keeps recorded values when
new claims are added; ``--update`` records and never silently accepts; and the command's exit codes,
which are what makes it usable in a check before a submission.

Every test builds its own scores file and its own registry in ``tmp_path``, so none of them depends
on what the committed benchmark currently holds; the two that do read the real registry are marked.
"""
import json
from pathlib import Path

import pytest

from tests.helpers import load_script
from timemachine.eval import benchmark, claims

check_claims = load_script("report/check_claims")

REPO = Path(__file__).resolve().parents[1]
REAL_REGISTRY = claims.REGISTRY_PATH
needs_registry = pytest.mark.skipif(not REAL_REGISTRY.is_file(),
                                    reason="the committed claim registry is not here")


@pytest.fixture(autouse=True)
def fresh_cache():
    """The module caches loaded score files by path, and these tests rewrite paths."""
    claims.clear_cache()
    yield
    claims.clear_cache()


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """A stand-in ``nsc`` benchmark: 2 methods, 6 targets, 3 view sets, 2 places."""
    folder = tmp_path / "nsc"
    folder.mkdir()
    write_bench(folder, gap=1.0)
    monkeypatch.setitem(claims.BENCHMARKS, "nsc", folder)
    return folder


def write_bench(folder: Path, gap: float, region: str = "right") -> Path:
    """``ours_own_look`` beats ``released`` by ``gap`` dB on every target."""
    keys = [f"{place}_model0/{s}|{i}" for place, sets in (("11", ("p0", "p1")), ("22", ("p0",)))
            for s in sets for i in range(1)]
    keys += [f"11_model0/p0|{i}" for i in (1, 2)]
    released = {key: {"psnr": 10.0 + n, "ssim": 0.30, "lpips": 0.60} for n, key in enumerate(sorted(set(keys)))}
    ours = {key: {"psnr": value["psnr"] + gap, "ssim": 0.35, "lpips": 0.50}
            for key, value in released.items()}
    path = folder / f"scores_{region}.json"
    path.write_text(json.dumps({
        "released": {"per_target": released, "all": {"psnr": [0.0, 0.0]}},
        "ours_own_look": {"per_target": ours, "all": {"psnr": [0.0, 0.0]}}}))
    return path


def a_claim(**kwargs) -> claims.Claim:
    base = dict(name="nsc/pooled/ours_own_look/psnr", kind="pooled", benchmark="nsc",
                args={"method": "ours_own_look", "metric": "psnr"})
    return claims.Claim(**{**base, **kwargs})


# ---------------------------------------------------------------------------
# a claim describes itself
# ---------------------------------------------------------------------------
def test_a_claim_of_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="kind must be one of"):
        a_claim(kind="vibes")


def test_a_claim_of_an_unknown_benchmark_is_refused():
    with pytest.raises(ValueError, match="unknown benchmark"):
        a_claim(benchmark="imagenet")


def test_a_claim_knows_which_scores_file_it_reads(bench):
    assert a_claim().scores_path() == bench / "scores_right.json"
    assert a_claim(region="full").scores_path() == bench / "scores_full.json"


def test_a_claim_renders_its_value_at_the_metric_s_precision():
    assert a_claim(value=14.1706).rendered() == "14.17"
    assert a_claim(args={"method": "x", "metric": "lpips"}, value=0.435996).rendered() == "0.436"


def test_a_count_renders_as_a_whole_number():
    assert claims.Claim(name="n", kind="shape", benchmark="nsc", args={"field": "targets"},
                        value=57.0).rendered() == "57"


def test_a_claim_can_say_how_it_is_written_in_the_document():
    assert a_claim(value=14.1706, text="14.17 dB").rendered() == "14.17 dB"


def test_a_claim_round_trips_through_json():
    original = a_claim(value=1.5, documents=("results/README.md",), note="a note", tolerance=0.1)
    again = claims.Claim.from_dict(json.loads(json.dumps(original.as_dict())))
    assert again == original


def test_a_default_tolerance_is_left_out_of_the_recorded_form():
    assert "tolerance" not in a_claim(value=1.0).as_dict()
    assert a_claim(value=1.0, tolerance=0.5).as_dict()["tolerance"] == 0.5


# ---------------------------------------------------------------------------
# computing a claim
# ---------------------------------------------------------------------------
def test_a_pooled_claim_is_the_number_the_benchmark_code_prints(bench):
    scores = benchmark.load_scores(bench / "scores_right.json")
    clusters = benchmark.clusters_for(scores.targets(), "place")
    from timemachine.eval import stats
    expected = stats.clustered_mean(scores.values("ours_own_look", "psnr"), clusters).mean
    assert claims.compute(a_claim()) == pytest.approx(expected)


def test_a_pooled_claim_can_ask_for_the_standard_error(bench):
    value = claims.compute(a_claim(args={"method": "ours_own_look", "metric": "psnr", "part": "se"}))
    assert value > 0


def test_a_paired_claim_is_the_difference_in_the_file_s_own_sign(bench):
    psnr = claims.compute(claims.Claim(
        name="d", kind="paired", benchmark="nsc",
        args={"this": "ours_own_look", "other": "released", "metric": "psnr"}))
    lpips = claims.compute(claims.Claim(
        name="d", kind="paired", benchmark="nsc",
        args={"this": "ours_own_look", "other": "released", "metric": "lpips"}))
    assert psnr == pytest.approx(1.0)           # ours is 1 dB better
    assert lpips == pytest.approx(-0.1)         # and 0.1 lower, which is better


def test_a_wins_claim_counts_targets(bench):
    wins = claims.compute(claims.Claim(
        name="w", kind="wins", benchmark="nsc",
        args={"this": "ours_own_look", "other": "released", "metric": "psnr"}))
    assert wins == 5.0                          # every target


def test_a_shape_claim_counts_targets_sets_or_places(bench):
    def shape(field):
        return claims.compute(claims.Claim(name="s", kind="shape", benchmark="nsc",
                                           args={"field": field}))
    assert (shape("targets"), shape("sets"), shape("places")) == (5.0, 3.0, 2.0)


def test_an_unknown_shape_field_says_what_is_there(bench):
    with pytest.raises(KeyError, match="have:"):
        claims.compute(claims.Claim(name="s", kind="shape", benchmark="nsc",
                                    args={"field": "photographers"}))


def test_a_claim_whose_data_is_absent_raises_the_path(bench, monkeypatch):
    monkeypatch.setitem(claims.BENCHMARKS, "nsc", bench / "nowhere")
    with pytest.raises(FileNotFoundError):
        claims.compute(a_claim())


# ---------------------------------------------------------------------------
# checking a claim
# ---------------------------------------------------------------------------
def test_a_claim_that_still_holds_is_ok(bench, tmp_path):
    value = claims.compute(a_claim())
    result = claims.check(a_claim(value=value), tmp_path)
    assert result.ok and result.status == "ok" and result.computed == pytest.approx(value)


def test_drift_is_caught_and_the_size_of_the_move_is_reported(bench, tmp_path):
    recorded = claims.compute(a_claim())
    write_bench(bench, gap=4.0)                 # the experiment changed
    claims.clear_cache()
    result = claims.check(a_claim(value=recorded), tmp_path)
    assert result.status == "drifted" and "moved by" in result.detail
    assert result.computed == pytest.approx(recorded + 3.0)


def test_a_move_inside_the_tolerance_is_not_drift(bench, tmp_path):
    value = claims.compute(a_claim())
    assert claims.check(a_claim(value=value + 1e-4), tmp_path).ok


def test_a_claim_with_no_recorded_value_asks_to_be_recorded(bench, tmp_path):
    result = claims.check(a_claim(value=None), tmp_path)
    assert result.status == "drifted" and "--update" in result.detail


def test_a_claim_whose_number_has_left_its_document_is_caught(bench, tmp_path):
    (tmp_path / "doc.md").write_text("the model reaches 99.99 dB\n")
    value = claims.compute(a_claim())
    result = claims.check(a_claim(value=value, documents=("doc.md",)), tmp_path)
    assert result.status == "missing" and "doc.md" in result.detail


def test_a_claim_found_in_its_document_is_ok(bench, tmp_path):
    value = claims.compute(a_claim())
    (tmp_path / "doc.md").write_text(f"it reaches {benchmark.format_value('psnr', value)} dB\n")
    assert claims.check(a_claim(value=value, documents=("doc.md",)), tmp_path).ok


def test_a_number_inside_a_longer_number_does_not_count_as_a_quote(bench, tmp_path):
    value = claims.compute(a_claim())                       # 12.00 on this stand-in
    rendered = benchmark.format_value("psnr", value)
    (tmp_path / "doc.md").write_text(f"the id is 9{rendered}7\n")
    assert claims.check(a_claim(value=value, documents=("doc.md",)), tmp_path).status == "missing"


def test_a_document_that_does_not_exist_counts_as_missing(bench, tmp_path):
    value = claims.compute(a_claim())
    result = claims.check(a_claim(value=value, documents=("nowhere.md",)), tmp_path)
    assert result.status == "missing"


def test_absent_data_is_reported_rather_than_raised(bench, tmp_path, monkeypatch):
    monkeypatch.setitem(claims.BENCHMARKS, "nsc", tmp_path / "gone")
    result = claims.check(a_claim(value=1.0), tmp_path)
    assert result.status == "no source" and "gone" in result.detail


def test_a_broken_scores_file_is_reported_as_an_error(bench, tmp_path):
    (bench / "scores_right.json").write_text("{]")
    claims.clear_cache()
    result = claims.check(a_claim(value=1.0), tmp_path)
    assert result.status == "error" and "JSONDecodeError" in result.detail


def test_a_dropped_method_is_reported_as_an_error_not_a_pass(bench, tmp_path):
    body = json.loads((bench / "scores_right.json").read_text())
    del body["ours_own_look"]
    (bench / "scores_right.json").write_text(json.dumps(body))
    claims.clear_cache()
    assert claims.check(a_claim(value=1.0), tmp_path).status == "error"


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------
def test_the_default_claims_cover_the_tables_the_write_up_carries():
    names = {claim.name for claim in claims.default_claims()}
    assert "nsc/pooled/ours_own_look/psnr" in names
    assert "nsc/paired/ours_own_look-nsc/lpips" in names
    assert "nsc/wins/ours_own_look-nsc/lpips" in names
    assert "iconic/paired/ours_own_look-released/psnr" in names
    assert "nsc/shape/places" in names


def test_every_default_claim_is_well_formed():
    for claim in claims.default_claims():
        assert claim.kind in claims.KINDS and claim.benchmark in claims.BENCHMARKS
        assert claim.name and claim.args


def test_the_registry_round_trips(tmp_path):
    original = [a_claim(value=1.0, documents=("results/README.md",)),
                a_claim(name="other", value=2.0)]
    path = claims.save_registry(original, tmp_path / "claims.json")
    assert claims.load_registry(path) == sorted(original, key=lambda c: c.name)


def test_the_registry_is_written_sorted_so_a_diff_is_readable(tmp_path):
    path = claims.save_registry([a_claim(name="z", value=1.0), a_claim(name="a", value=2.0)],
                                tmp_path / "claims.json")
    names = [entry["name"] for entry in json.loads(path.read_text())["claims"]]
    assert names == ["a", "z"]


def test_an_absent_registry_gives_the_default_claims(tmp_path):
    loaded = claims.load_registry(tmp_path / "nothing.json")
    assert [c.name for c in loaded] == [c.name for c in claims.default_claims()]


def test_merging_adds_new_default_claims_and_keeps_what_was_recorded(tmp_path):
    recorded = [a_claim(value=99.0, documents=("results/README.md",), note="kept")]
    merged = claims.merge(recorded)
    kept = [c for c in merged if c.name == recorded[0].name][0]
    assert kept.value == 99.0 and kept.note == "kept"
    assert len(merged) == len(claims.default_claims())      # the rest were added


def test_updating_records_the_value_and_says_what_moved(bench):
    first, changed = claims.updated([a_claim(value=None)])
    assert first[0].value is not None and "recorded" in changed[0]
    write_bench(bench, gap=5.0)
    claims.clear_cache()
    second, changed = claims.updated(first)
    assert second[0].value != first[0].value and "->" in changed[0]


def test_updating_leaves_a_claim_it_cannot_compute_alone(bench, monkeypatch):
    monkeypatch.setitem(claims.BENCHMARKS, "nsc", bench / "gone")
    out, changed = claims.updated([a_claim(value=7.0)])
    assert out[0].value == 7.0 and "left as it was" in changed[0]


def test_the_rendered_results_put_failures_first_and_count_them(bench, tmp_path):
    good = a_claim(name="good", value=claims.compute(a_claim()))
    bad = a_claim(name="bad", value=0.0)
    text = claims.render_results(claims.check_all([good, bad], tmp_path))
    assert text.splitlines()[0].startswith("DRIFT")
    assert "2 claims:" in text and "1 ok" in text


# ---------------------------------------------------------------------------
# the command
# ---------------------------------------------------------------------------
def test_the_command_passes_when_every_claim_holds(bench, tmp_path, capsys):
    registry = claims.save_registry([a_claim(value=claims.compute(a_claim()))],
                                    tmp_path / "claims.json")
    code = check_claims.main(["--registry", str(registry), "--root", str(tmp_path)])
    assert code == 0 and "1 claims: 1 ok" in capsys.readouterr().out


def test_the_command_fails_when_something_drifted(bench, tmp_path, capsys):
    registry = claims.save_registry([a_claim(value=0.0)], tmp_path / "claims.json")
    code = check_claims.main(["--registry", str(registry), "--root", str(tmp_path)])
    assert code == 1
    out = capsys.readouterr()
    assert "DRIFT" in out.out and "no longer match" in out.err


def test_the_command_can_record_the_new_values(bench, tmp_path, capsys):
    registry = claims.save_registry([a_claim(value=0.0)], tmp_path / "claims.json")
    code = check_claims.main(["--registry", str(registry), "--update"])
    assert code == 0 and "check the diff" in capsys.readouterr().out
    assert claims.load_registry(registry)[0].value == pytest.approx(claims.compute(a_claim()))


def test_recording_cannot_be_narrowed_to_part_of_the_registry(bench, tmp_path, capsys):
    registry = claims.save_registry([a_claim(value=0.0)], tmp_path / "claims.json")
    code = check_claims.main(["--registry", str(registry), "--update", "--only", "psnr"])
    assert code == 2 and "whole registry" in capsys.readouterr().err


def test_the_command_can_check_part_of_the_registry(bench, tmp_path, capsys):
    registry = claims.save_registry(
        [a_claim(name="nsc/pooled/a/psnr", value=claims.compute(a_claim())),
         a_claim(name="nsc/pooled/b/ssim", value=0.0)], tmp_path / "claims.json")
    code = check_claims.main(["--registry", str(registry), "--root", str(tmp_path),
                              "--only", "a/psnr"])
    assert code == 0 and "1 claims" in capsys.readouterr().out


def test_a_filter_that_matches_nothing_is_an_error_not_a_pass(bench, tmp_path, capsys):
    registry = claims.save_registry([a_claim(value=1.0)], tmp_path / "claims.json")
    code = check_claims.main(["--registry", str(registry), "--only", "nothing-like-this"])
    assert code == 2 and "no claim matches" in capsys.readouterr().err


def test_an_unreadable_registry_is_reported(tmp_path, capsys):
    path = tmp_path / "claims.json"
    path.write_text("{]")
    assert check_claims.main(["--registry", str(path)]) == 2
    assert "cannot read" in capsys.readouterr().err


def test_the_command_writes_its_results_as_json(bench, tmp_path, capsys):
    registry = claims.save_registry([a_claim(value=0.0)], tmp_path / "claims.json")
    out = tmp_path / "results.json"
    check_claims.main(["--registry", str(registry), "--root", str(tmp_path), "--json", str(out)])
    body = json.loads(out.read_text())
    assert body[0]["status"] == "drifted" and body[0]["recorded"] == 0.0


def test_quiet_prints_only_the_failures(bench, tmp_path, capsys):
    registry = claims.save_registry(
        [a_claim(name="good", value=claims.compute(a_claim())), a_claim(name="bad", value=0.0)],
        tmp_path / "claims.json")
    check_claims.main(["--registry", str(registry), "--root", str(tmp_path), "--quiet"])
    out = capsys.readouterr().out
    assert "bad" in out and "good" not in out


# ---------------------------------------------------------------------------
# the committed registry
# ---------------------------------------------------------------------------
@needs_registry
def test_the_committed_registry_holds_a_value_for_every_claim():
    for claim in claims.load_registry():
        assert claim.value is not None, f"{claim.name} has no recorded value"


@needs_registry
def test_the_committed_registry_still_matches_the_committed_data_and_documents():
    # This is the test that fails when a benchmark is re-scored and the write-up is not updated.
    failed = [result.line() for result in claims.check_all(claims.load_registry()) if not result.ok]
    assert not failed, "\n".join(failed)
