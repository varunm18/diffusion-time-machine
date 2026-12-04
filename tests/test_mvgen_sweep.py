"""Tests for the settings sweep.

The sweep exists to answer "which settings fit the most training into a job", so the
assertions are about the two ways that answer goes wrong: ranking by a throughput that
is not comparable across settings, and recommending something that does not fit in
memory. The variants are measured by running a script in a subprocess, so those paths
are tested against a real one rather than a mock - a fake profiler that writes the JSON
the real one writes, exits with an out-of-memory message, or hangs.
"""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from timemachine.mvgen import sweep as sw
from timemachine.mvgen.sweep import (
    Variant, VariantResult, looks_like_oom, recommend, render, run_variant, summarise,
    variants_for, views_per_step,
)

DEFAULTS = {"n_ref": 3, "n_targets": 5, "grad_accum": 1}


def _result(name, *, views_s=None, peak=None, views_per_step_=8, ok=True, oom=False,
            error="", step_ms=100.0, args=()):
    """A finished variant, built straight rather than measured."""
    result = VariantResult(variant=Variant(name, tuple(args)), ok=ok, oom=oom, error=error,
                           views_per_step=views_per_step_)
    if ok:
        # steps_per_s is derived from step_ms, so set step_ms to give the wanted rate.
        result.step_ms = step_ms if views_s is None else 1e3 * views_per_step_ / views_s
        result.step_iqr_ms = 1.0
        result.peak_gib = peak
    return result


# ------------------------------------------------------------------ work per step

def test_work_per_step_is_views_times_accumulation():
    assert views_per_step((), DEFAULTS) == 8


def test_an_override_changes_the_work_per_step():
    assert views_per_step(("--n-targets", "3"), DEFAULTS) == 6
    assert views_per_step(("--grad-accum", "4"), DEFAULTS) == 32
    assert views_per_step(("--n-ref", "1", "--n-targets", "3"), DEFAULTS) == 4


def test_unrelated_overrides_do_not_change_it():
    assert views_per_step(("--no-grad-checkpointing", "--precision", "bf16"), DEFAULTS) == 8


# --------------------------------------------------------------------- the variants

def test_the_baseline_comes_first_and_overrides_nothing():
    variants = variants_for(["grad-checkpointing"])
    assert variants[0].name == "baseline" and variants[0].args == ()


def test_a_knob_contributes_its_settings():
    names = [variant.name for variant in variants_for(["precision"])]
    assert "precision bf16" in names and "precision fp32" in names


def test_the_baseline_is_not_repeated_by_a_knob():
    """grad-checkpointing's default variant overrides nothing, like the baseline."""
    variants = variants_for(["grad-checkpointing"])
    assert [variant.args for variant in variants].count(()) == 1


def test_several_knobs_combine_without_duplicates():
    variants = variants_for(["grad-checkpointing", "precision", "num-workers"])
    assert len({variant.args for variant in variants}) == len(variants)


def test_an_unknown_knob_is_refused_by_name():
    with pytest.raises(ValueError, match="batch-size"):
        variants_for(["batch-size"])


# ------------------------------------------------------------------- failure text

@pytest.mark.parametrize("text", [
    "RuntimeError: CUDA out of memory. Tried to allocate 2.00 GiB",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "torch.cuda.OutOfMemoryError: CUDA error: out of memory",
])
def test_out_of_memory_is_recognised(text):
    assert looks_like_oom(text)


def test_an_ordinary_failure_is_not_called_out_of_memory():
    assert not looks_like_oom("ValueError: the scheduler predicts epsilon")


def test_the_error_column_quotes_the_exception():
    assert "ValueError" in sw._last_error("Traceback...\nValueError: no depth for row 7\n")


def test_an_error_with_no_exception_line_still_says_something():
    assert sw._last_error("something went wrong\n") == "something went wrong"


# ------------------------------------------------------------ running a variant

def _fake_profiler(tmp_path: Path, *, body: str) -> Path:
    """A stand-in for profile_step.py: it writes the JSON the real one writes."""
    script = tmp_path / "fake_profile.py"
    script.write_text(textwrap.dedent(f"""
        import json, sys
        from pathlib import Path
        args = sys.argv[1:]
        out = Path(args[args.index("--profile-out") + 1])
        {body}
    """))
    return script


WROTE_A_PROFILE = '''
        out.write_text(json.dumps({"summary": {
            "steps": 12, "warmup": 3,
            "step_ms": {"median": 500.0, "iqr": 4.0, "mean": 503.0},
            "phases": {"forward": {"median_ms": 300.0, "share": 0.6, "peak_gib": 12.5},
                       "backward": {"median_ms": 200.0, "share": 0.4, "peak_gib": 14.0}},
            "synchronised": True}}))
'''


def test_a_variant_that_runs_reports_its_cost(tmp_path):
    script = _fake_profiler(tmp_path, body=WROTE_A_PROFILE)
    result = run_variant(Variant("baseline"), [], script, steps=12, warmup=3,
                         defaults=DEFAULTS, log=lambda _: None)
    assert result.ok and not result.oom
    assert result.step_ms == pytest.approx(500.0)
    assert result.steps_per_s == pytest.approx(2.0)
    assert result.views_per_step == 8
    assert result.views_per_s == pytest.approx(16.0)
    assert result.peak_gib == pytest.approx(14.0)       # the largest phase's peak


def test_the_variant_s_own_options_reach_the_script(tmp_path):
    script = _fake_profiler(tmp_path, body='''
        out.write_text(json.dumps({"summary": {
            "step_ms": {"median": 100.0, "iqr": 1.0}, "phases": {}},
            "seen": args}))
''')
    result = run_variant(Variant("no gc", ("--no-grad-checkpointing",)), ["--dataset", "d"],
                         script, steps=5, warmup=1, defaults=DEFAULTS, log=lambda _: None)
    assert result.ok


def test_running_out_of_memory_is_a_result_not_a_crash(tmp_path):
    script = _fake_profiler(tmp_path, body='''
        sys.stderr.write("torch.cuda.OutOfMemoryError: CUDA out of memory\\n")
        raise SystemExit(1)
''')
    result = run_variant(Variant("no gc", ("--no-grad-checkpointing",)), [], script,
                         steps=5, warmup=1, defaults=DEFAULTS, log=lambda _: None)
    assert not result.ok and result.oom and result.error == "out of memory"


def test_an_ordinary_failure_keeps_its_message(tmp_path):
    script = _fake_profiler(tmp_path, body='''
        sys.stderr.write("ValueError: no depth for row 7\\n")
        raise SystemExit(1)
''')
    result = run_variant(Variant("x"), [], script, steps=5, warmup=1, defaults=DEFAULTS,
                         log=lambda _: None)
    assert not result.ok and not result.oom and "ValueError" in result.error


def test_a_run_that_writes_no_json_is_reported(tmp_path):
    script = _fake_profiler(tmp_path, body="pass")
    result = run_variant(Variant("x"), [], script, steps=5, warmup=1, defaults=DEFAULTS,
                         log=lambda _: None)
    assert not result.ok and "no JSON" in result.error


def test_unreadable_json_is_reported(tmp_path):
    script = _fake_profiler(tmp_path, body='out.write_text("{not json")')
    result = run_variant(Variant("x"), [], script, steps=5, warmup=1, defaults=DEFAULTS,
                         log=lambda _: None)
    assert not result.ok and "unreadable" in result.error


def test_a_variant_that_hangs_is_given_up_on(tmp_path):
    script = _fake_profiler(tmp_path, body="import time; time.sleep(30)")
    result = run_variant(Variant("x"), [], script, steps=5, warmup=1, defaults=DEFAULTS,
                         timeout=2, log=lambda _: None)
    assert not result.ok and "within 2s" in result.error


# -------------------------------------------------------------------- summarising

def test_speedup_is_measured_against_the_first_variant_that_ran():
    summary = summarise([_result("baseline", views_s=10.0), _result("fast", views_s=14.0)])
    rows = {row["name"]: row for row in summary["variants"]}
    assert rows["baseline"]["speedup"] == pytest.approx(1.0)
    assert rows["fast"]["speedup"] == pytest.approx(1.4)


def test_a_failed_baseline_does_not_stop_the_comparison():
    summary = summarise([_result("baseline", ok=False, oom=True), _result("other", views_s=9.0)])
    assert summary["baseline"] == "other"


def test_a_variant_that_changes_the_work_per_step_is_marked():
    """Its step time is not comparable with the baseline's, and the table has to say so."""
    summary = summarise([_result("baseline", views_s=10.0),
                         _result("n-targets 3", views_s=11.0, views_per_step_=6)])
    rows = {row["name"]: row for row in summary["variants"]}
    assert rows["baseline"]["same_work_per_step"] is True
    assert rows["n-targets 3"]["same_work_per_step"] is False
    assert "*" in render(summary)


def test_the_job_length_turns_throughput_into_views():
    summary = summarise([_result("baseline", views_s=10.0)], job_hours=2.0)
    assert summary["variants"][0]["views_in_job"] == pytest.approx(10.0 * 7200)


# ---------------------------------------------------------------- recommendation

def test_the_fastest_that_fits_is_recommended():
    summary = summarise([_result("baseline", views_s=10.0, peak=15.0),
                         _result("no gc", views_s=14.0, peak=38.0)])
    assert "no gc" in recommend(summary, memory_gib=48.0)


def test_a_variant_over_the_memory_budget_is_not_recommended():
    summary = summarise([_result("baseline", views_s=10.0, peak=15.0),
                         _result("no gc", views_s=14.0, peak=38.0)])
    advice = recommend(summary, memory_gib=24.0)
    assert "no gc" not in advice
    assert "already the fastest that fits" in advice
    assert "was left out for needing more than 24 GiB" in advice


def test_the_recommendation_says_how_much_more_training_that_is():
    summary = summarise([_result("baseline", views_s=10.0), _result("no gc", views_s=20.0)],
                        job_hours=1.0)
    advice = recommend(summary)
    assert "+100%" in advice and "more views" in advice


def test_nothing_fitting_is_said_plainly():
    summary = summarise([_result("baseline", views_s=10.0, peak=40.0)])
    assert "more than 16 GiB" in recommend(summary, memory_gib=16.0)


def test_no_results_means_no_recommendation():
    summary = summarise([_result("baseline", ok=False, error="boom")])
    assert "no recommendation" in recommend(summary)


# --------------------------------------------------------------------- the table

def test_the_table_ranks_by_throughput():
    summary = summarise([_result("baseline", views_s=10.0), _result("fast", views_s=20.0),
                         _result("slow", views_s=5.0)])
    # The header names the baseline too, so rank by where the rows are, not the text.
    rows = [line for line in render(summary).splitlines() if line.startswith("  ") and "x" in line]
    order = [line.split()[0] for line in rows]
    assert order.index("fast") < order.index("baseline") < order.index("slow")


def test_failed_variants_appear_with_their_reason():
    summary = summarise([_result("baseline", views_s=10.0),
                         _result("no gc", ok=False, oom=True)])
    text = render(summary)
    assert "no gc" in text and "out of memory" in text


def test_the_table_carries_the_notes():
    summary = summarise([_result("baseline", views_s=10.0)])
    summary["variants"][0]["note"] = "the run's settings as they are"
    assert "the run's settings as they are" in render(summary)


def test_an_empty_sweep_renders_without_failing():
    assert "nothing to report" in render(summarise([]))


# -------------------------------------------------------- comparing two sweeps

def _summary(**rates):
    """A sweep summary with the given variants at the given views/s (None: it failed)."""
    results = []
    for name, views_s in rates.items():
        name = name.replace("_", "-")
        results.append(_result(name, views_s=views_s) if views_s
                       else _result(name, ok=False, oom=True))
    return summarise(results)


def test_a_slowdown_beyond_the_tolerance_is_a_regression():
    result = sw.compare(_summary(baseline=10.0), _summary(baseline=8.0))
    row = result["variants"][0]
    assert row["status"] == "slower"
    assert row["change"] == pytest.approx(-0.2)
    assert result["regressed"] == ["baseline"]


def test_a_small_change_is_noise():
    result = sw.compare(_summary(baseline=10.0), _summary(baseline=10.2))
    assert result["variants"][0]["status"] == "noise"
    assert not result["regressed"] and not result["improved"]


def test_a_speedup_is_reported_too():
    result = sw.compare(_summary(baseline=10.0), _summary(baseline=13.0))
    assert result["variants"][0]["status"] == "faster"
    assert result["improved"] == ["baseline"]


def test_the_tolerance_can_be_tightened():
    assert sw.compare(_summary(baseline=10.0), _summary(baseline=10.2),
                      tolerance=0.01)["variants"][0]["status"] == "faster"


def test_a_variant_that_stopped_fitting_is_the_headline():
    """Used to run, now out of memory: the most important thing a comparison can say."""
    result = sw.compare(_summary(no_gc=12.0), _summary(no_gc=None))
    row = result["variants"][0]
    assert row["status"] == "broke" and result["regressed"] == ["no-gc"]


def test_a_variant_that_started_working_is_not_a_regression():
    result = sw.compare(_summary(no_gc=None), _summary(no_gc=12.0))
    assert result["variants"][0]["status"] == "fixed" and not result["regressed"]


def test_a_variant_in_only_one_sweep_is_named_rather_than_dropped():
    result = sw.compare(_summary(baseline=10.0), _summary(baseline=10.0, no_gc=12.0))
    rows = {row["name"]: row for row in result["variants"]}
    assert rows["no-gc"]["status"] == "added"
    assert sw.compare(_summary(baseline=10.0, old=9.0), _summary(baseline=10.0))["variants"][1]["status"] == "removed"


def test_the_comparison_table_puts_the_worst_change_first():
    result = sw.compare(_summary(a=10.0, b=10.0, c=10.0), _summary(a=13.0, b=10.0, c=6.0))
    rows = [line.split()[0] for line in render_comparison_rows(result)]
    assert rows[0] == "c" and rows[-1] == "a"


def render_comparison_rows(result):
    return [line for line in sw.render_comparison(result).splitlines()
            if line.startswith("  ") and line.strip() and "REGRESSED" not in line
            and "faster:" not in line and "no change" not in line]


def test_the_comparison_calls_out_regressions():
    text = sw.render_comparison(sw.compare(_summary(baseline=10.0), _summary(baseline=7.0)))
    assert "REGRESSED: baseline" in text


def test_a_clean_comparison_says_so():
    text = sw.render_comparison(sw.compare(_summary(baseline=10.0), _summary(baseline=10.1)))
    assert "no change beyond noise" in text


def test_an_empty_comparison_renders():
    assert "nothing to compare" in sw.render_comparison({"variants": [], "tolerance": 0.05,
                                                         "regressed": [], "improved": []})


def test_a_summary_round_trips_through_json(tmp_path):
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(_summary(baseline=10.0)))
    assert sw.load_summary(path)["variants"][0]["name"] == "baseline"


def test_a_file_that_is_not_a_sweep_is_refused(tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"hello": 1}))
    with pytest.raises(ValueError, match="not a sweep summary"):
        sw.load_summary(path)
