"""Unit tests of ``timemachine.eval.benchmark``: reading a benchmark's scores and comparing methods.

Covered, one behaviour per test: parsing a target id into its view set and its place (including the
two Notre-Dame sets that must land in one place); reading a scores file, and refusing one that has
no per-target scores rather than falling back to pooled means; orientation, so that "better" means
the same thing for LPIPS as for PSNR; the comparison's parts (paired estimate, bootstrap, signs,
leave-one-out, Holm over the family); the rendered table and the LaTeX one; and the behaviour on
the **committed benchmark files**, which is what the write-up quotes.

Most tests build a small scores file by hand (:func:`write_scores`), so they are exact; the ones
that read ``data/benchmark/`` are marked and skip if those files are not in the checkout.
"""
import json
import math
from pathlib import Path

import pytest

from timemachine.eval import benchmark, stats

REPO = Path(__file__).resolve().parents[1]
NSC = REPO / "data" / "benchmark" / "nsc" / "scores_right.json"
ICONIC = REPO / "data" / "benchmark" / "iconic" / "scores_right.json"
needs_nsc = pytest.mark.skipif(not NSC.is_file(), reason="the committed NSC benchmark is not here")
needs_iconic = pytest.mark.skipif(not ICONIC.is_file(), reason="the committed iconic benchmark is not here")


def write_scores(path: Path, per_method: dict[str, dict[str, dict[str, float]]],
                 pooled: bool = True) -> Path:
    """A scores file in the shape ``benchmark_score.py`` writes."""
    body = {}
    for method, targets in per_method.items():
        part = {"per_target": targets}
        if pooled:
            metrics = sorted({m for scores in targets.values() for m in scores})
            part["all"] = {m: [sum(s[m] for s in targets.values()) / len(targets), 0.1] for m in metrics}
        body[method] = part
    path.write_text(json.dumps(body))
    return path


def simple(path: Path) -> benchmark.Scores:
    """Two methods, 6 targets, 3 view sets, 2 places; ``good`` beats ``bad`` by 1 dB everywhere."""
    targets = {}
    for place, sets in (("11", ("p0", "p1")), ("22", ("p0",))):
        for set_name in sets:
            for i in range(2):
                targets[f"{place}_model0/{set_name}|{i}"] = None
    bad = {key: {"psnr": 10.0 + i, "ssim": 0.3, "lpips": 0.6}
           for i, key in enumerate(sorted(targets))}
    good = {key: {"psnr": value["psnr"] + 1.0, "ssim": 0.35, "lpips": 0.5}
            for key, value in bad.items()}
    write_scores(path, {"bad": bad, "good": good})
    return benchmark.load_scores(path)


# ---------------------------------------------------------------------------
# target ids
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("target, expected_set, expected_place", [
    ("131955_model0/p1|0", "131955_model0/p1", "131955"),
    ("25512_model0_v2/mod-aft/1|3", "25512_model0_v2/mod-aft/1", "25512"),
    ("102311_model3/old_targets|4", "102311_model3/old_targets", "102311"),
])
def test_a_target_id_gives_its_view_set_and_its_place(target, expected_set, expected_place):
    assert benchmark.set_of(target) == expected_set
    assert benchmark.place_of(target) == expected_place


def test_two_view_sets_of_one_landmark_are_one_place():
    # The two Notre-Dame sets run in opposite directions in time. They are one landmark, and
    # counting them as two independent pieces of evidence is exactly the error to avoid.
    forwards = "25512_model0_v2/mod-aft/1|0"
    backwards = "25512_model0_v2/aft-mod/1|0"
    assert benchmark.set_of(forwards) != benchmark.set_of(backwards)
    assert benchmark.place_of(forwards) == benchmark.place_of(backwards) == "25512"


def test_a_reconstruction_without_a_numeric_scene_falls_back_to_its_own_name():
    assert benchmark.place_of("handmade_set/p0|1") == "handmade_set"


def test_the_three_cluster_levels_group_differently():
    targets = ["11_model0/p0|0", "11_model0/p0|1", "11_model0/p1|0", "22_model0/p0|0"]
    assert len(set(benchmark.clusters_for(targets, "target").values())) == 4
    assert len(set(benchmark.clusters_for(targets, "set").values())) == 3
    assert len(set(benchmark.clusters_for(targets, "place").values())) == 2


def test_an_unknown_cluster_level_is_refused():
    with pytest.raises(ValueError, match="level must be one of"):
        benchmark.clusters_for(["a|0"], "photographer")


# ---------------------------------------------------------------------------
# the metrics table
# ---------------------------------------------------------------------------
def test_lpips_is_the_only_metric_where_lower_is_better():
    assert benchmark.higher_is_better("psnr") and benchmark.higher_is_better("ssim")
    assert not benchmark.higher_is_better("lpips")


def test_an_unknown_metric_is_refused_rather_than_guessed():
    with pytest.raises(KeyError, match="unknown metric"):
        benchmark.higher_is_better("fid")


def test_each_metric_prints_at_the_precision_the_tables_use():
    assert benchmark.format_value("psnr", 14.1706) == "14.17"
    assert benchmark.format_value("lpips", 0.435996) == "0.436"
    assert benchmark.metric_label("psnr") == "PSNR (dB)"


# ---------------------------------------------------------------------------
# reading a scores file
# ---------------------------------------------------------------------------
def test_a_scores_file_is_read_into_per_target_values(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    assert scores.methods == ["bad", "good"]
    assert scores.shape() == {"targets": 6, "sets": 3, "places": 2, "clusters": 2}
    assert scores.region == "right"
    assert len(scores.values("good", "psnr")) == 6


def test_a_file_without_per_target_scores_is_refused_rather_than_pooled(tmp_path):
    # Falling back to the pooled means is precisely the unpaired comparison this module replaces.
    path = tmp_path / "scores_right.json"
    path.write_text(json.dumps({"ours": {"all": {"psnr": [14.0, 0.3]}}}))
    with pytest.raises(ValueError, match="no per-target scores"):
        benchmark.load_scores(path)


def test_a_file_that_is_not_an_object_is_refused(tmp_path):
    path = tmp_path / "scores_right.json"
    path.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(ValueError, match="does not hold a benchmark"):
        benchmark.load_scores(path)


def test_a_method_the_file_does_not_have_is_named_in_the_error(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    with pytest.raises(KeyError, match="no method 'nsc'"):
        scores.values("nsc", "psnr")


def test_the_region_comes_from_the_file_name(tmp_path):
    scores = simple(tmp_path / "scores_full.json")
    assert scores.region == "full"


def test_targets_without_a_metric_are_skipped_not_counted_as_zero(tmp_path):
    path = tmp_path / "scores_right.json"
    write_scores(path, {"a": {"11_model0/p0|0": {"psnr": 10.0}, "11_model0/p0|1": {"ssim": 0.3}}},
                 pooled=False)
    scores = benchmark.load_scores(path)
    assert list(scores.values("a", "psnr")) == ["11_model0/p0|0"]


def test_the_common_targets_are_the_ones_every_method_scored(tmp_path):
    path = tmp_path / "scores_right.json"
    write_scores(path, {"a": {"11_model0/p0|0": {"psnr": 1.0}, "11_model0/p0|1": {"psnr": 2.0}},
                        "b": {"11_model0/p0|0": {"psnr": 3.0}}}, pooled=False)
    scores = benchmark.load_scores(path)
    assert scores.targets() == ["11_model0/p0|0"]
    assert scores.targets("a") == ["11_model0/p0|0", "11_model0/p0|1"]


# ---------------------------------------------------------------------------
# one comparison
# ---------------------------------------------------------------------------
def test_a_comparison_is_paired_and_clustered(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare(scores, "good", "bad", "psnr", resamples=200)
    assert out.estimate.mean == pytest.approx(1.0)      # a constant 1 dB on every target
    assert out.estimate.se == pytest.approx(0.0, abs=1e-12)
    assert (out.estimate.targets, out.estimate.clusters) == (6, 2)
    assert out.signs.wins == 6 and out.better is True


def test_better_means_the_same_thing_for_lpips_as_for_psnr(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    # good has the LOWER lpips (0.5 against 0.6), which is better
    out = benchmark.compare(scores, "good", "bad", "lpips", resamples=200)
    assert out.better is True
    assert out.estimate.mean == pytest.approx(0.1)      # oriented: positive is better
    assert out.raw.mean == pytest.approx(-0.1)          # raw: the file's own sign
    assert out.improvement() == "-0.100"


def test_the_printed_interval_follows_the_printed_difference(tmp_path):
    # An interval of [0.17, 0.29] printed beside a difference of -0.23 would be a reading trap.
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare(scores, "good", "bad", "lpips", resamples=200)
    low, high = out.raw_interval()
    assert low <= out.raw.mean <= high and high <= 0


def test_the_oriented_interval_is_kept_as_computed(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare(scores, "good", "bad", "psnr", resamples=200)
    assert out.raw_interval() == (out.bootstrap.low, out.bootstrap.high)


def test_a_comparison_knows_which_targets_each_side_wins(tmp_path):
    path = tmp_path / "scores_right.json"
    write_scores(path, {
        "a": {f"11_model0/p0|{i}": {"psnr": v} for i, v in enumerate([10.0, 10.0, 10.0, 10.0])},
        "b": {f"11_model0/p0|{i}": {"psnr": v} for i, v in enumerate([9.0, 9.0, 11.0, 10.0])},
    }, pooled=False)
    out = benchmark.compare(benchmark.load_scores(path), "a", "b", "psnr", resamples=100)
    assert (out.signs.wins, out.signs.losses, out.signs.ties) == (2, 1, 1)


def test_a_comparison_carries_the_difference_with_each_place_dropped(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare(scores, "good", "bad", "psnr", resamples=100)
    assert set(out.leave_one_out.without) == {"11", "22"}


def test_a_comparison_serialises_to_json_ready_data(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    body = benchmark.compare(scores, "good", "bad", "psnr", resamples=100).as_dict()
    json.dumps(body)                                    # must not raise
    assert body["metric"] == "psnr" and body["this"] == "good" and body["level"] == "place"
    assert set(body) >= {"oriented", "raw", "bootstrap", "signs", "leave_one_out", "p_value"}


def test_comparing_at_a_finer_level_gives_a_smaller_standard_error(tmp_path):
    # Targets of one place agree with each other, so pretending they are independent understates
    # the error. This is the whole reason the level is a setting and the default is "place".
    path = tmp_path / "scores_right.json"
    a, b = {}, {}
    for place, offset in (("11", 2.0), ("22", -2.0)):
        for i in range(4):
            key = f"{place}_model0/p0|{i}"
            a[key], b[key] = {"psnr": 10.0 + offset}, {"psnr": 10.0}
    write_scores(path, {"a": a, "b": b}, pooled=False)
    scores = benchmark.load_scores(path)
    by_target = benchmark.compare(scores, "a", "b", "psnr", "target", resamples=100)
    by_place = benchmark.compare(scores, "a", "b", "psnr", "place", resamples=100)
    assert by_target.estimate.mean == pytest.approx(by_place.estimate.mean)
    assert by_place.estimate.se > by_target.estimate.se


# ---------------------------------------------------------------------------
# a table of comparisons
# ---------------------------------------------------------------------------
def test_compare_all_covers_every_other_method_and_metric(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare_all(scores, "good", resamples=100)
    assert {(c.other, c.metric) for c in out} == {("bad", m) for m in benchmark.METRIC_NAMES}


def test_the_family_is_holm_adjusted_and_never_made_smaller(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare_all(scores, "good", resamples=100)
    assert all(c.p_adjusted is not None and c.p_adjusted >= c.p_value for c in out)


def test_the_adjustment_can_be_left_off_for_a_caller_that_pools_several_runs(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare_all(scores, "good", resamples=100, adjust=False)
    assert all(c.p_adjusted is None for c in out)


def test_significance_needs_both_the_test_and_the_interval(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    out = benchmark.compare(scores, "good", "bad", "psnr", resamples=400)
    assert out.significant                      # 6 of 6 targets and an interval well clear of zero
    nothing = benchmark.compare(scores, "good", "good", "psnr", resamples=400)
    assert not nothing.significant and nothing.estimate.mean == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------
def test_the_table_names_the_design_it_rests_on(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    text = benchmark.render_comparisons(benchmark.compare_all(scores, "good", resamples=100))
    assert "6 targets in 2 places" in text
    assert "psnr" in text and "wins" in text


def test_an_empty_table_says_so_rather_than_crashing():
    assert benchmark.render_comparisons([]) == "(no comparisons)"


def test_the_leave_one_out_lines_mark_the_most_influential_place(tmp_path):
    path = tmp_path / "scores_right.json"
    a, b = {}, {}
    for place, offset in (("11", 10.0), ("22", 0.0), ("33", 0.0)):
        key = f"{place}_model0/p0|0"
        a[key], b[key] = {"psnr": 10.0 + offset}, {"psnr": 10.0}
    write_scores(path, {"a": a, "b": b}, pooled=False)
    out = benchmark.compare(benchmark.load_scores(path), "a", "b", "psnr", resamples=100)
    text = benchmark.render_leave_one_out(out)
    assert "without 11" in text and "moves it most" in text


def test_the_latex_table_is_a_booktabs_table_with_cluster_robust_errors(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    text = benchmark.latex_table(scores, [(None, ["bad", "good"])])
    assert text.startswith(r"\begin{tabular}{lccc}") and r"\bottomrule" in text
    assert r"\pm" in text and "PSNR (dB) $\\uparrow$" in text
    assert "LPIPS $\\downarrow$" in text


def test_the_latex_table_bolds_the_best_value_in_each_column(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    text = benchmark.latex_table(scores, [(None, ["bad", "good"])])
    good_row = [line for line in text.splitlines() if line.startswith("Ours") or "good" in line][0]
    assert r"\mathbf" in good_row               # good is better on all three


def test_the_latex_table_can_be_wrapped_in_a_float_with_a_caption(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    text = benchmark.latex_table(scores, [("A group", ["bad", "good"])],
                                 caption="A caption", label="tab:x")
    assert text.startswith(r"\begin{table}[t]") and r"\caption{A caption}" in text
    assert r"\label{tab:x}" in text and r"\multicolumn{4}{l}{\textbf{A group}}" in text


def test_the_summary_is_json_ready(tmp_path):
    scores = simple(tmp_path / "scores_right.json")
    body = benchmark.summary(scores, "good", resamples=100)
    json.dumps(body)
    assert body["shape"]["places"] == 2 and body["level"] == "place"
    assert len(body["comparisons"]) == len(benchmark.METRIC_NAMES)


# ---------------------------------------------------------------------------
# the committed benchmarks: what the write-up actually quotes
# ---------------------------------------------------------------------------
@needs_nsc
def test_the_committed_nsc_benchmark_has_the_shape_the_write_up_states():
    scores = benchmark.load_scores(NSC)
    assert scores.shape() == {"targets": 57, "sets": 12, "places": 7, "clusters": 7}
    assert set(scores.methods) == {"released", "ours", "ours_own_look", "nsc"}


@needs_nsc
def test_the_pooled_means_match_the_table_in_the_results_write_up():
    scores = benchmark.load_scores(NSC)
    clusters = benchmark.clusters_for(scores.targets(), "place")
    expected = {("released", "psnr"): 10.75, ("ours", "psnr"): 11.43,
                ("ours_own_look", "psnr"): 14.17, ("nsc", "psnr"): 13.44,
                ("ours_own_look", "lpips"): 0.436, ("nsc", "lpips"): 0.670}
    for (method, metric), value in expected.items():
        got = stats.clustered_mean(scores.values(method, metric), clusters).mean
        assert benchmark.format_value(metric, got) == benchmark.format_value(metric, value)


@needs_nsc
def test_clustering_by_place_widens_the_error_on_the_real_benchmark():
    # The number that motivates this module: pooling 57 targets understates the error of the
    # headline difference by more than half.
    scores = benchmark.load_scores(NSC)
    by_target = benchmark.compare(scores, "ours_own_look", "nsc", "psnr", "target", resamples=100)
    by_place = benchmark.compare(scores, "ours_own_look", "nsc", "psnr", "place", resamples=100)
    assert by_target.estimate.se < 0.25 < 0.33 < by_place.estimate.se


@needs_nsc
def test_the_perceptual_measures_carry_the_result_against_nsc_and_psnr_is_the_weak_one():
    scores = benchmark.load_scores(NSC)
    out = {c.metric: c for c in benchmark.compare_all(scores, "ours_own_look", ["nsc"], resamples=2000)}
    assert out["lpips"].signs.wins >= 55 and out["ssim"].signs.wins >= 48
    assert out["psnr"].signs.wins < 40
    # a z-score of about 2 on PSNR against 3 and 6 on the perceptual measures
    assert out["psnr"].estimate.z_score() < 2.5 < out["ssim"].estimate.z_score()
    assert out["lpips"].estimate.z_score() > 5


@needs_nsc
def test_the_advantage_over_the_released_backbone_survives_dropping_any_one_place():
    scores = benchmark.load_scores(NSC)
    out = benchmark.compare(scores, "ours_own_look", "released", "psnr", resamples=100)
    assert out.leave_one_out.low > 2.5          # the weakest place still leaves a large gap


@needs_iconic
def test_the_second_benchmark_replicates_the_advantage_over_the_released_backbone():
    scores = benchmark.load_scores(ICONIC)
    assert scores.shape()["places"] == 5
    for metric, least in (("psnr", 1.5), ("lpips", 0.05)):
        out = benchmark.compare(scores, "ours_own_look", "released", metric, resamples=100)
        assert out.better and abs(out.estimate.mean) > least


@needs_iconic
def test_the_second_benchmark_has_no_nsc_column_and_comparing_against_it_says_so():
    scores = benchmark.load_scores(ICONIC)
    assert "nsc" not in scores.methods
    with pytest.raises(KeyError, match="no method 'nsc'"):
        benchmark.compare(scores, "ours_own_look", "nsc", "psnr", resamples=10)


@needs_nsc
def test_every_comparison_on_the_real_benchmark_is_finite_and_serialisable():
    scores = benchmark.load_scores(NSC)
    for comparison in benchmark.compare_all(scores, "ours_own_look", resamples=200):
        body = comparison.as_dict()
        json.dumps(body)
        assert math.isfinite(comparison.estimate.mean) and math.isfinite(comparison.estimate.se)
        assert comparison.bootstrap is not None and comparison.bootstrap.clusters == 7
