"""Unit tests of ``timemachine.eval.stats``: paired, cluster-aware statistics.

Covered, one behaviour per test: the clustered standard error against a hand-worked case and
against the estimator the training gates already use; pairing against the unpaired alternative on
data built so the answer is known; the cluster bootstrap resampling clusters rather than targets,
its BCa correction and its fall-backs; the exact binomial sign test against SciPy where SciPy is
installed and against hand-computed values where it is not; Holm's adjustment, including that it
never decreases; leave-one-cluster-out; and the two distribution functions.

Pure NumPy, no model and no GPU: these run anywhere.
"""
import math

import numpy as np
import pytest

from timemachine.eval import stats

scipy_stats = pytest.importorskip.__self__ if False else None      # placeholder, see needs_scipy
try:
    from scipy import stats as _scipy_stats
except ImportError:                                                 # scipy is a dependency, not a given
    _scipy_stats = None
needs_scipy = pytest.mark.skipif(_scipy_stats is None, reason="checks against SciPy, which is absent")


def values(*pairs) -> dict[str, float]:
    """``{"t0": v0, "t1": v1, ...}`` from a list of numbers."""
    return {f"t{i}": float(v) for i, v in enumerate(pairs)}


def clusters(*labels) -> dict[str, str]:
    return {f"t{i}": str(label) for i, label in enumerate(labels)}


# ---------------------------------------------------------------------------
# preparing the inputs
# ---------------------------------------------------------------------------
def test_usable_drops_values_that_are_not_finite_or_have_no_cluster():
    got = stats.usable({"a": 1.0, "b": float("nan"), "c": float("inf"), "d": None, "e": 2.0},
                       {"a": "p", "b": "p", "c": "p", "d": "p"})
    assert got == ["a"]                     # e has no cluster, the rest are not finite


def test_usable_returns_the_targets_in_sorted_order_so_a_seed_means_one_thing():
    out_of_order = {"t9": 1.0, "t1": 2.0, "t5": 3.0}
    assert stats.usable(out_of_order, {k: "p" for k in out_of_order}) == ["t1", "t5", "t9"]


def test_paired_keys_keeps_only_the_targets_both_methods_scored():
    first = {"a": 1.0, "b": 2.0, "c": float("nan")}
    second = {"b": 1.0, "c": 1.0, "d": 1.0}
    assert stats.paired_keys(first, second, {k: "p" for k in "abcd"}) == ["b"]


# ---------------------------------------------------------------------------
# the clustered mean
# ---------------------------------------------------------------------------
def test_one_target_per_cluster_gives_the_ordinary_standard_error():
    # With every target in its own cluster the sandwich reduces to sd/sqrt(n), times G/(G-1) inside
    # the square root, which is the usual small-sample correction.
    x = np.array([1.0, 2.0, 3.0, 6.0])
    estimate = stats.clustered_mean(values(*x), clusters(0, 1, 2, 3))
    ordinary = math.sqrt(len(x) / (len(x) - 1) * ((x - x.mean()) ** 2).sum()) / len(x)
    assert estimate.mean == pytest.approx(3.0)
    assert estimate.se == pytest.approx(ordinary)
    assert (estimate.targets, estimate.clusters) == (4, 4)


def test_perfectly_correlated_targets_in_one_cluster_count_once():
    # Four targets that are two copies of two values: as four independent targets the standard error
    # is halved by the extra pair, clustered it is not, because the copies carry no new information.
    paired = stats.clustered_mean(values(1, 1, 3, 3), clusters("a", "a", "b", "b"))
    alone = stats.clustered_mean(values(1, 3), clusters("a", "b"))
    assert paired.se == pytest.approx(alone.se)
    assert (paired.targets, paired.clusters) == (4, 2)


def test_the_clustered_error_is_larger_when_targets_of_a_cluster_agree():
    agreeing = stats.clustered_mean(values(1, 1, 5, 5), clusters("a", "a", "b", "b"))
    mixed = stats.clustered_mean(values(1, 5, 1, 5), clusters("a", "a", "b", "b"))
    # in the mixed case each cluster's residuals cancel, so the clusters say the mean is well pinned
    assert agreeing.se > mixed.se
    assert mixed.se == pytest.approx(0.0, abs=1e-12)


def test_a_hand_worked_case():
    # x = [2, 4, 9], clusters a, a, b. mean 5; cluster sums of residuals: (2-5)+(4-5) = -4, (9-5) = 4.
    # SE = sqrt(2/1 * (16 + 16)) / 3 = sqrt(64)/3 = 8/3.
    estimate = stats.clustered_mean(values(2, 4, 9), clusters("a", "a", "b"))
    assert estimate.mean == pytest.approx(5.0)
    assert estimate.se == pytest.approx(8 / 3)


def test_a_single_cluster_has_no_standard_error():
    estimate = stats.clustered_mean(values(1, 2, 3), clusters("a", "a", "a"))
    assert estimate.mean == pytest.approx(2.0) and estimate.se is None
    assert estimate.interval() is None and estimate.z_score() is None


def test_no_usable_value_gives_an_empty_estimate():
    estimate = stats.clustered_mean({"a": float("nan")}, {"a": "p"})
    assert estimate == stats.Estimate(None, None, 0, 0)
    assert estimate.interval() is None


def test_the_estimate_reports_its_interval_and_z_score():
    estimate = stats.Estimate(2.0, 0.5, 10, 4)
    low, high = estimate.interval()
    assert (low, high) == pytest.approx((2.0 - 1.959963984540054 * 0.5, 2.0 + 1.959963984540054 * 0.5))
    assert estimate.z_score() == pytest.approx(4.0)
    assert estimate.as_dict()["clusters"] == 4


def test_it_matches_the_estimator_the_training_gates_use():
    # mvgen.evaluation.clustered_mean takes integer unit ids; same arithmetic, so same answer.
    evaluation = pytest.importorskip("timemachine.mvgen.evaluation",
                                     reason="needs MVGenMaster's environment")
    data = {"t0": 1.5, "t1": -0.5, "t2": 4.0, "t3": 2.0, "t4": 0.25}
    labels = {"t0": "a", "t1": "a", "t2": "b", "t3": "c", "t4": "c"}
    numbers = {"a": 0, "b": 1, "c": 2}
    theirs = evaluation.clustered_mean(data, {k: numbers[v] for k, v in labels.items()})
    mine = stats.clustered_mean(data, labels)
    assert mine.mean == pytest.approx(theirs["mean"])
    assert mine.se == pytest.approx(theirs["se"])


# ---------------------------------------------------------------------------
# pairing
# ---------------------------------------------------------------------------
def test_pairing_removes_the_variation_the_two_methods_share():
    # Targets differ hugely; one method is a constant 1.0 better on every one of them. Paired, the
    # difference is exact and its standard error is zero; unpaired, the target spread swamps it.
    hard = {f"t{i}": float(i * 10) for i in range(8)}
    better = {key: value + 1.0 for key, value in hard.items()}
    labels = {f"t{i}": f"p{i}" for i in range(8)}
    paired = stats.paired_difference(better, hard, labels)
    assert paired.mean == pytest.approx(1.0)
    assert paired.se == pytest.approx(0.0, abs=1e-12)
    unpaired_se = math.hypot(stats.clustered_mean(better, labels).se,
                             stats.clustered_mean(hard, labels).se)
    assert unpaired_se > 5.0                            # what an unpaired table would have printed


def test_a_paired_difference_only_uses_targets_both_methods_scored():
    first = {"a": 3.0, "b": 4.0, "c": 5.0}
    second = {"a": 1.0, "b": 1.0}
    labels = {"a": "p", "b": "q", "c": "r"}
    assert stats.paired_difference(first, second, labels).targets == 2
    assert stats.differences(first, second, labels) == {"a": 2.0, "b": 3.0}


def test_a_paired_difference_is_the_negative_of_the_other_direction():
    first, second = values(1, 5, 3), values(2, 2, 2)
    labels = clusters("a", "b", "c")
    there = stats.paired_difference(first, second, labels)
    back = stats.paired_difference(second, first, labels)
    assert there.mean == pytest.approx(-back.mean)
    assert there.se == pytest.approx(back.se)


# ---------------------------------------------------------------------------
# the cluster bootstrap
# ---------------------------------------------------------------------------
def test_the_bootstrap_interval_brackets_the_observed_mean():
    rng = np.random.default_rng(3)
    data = {f"t{i}": float(rng.normal(2.0, 1.0)) for i in range(40)}
    labels = {f"t{i}": f"p{i % 8}" for i in range(40)}
    out = stats.cluster_bootstrap(data, labels, resamples=2000, seed=1)
    assert out.low < out.observed < out.high
    assert out.clusters == 8 and out.resamples == 2000 and out.method == "bca"


def test_the_bootstrap_resamples_clusters_and_not_targets():
    # Two clusters whose values never mix: a resample can only be all-0s, all-10s or a mix of the
    # two whole clusters, so the mean is 0, 5 or 10 and nothing in between.
    data = {**{f"a{i}": 0.0 for i in range(5)}, **{f"b{i}": 10.0 for i in range(5)}}
    labels = {key: key[0] for key in data}
    seen = set()
    for seed in range(12):
        out = stats.cluster_bootstrap(data, labels, resamples=200, seed=seed, method="percentile")
        seen.update({round(out.low, 6), round(out.high, 6)})
    assert seen <= {0.0, 5.0, 10.0}


def test_the_bootstrap_is_reproducible_from_its_seed_and_moves_with_it():
    data = {f"t{i}": float(i % 7) for i in range(30)}
    labels = {f"t{i}": f"p{i % 6}" for i in range(30)}
    first = stats.cluster_bootstrap(data, labels, resamples=500, seed=4)
    again = stats.cluster_bootstrap(data, labels, resamples=500, seed=4)
    other = stats.cluster_bootstrap(data, labels, resamples=500, seed=5)
    assert (first.low, first.high) == (again.low, again.high)
    assert (first.low, first.high) != (other.low, other.high)


def test_the_bootstrap_takes_a_statistic_of_its_own():
    data = {f"t{i}": float(i) for i in range(20)}
    labels = {f"t{i}": f"p{i % 5}" for i in range(20)}
    out = stats.cluster_bootstrap(data, labels, statistic=lambda x: float(np.median(x)),
                                  resamples=400, seed=0)
    assert out.observed == pytest.approx(9.5)


def test_a_statistic_with_no_spread_gives_a_degenerate_interval_rather_than_an_error():
    data = {f"t{i}": 3.0 for i in range(6)}
    labels = {f"t{i}": f"p{i}" for i in range(6)}
    out = stats.cluster_bootstrap(data, labels, resamples=200, seed=0)
    assert out.low == pytest.approx(3.0) and out.high == pytest.approx(3.0)
    assert out.method == "percentile"           # the BCa correction is not defined here


def test_the_bca_and_percentile_intervals_agree_on_symmetric_data_and_differ_on_skewed_data():
    rng = np.random.default_rng(11)
    labels = {f"t{i}": f"p{i}" for i in range(30)}
    symmetric = {f"t{i}": float(rng.normal()) for i in range(30)}
    bca = stats.cluster_bootstrap(symmetric, labels, resamples=4000, seed=2, method="bca")
    pct = stats.cluster_bootstrap(symmetric, labels, resamples=4000, seed=2, method="percentile")
    assert bca.low == pytest.approx(pct.low, abs=0.2) and bca.high == pytest.approx(pct.high, abs=0.2)
    skewed = {f"t{i}": float(rng.exponential(1.0) ** 2) for i in range(30)}
    bca_s = stats.cluster_bootstrap(skewed, labels, resamples=4000, seed=2, method="bca")
    pct_s = stats.cluster_bootstrap(skewed, labels, resamples=4000, seed=2, method="percentile")
    assert (bca_s.low, bca_s.high) != (pct_s.low, pct_s.high)


def test_fewer_than_two_clusters_gives_no_bootstrap():
    assert stats.cluster_bootstrap(values(1, 2, 3), clusters("a", "a", "a")) is None
    assert stats.cluster_bootstrap({}, {}) is None


@pytest.mark.parametrize("kwargs, message", [
    ({"method": "jackknife"}, 'method must be'),
    ({"alpha": 0.0}, "alpha must be"),
    ({"alpha": 1.5}, "alpha must be"),
    ({"resamples": 1}, "resamples must be"),
])
def test_bad_bootstrap_settings_are_refused(kwargs, message):
    with pytest.raises(ValueError, match=message):
        stats.cluster_bootstrap(values(1, 2), clusters("a", "b"), **kwargs)


def test_a_wider_alpha_gives_a_narrower_interval():
    rng = np.random.default_rng(5)
    data = {f"t{i}": float(rng.normal()) for i in range(24)}
    labels = {f"t{i}": f"p{i % 6}" for i in range(24)}
    wide = stats.cluster_bootstrap(data, labels, alpha=0.05, resamples=3000, seed=0)
    narrow = stats.cluster_bootstrap(data, labels, alpha=0.5, resamples=3000, seed=0)
    assert (narrow.high - narrow.low) < (wide.high - wide.low)


def test_the_bootstrap_records_where_the_observed_value_sits_in_its_own_distribution():
    rng = np.random.default_rng(7)
    data = {f"t{i}": float(rng.normal()) for i in range(20)}
    labels = {f"t{i}": f"p{i % 5}" for i in range(20)}
    out = stats.cluster_bootstrap(data, labels, resamples=2000, seed=0)
    assert 0.2 < out.below < 0.8                # a mean sits near the middle of its own resamples


# ---------------------------------------------------------------------------
# the sign test
# ---------------------------------------------------------------------------
def test_the_sign_test_counts_wins_losses_and_ties():
    out = stats.sign_test([1.0, 2.0, -1.0, 0.0, 0.0, 3.0])
    assert (out.wins, out.losses, out.ties, out.decided) == (3, 1, 2, 4)


def test_the_sign_test_accepts_a_mapping_as_well_as_a_sequence():
    assert stats.sign_test({"a": 1.0, "b": -1.0}).decided == 2


def test_ties_are_excluded_rather_than_split():
    # 3 wins, 0 losses and 20 ties is the evidence of 3 coin flips, not of 23.
    assert stats.sign_test([1.0] * 3 + [0.0] * 20).p_value == pytest.approx(0.25)


def test_non_finite_differences_are_dropped():
    # A NaN or an infinity is a target that was not scored, not a win: both go.
    out = stats.sign_test([1.0, float("nan"), -1.0, float("inf")])
    assert (out.wins, out.losses, out.ties, out.decided) == (1, 1, 0, 2)


@pytest.mark.parametrize("wins, total, expected", [
    (5, 5, 2 / 32), (0, 5, 2 / 32), (3, 6, 1.0), (1, 1, 1.0), (0, 0, 1.0),
])
def test_hand_computed_binomial_p_values(wins, total, expected):
    assert stats.binomial_two_sided_p(wins, total) == pytest.approx(expected)


@needs_scipy
@pytest.mark.parametrize("wins, total", [(56, 57), (49, 57), (37, 57), (28, 57), (0, 9), (4, 11)])
def test_the_binomial_matches_scipy(wins, total):
    assert stats.binomial_two_sided_p(wins, total) == pytest.approx(
        _scipy_stats.binomtest(wins, total).pvalue, rel=1e-12)


def test_an_impossible_binomial_outcome_is_refused():
    with pytest.raises(ValueError, match="not a binomial outcome"):
        stats.binomial_two_sided_p(6, 5)


def test_a_lopsided_split_is_far_more_decisive_than_a_bare_majority():
    assert stats.binomial_two_sided_p(56, 57) < 1e-12
    assert stats.binomial_two_sided_p(37, 57) > 0.01


# ---------------------------------------------------------------------------
# several questions at once
# ---------------------------------------------------------------------------
def test_holm_multiplies_the_smallest_p_value_by_the_number_of_tests():
    adjusted = stats.holm({"a": 0.01, "b": 0.02, "c": 0.03})
    assert adjusted["a"] == pytest.approx(0.03)         # 0.01 * 3
    assert adjusted["b"] == pytest.approx(0.04)         # 0.02 * 2
    # 0.03 * 1 = 0.03 on its own, but Holm never reports a larger p-value as smaller, so it is held
    # at b's 0.04.
    assert adjusted["c"] == pytest.approx(0.04)


def test_holm_never_lets_a_larger_p_value_come_out_smaller():
    adjusted = stats.holm({"a": 0.04, "b": 0.041, "c": 0.9})
    ordered = [adjusted[name] for name in sorted(adjusted, key=lambda n: {"a": 0.04, "b": 0.041, "c": 0.9}[n])]
    assert ordered == sorted(ordered)


def test_holm_caps_at_one_and_keeps_the_input_order():
    adjusted = stats.holm({"z": 0.5, "y": 0.6, "x": 0.7})
    assert list(adjusted) == ["z", "y", "x"]
    assert all(value == pytest.approx(1.0) for value in adjusted.values())


def test_holm_of_a_single_test_changes_nothing():
    assert stats.holm({"only": 0.013}) == {"only": pytest.approx(0.013)}


def test_holm_of_nothing_is_nothing():
    assert stats.holm({}) == {}


# ---------------------------------------------------------------------------
# leave one cluster out
# ---------------------------------------------------------------------------
def test_leave_one_out_drops_each_cluster_in_turn():
    data = values(1, 1, 10, 10, 1, 1)
    labels = clusters("a", "a", "b", "b", "c", "c")
    loo = stats.leave_one_cluster_out(data, labels)
    assert set(loo.without) == {"a", "b", "c"}
    assert loo.without["b"] == pytest.approx(1.0)       # without the outlier cluster
    assert loo.without["a"] == pytest.approx(5.5)


def test_leave_one_out_names_the_cluster_that_moves_the_result_most():
    data = values(0, 0, 0, 20)
    labels = clusters("a", "b", "c", "d")
    assert stats.leave_one_cluster_out(data, labels).most_influential() == "d"


def test_leave_one_out_reports_the_range_it_produces():
    loo = stats.leave_one_cluster_out(values(1, 5, 9), clusters("a", "b", "c"))
    assert loo.low == pytest.approx(3.0) and loo.high == pytest.approx(7.0)


def test_leave_one_out_of_a_single_cluster_is_empty():
    loo = stats.leave_one_cluster_out(values(1, 2), clusters("a", "a"))
    assert loo.without == {} and loo.low is None and loo.most_influential() is None
    assert loo.as_dict()["without"] == {}


# ---------------------------------------------------------------------------
# the distribution functions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("z, expected", [(0.0, 0.5), (1.959963984540054, 0.975),
                                         (-1.959963984540054, 0.025), (1.0, 0.8413447460685429)])
def test_the_normal_cdf(z, expected):
    assert stats.normal_cdf(z) == pytest.approx(expected, abs=1e-15)


def test_the_quantile_inverts_the_cdf():
    for p in (0.001, 0.01, 0.025, 0.1, 0.5, 0.9, 0.975, 0.99, 0.999):
        assert stats.normal_cdf(stats.normal_quantile(p)) == pytest.approx(p, abs=1e-14)


@needs_scipy
def test_the_quantile_matches_scipy_where_a_bootstrap_evaluates_it():
    # Full double precision through the middle; in the far tails the refinement is limited by the
    # cancellation in erf itself (see the docstring), which is still far finer than any quantile
    # read off a finite set of resamples.
    for p in (0.001, 0.02424, 0.02425, 0.025, 0.1, 0.5, 0.975, 0.999):
        assert stats.normal_quantile(p) == pytest.approx(_scipy_stats.norm.ppf(p), abs=1e-13)
    for p in (1e-8, 1e-6, 1 - 1e-6):
        assert stats.normal_quantile(p) == pytest.approx(_scipy_stats.norm.ppf(p), abs=1e-9)


def test_the_quantile_is_infinite_at_the_ends_rather_than_raising():
    assert stats.normal_quantile(0.0) == -math.inf
    assert stats.normal_quantile(1.0) == math.inf


@pytest.mark.parametrize("p", [-0.1, 1.1, float("nan")])
def test_a_quantile_outside_zero_to_one_is_refused(p):
    with pytest.raises(ValueError, match="probability"):
        stats.normal_quantile(p)
