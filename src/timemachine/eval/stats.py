"""Paired, cluster-aware statistics for comparing two methods on the same targets.

Our benchmarks score several methods on **the same** held-out targets, and those targets are not
independent of one another: the 57 targets of the NSC benchmark come from 12 view sets on 7 places,
and five targets of one set share a place, a camera path, the same three input photographs and often
one photographer and one afternoon. ``scripts/mvgen/benchmark_score.py`` reports each method's mean
with ``sd / sqrt(n)`` over targets, which is the right thing to print for one method but the wrong
thing to compare two methods with, for two separate reasons:

* **It is unpaired.** Comparing ``14.17 +- 0.28`` with ``13.44 +- 0.21`` throws away the fact that
  both numbers were measured on the same 57 targets. The targets differ enormously among themselves
  (a clean modern facade against a scratched 1890 print), and that variance is common to both
  methods, so it cancels in the difference. Pairing is the single biggest gain in power here.
* **It counts correlated targets as independent.** ``sd / sqrt(n)`` over 57 targets assumes 57
  independent observations when the design has 7 places. On our data this understates the standard
  error of a difference by about 60% (PSNR, ours against NSC: 0.226 pooling targets, 0.367 clustering
  by place).

The two corrections pull in opposite directions, which is exactly why both must be applied: pairing
alone would overstate a result, clustering alone would understate it. This module does both, and the
functions here are deliberately small and independent of what is being measured, so that the same
machinery serves PSNR, SSIM, LPIPS and anything added later.

What is here:

* :func:`clustered_mean` and :func:`paired_difference` -- a mean and its cluster-robust standard
  error. This is the same estimator ``timemachine.mvgen.evaluation.clustered_mean`` uses for the
  training gates, restated here on string cluster labels so the benchmark code need not invent
  integer unit ids; :func:`clustered_mean` is checked against it in the tests.
* :func:`cluster_bootstrap` -- resampling whole clusters, with percentile and BCa intervals. With
  5 or 7 clusters the normal approximation behind ``mean +- 1.96 SE`` is doing real work, and the
  bootstrap says how much that assumption matters. It resamples clusters, never targets, because
  targets within a cluster are the correlated ones.
* :func:`sign_test` -- how many targets each method wins, with an exact two-sided binomial p-value.
  A mean difference can be carried by one target; "wins on 56 of 57" cannot. It is also the only
  statement here that survives a metric being on an arbitrary scale.
* :func:`holm` -- Holm-Bonferroni adjustment, because a benchmark table asks several questions at
  once and the honest report says so.
* :func:`leave_one_cluster_out` -- the difference recomputed with each place dropped in turn, which
  answers "is this one landmark?" directly rather than by assumption.

Everything takes plain mappings from target id to value, so a caller can feed per-target scores from
any JSON without adapting its shape. Non-finite values are dropped, and a target missing from either
method is dropped from the pair: the functions report how many targets and clusters they actually
used, and callers print it.

No SciPy: the normal CDF comes from :func:`math.erf` and the binomial tail is summed exactly with
:func:`math.comb`, both to full double precision (the tests check them against SciPy where it is
installed). The only dependency is NumPy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

# How many bootstrap resamples by default. 10,000 puts the Monte-Carlo error of a 95% endpoint well
# under the width of the interval itself at our cluster counts, and costs milliseconds.
RESAMPLES = 10_000
# The default two-sided level. 0.05 everywhere; a caller that wants another one passes alpha.
ALPHA = 0.05


@dataclass(frozen=True)
class Estimate:
    """A mean and its cluster-robust standard error, with what went into it.

    ``se`` is None when fewer than two clusters contributed, because a standard error over one
    cluster is not defined; ``mean`` is None when nothing did. ``targets`` counts the values used
    and ``clusters`` the distinct clusters they fell into, so a reader can see at a glance whether a
    standard error rests on 7 places or on 57 targets pretending to be independent.
    """

    mean: float | None
    se: float | None
    targets: int
    clusters: int

    def interval(self, z: float = 1.959963984540054) -> tuple[float, float] | None:
        """The normal interval ``mean +- z * se``, or None without a standard error."""
        if self.mean is None or self.se is None:
            return None
        return (self.mean - z * self.se, self.mean + z * self.se)

    def z_score(self) -> float | None:
        """``mean / se``: how many standard errors the estimate sits from zero."""
        if self.mean is None or not self.se:
            return None
        return self.mean / self.se

    def as_dict(self) -> dict:
        return {"mean": self.mean, "se": self.se, "targets": self.targets, "clusters": self.clusters}


@dataclass(frozen=True)
class Bootstrap:
    """A bootstrap interval and what produced it."""

    observed: float
    low: float
    high: float
    alpha: float
    resamples: int
    method: str                     # "bca" or "percentile"
    clusters: int
    # The share of resamples at or below the observed value, before any correction. Far from 0.5 it
    # says the resampling distribution is skewed, which is when BCa and percentile part company.
    below: float = 0.0

    def as_dict(self) -> dict:
        return {"observed": self.observed, "low": self.low, "high": self.high, "alpha": self.alpha,
                "resamples": self.resamples, "method": self.method, "clusters": self.clusters,
                "below": self.below}


@dataclass(frozen=True)
class SignTest:
    """How many targets each side wins, and the exact two-sided binomial p-value of that split.

    ``wins`` counts targets where the difference is positive, ``losses`` where it is negative, and
    ``ties`` where it is exactly zero. Ties are excluded from the test, as in the usual sign test.
    """

    wins: int
    losses: int
    ties: int
    p_value: float

    @property
    def decided(self) -> int:
        return self.wins + self.losses

    def as_dict(self) -> dict:
        return {"wins": self.wins, "losses": self.losses, "ties": self.ties, "p_value": self.p_value,
                "decided": self.decided}


@dataclass(frozen=True)
class LeaveOneOut:
    """The statistic recomputed with each cluster dropped in turn, and the range that produces."""

    without: dict[str, float] = field(default_factory=dict)

    @property
    def low(self) -> float | None:
        return min(self.without.values()) if self.without else None

    @property
    def high(self) -> float | None:
        return max(self.without.values()) if self.without else None

    def most_influential(self) -> str | None:
        """The cluster whose removal moves the statistic furthest from the all-clusters value."""
        if len(self.without) < 2:
            return None
        middle = float(np.mean(list(self.without.values())))
        return max(self.without, key=lambda name: abs(self.without[name] - middle))

    def as_dict(self) -> dict:
        return {"without": dict(self.without), "low": self.low, "high": self.high,
                "most_influential": self.most_influential()}


# ---------------------------------------------------------------------------
# preparing the inputs
# ---------------------------------------------------------------------------
def usable(values: Mapping[str, float], clusters: Mapping[str, str]) -> list[str]:
    """The target ids with a finite value and a cluster, in sorted order.

    Sorted, not in insertion order, so that two runs over the same data draw the same bootstrap
    resamples from the same seed whatever order the JSON happened to be written in.
    """
    return sorted(key for key, value in values.items()
                  if key in clusters and value is not None and np.isfinite(value))


def paired_keys(first: Mapping[str, float], second: Mapping[str, float],
                clusters: Mapping[str, str]) -> list[str]:
    """The target ids both methods scored finitely and that have a cluster."""
    usable_second = set(usable(second, clusters))
    return [key for key in usable(first, clusters) if key in usable_second]


def _arrays(values: Mapping[str, float], clusters: Mapping[str, str],
            keys: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    keys = usable(values, clusters) if keys is None else list(keys)
    x = np.array([float(values[key]) for key in keys], dtype=np.float64)
    labels = np.array([clusters[key] for key in keys], dtype=object)
    return x, labels


# ---------------------------------------------------------------------------
# the mean and its cluster-robust standard error
# ---------------------------------------------------------------------------
def _clustered_se(x: np.ndarray, labels: np.ndarray) -> float | None:
    """``SE^2 = G / (G - 1) * sum_g (sum_{t in g} (x_t - mean))^2 / n^2``.

    The sandwich estimator for the mean, clustered by ``labels``: the residuals are summed **within**
    a cluster before being squared, so two targets of one place that are both above the mean count
    once rather than twice. With one target per cluster it reduces to the ordinary standard error
    (times the finite-sample factor ``G / (G - 1)``). None for fewer than two clusters.
    """
    n = len(x)
    if n == 0:
        return None
    mean = x.mean()
    names = np.unique(labels)
    if len(names) < 2:
        return None
    sums = np.array([(x[labels == name] - mean).sum() for name in names])
    return float(np.sqrt(len(names) / (len(names) - 1) * (sums ** 2).sum()) / n)


def clustered_mean(values: Mapping[str, float], clusters: Mapping[str, str]) -> Estimate:
    """The mean of per-target values with a standard error clustered by ``clusters``."""
    keys = usable(values, clusters)
    if not keys:
        return Estimate(None, None, 0, 0)
    x, labels = _arrays(values, clusters, keys)
    return Estimate(float(x.mean()), _clustered_se(x, labels), len(keys), len(np.unique(labels)))


def paired_difference(first: Mapping[str, float], second: Mapping[str, float],
                      clusters: Mapping[str, str]) -> Estimate:
    """:func:`clustered_mean` of ``first - second`` over the targets both methods scored.

    This is the estimate a benchmark table should carry for "A against B": the per-target difference
    removes the variation between targets that both methods face, and the clustered standard error
    keeps the places from being counted as more evidence than they are.
    """
    keys = paired_keys(first, second, clusters)
    return clustered_mean({key: float(first[key]) - float(second[key]) for key in keys}, clusters)


def differences(first: Mapping[str, float], second: Mapping[str, float],
                clusters: Mapping[str, str]) -> dict[str, float]:
    """``first - second`` per target, over the targets both scored (the input to the other tests)."""
    return {key: float(first[key]) - float(second[key])
            for key in paired_keys(first, second, clusters)}


# ---------------------------------------------------------------------------
# the cluster bootstrap
# ---------------------------------------------------------------------------
def _cluster_index(labels: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    names = np.unique(labels)
    return names, [np.flatnonzero(labels == name) for name in names]


def cluster_bootstrap(values: Mapping[str, float], clusters: Mapping[str, str],
                      statistic: Callable[[np.ndarray], float] | None = None,
                      resamples: int = RESAMPLES, alpha: float = ALPHA, seed: int = 0,
                      method: str = "bca") -> Bootstrap | None:
    """Resample whole clusters with replacement and return an interval for ``statistic``.

    ``statistic`` takes the resampled values as one array and returns a number; it defaults to the
    mean. Whole clusters are drawn, with every target of a drawn cluster taken together, because the
    correlation we are protecting against lives inside a cluster: resampling targets would quietly
    assume the independence this module exists to avoid. A resample's size therefore varies with
    which clusters it drew, which is correct and is why the statistic is given the values rather
    than a fixed-length array.

    ``method`` is ``"bca"`` (bias-corrected and accelerated; falls back to the percentile interval
    when the acceleration cannot be computed, which happens when every jackknife value is equal) or
    ``"percentile"``. BCa matters here: with 5 to 7 clusters the resampling distribution of a mean
    is visibly skewed, and the percentile interval inherits that skew without correcting for it.

    None when fewer than two clusters have a usable value.
    """
    if method not in ("bca", "percentile"):
        raise ValueError(f'method must be "bca" or "percentile", got {method!r}')
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if resamples < 2:
        raise ValueError(f"resamples must be at least 2, got {resamples}")
    statistic = _mean_statistic if statistic is None else statistic
    keys = usable(values, clusters)
    x, labels = _arrays(values, clusters, keys)
    names, groups = _cluster_index(labels)
    if len(names) < 2:
        return None

    observed = float(statistic(x))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(groups), size=(resamples, len(groups)))
    replicates = np.empty(resamples, dtype=np.float64)
    for i in range(resamples):
        drawn = np.concatenate([groups[j] for j in picks[i]])
        replicates[i] = statistic(x[drawn])
    finite = replicates[np.isfinite(replicates)]
    if len(finite) < 2:
        return None

    below = float((finite <= observed).mean())
    if method == "bca":
        jackknife = np.array([statistic(x[np.concatenate([g for k, g in enumerate(groups) if k != j])])
                              for j in range(len(groups))], dtype=np.float64)
        low, high, used = _bca_endpoints(observed, finite, jackknife, alpha)
    else:
        low, high = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
        used = "percentile"
    return Bootstrap(observed, float(low), float(high), alpha, len(finite), used, len(names), below)


def _mean_statistic(x: np.ndarray) -> float:
    return float(x.mean()) if len(x) else float("nan")


def _bca_endpoints(observed: float, replicates: np.ndarray, jackknife: np.ndarray,
                   alpha: float) -> tuple[float, float, str]:
    """The BCa endpoints, or the percentile ones when the correction is not defined.

    ``z0`` corrects for the median bias of the resampling distribution and ``a`` for how fast the
    statistic's variance changes with the data, estimated from the leave-one-cluster-out values. If
    every jackknife value is identical the acceleration is 0/0, and if the observed value falls
    outside the whole resampling distribution ``z0`` is infinite: in both cases the percentile
    interval is returned and the caller is told which it got.
    """
    share = float((replicates < observed).mean() + 0.5 * (replicates == observed).mean())
    if not 0 < share < 1:
        low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2])
        return float(low), float(high), "percentile"
    z0 = normal_quantile(share)
    centred = jackknife.mean() - jackknife
    bottom = 6.0 * float((centred ** 2).sum()) ** 1.5
    if bottom == 0:                     # every jackknife value equal: the acceleration is 0/0
        low, high = np.quantile(replicates, [alpha / 2, 1 - alpha / 2])
        return float(low), float(high), "percentile"
    accel = float((centred ** 3).sum()) / bottom
    out = []
    for tail in (alpha / 2, 1 - alpha / 2):
        z = z0 + normal_quantile(tail)
        adjusted = z0 + z / (1 - accel * z)
        out.append(float(np.quantile(replicates, min(max(normal_cdf(adjusted), 0.0), 1.0))))
    low, high = sorted(out)
    return low, high, "bca"


# ---------------------------------------------------------------------------
# the sign test
# ---------------------------------------------------------------------------
def sign_test(diff: Mapping[str, float] | Iterable[float]) -> SignTest:
    """How many targets are positive, negative and exactly zero, with an exact binomial p-value.

    The two-sided p-value is the exact probability, under "each decided target is a coin flip", of a
    split at least as lopsided as the one observed. Exact rather than normal, because at 57 targets
    and a 56-1 split the normal approximation is useless in the tail that matters.
    """
    seq = list(diff.values()) if isinstance(diff, Mapping) else list(diff)
    values = [float(v) for v in seq if v is not None and np.isfinite(v)]
    wins = sum(1 for v in values if v > 0)
    losses = sum(1 for v in values if v < 0)
    ties = len(values) - wins - losses
    return SignTest(wins, losses, ties, binomial_two_sided_p(wins, wins + losses))


def binomial_two_sided_p(successes: int, trials: int, p: float = 0.5) -> float:
    """The exact two-sided binomial p-value, by summing every outcome no more likely than the one seen.

    The usual "method of small p-values": add the probability of every count whose probability is at
    most that of ``successes`` (within a relative tolerance, so that a count exactly as likely by
    symmetry is not dropped by a last-bit difference). ``trials = 0`` gives 1.0: nothing was decided,
    so nothing is evidence.
    """
    if trials < 0 or not 0 <= successes <= max(trials, 0):
        raise ValueError(f"{successes} successes in {trials} trials is not a binomial outcome")
    if trials == 0:
        return 1.0
    weights = [math.comb(trials, k) * p ** k * (1 - p) ** (trials - k) for k in range(trials + 1)]
    seen = weights[successes]
    total = sum(w for w in weights if w <= seen * (1 + 1e-12))
    return float(min(total, 1.0))


# ---------------------------------------------------------------------------
# several questions at once
# ---------------------------------------------------------------------------
def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values, keeping each at least as large as the one before it.

    A benchmark table asks one question per metric per pair of methods, and a reader who scans it for
    the smallest number is running every one of those tests at once. Holm controls the chance of any
    false claim among them, is uniformly stronger than Bonferroni, and needs no independence
    assumption, which matters because PSNR, SSIM and LPIPS on the same renders are far from
    independent.
    """
    if not p_values:
        return {}
    order = sorted(p_values, key=lambda name: p_values[name])
    count, running, out = len(order), 0.0, {}
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (count - rank) * float(p_values[name])))
        out[name] = running
    return {name: out[name] for name in p_values}


def leave_one_cluster_out(values: Mapping[str, float], clusters: Mapping[str, str],
                          statistic: Callable[[np.ndarray], float] | None = None) -> LeaveOneOut:
    """``statistic`` recomputed with each cluster left out in turn, keyed by the cluster dropped.

    The direct answer to "is this result one landmark?". A difference that changes sign when one
    place is dropped is a claim about that place; one that moves within its own standard error is
    a claim about the benchmark.
    """
    statistic = _mean_statistic if statistic is None else statistic
    keys = usable(values, clusters)
    x, labels = _arrays(values, clusters, keys)
    names, groups = _cluster_index(labels)
    if len(names) < 2:
        return LeaveOneOut({})
    out = {}
    for j, name in enumerate(names):
        rest = np.concatenate([g for k, g in enumerate(groups) if k != j])
        out[str(name)] = float(statistic(x[rest]))
    return LeaveOneOut(out)


# ---------------------------------------------------------------------------
# the two distribution functions, so that SciPy is not a dependency of a table
# ---------------------------------------------------------------------------
def normal_cdf(z: float) -> float:
    """The standard normal CDF, from :func:`math.erf` (full double precision)."""
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def normal_quantile(p: float) -> float:
    """The standard normal quantile: Acklam's rational approximation, refined by one Halley step.

    The approximation is good to about 1e-9 on its own; the Halley step on ``normal_cdf`` takes it to
    the limit of double precision for ``p`` between 1e-8 and 1 - 1e-8, which covers every point BCa
    evaluates at any sane ``alpha``. Further into the tails the refinement is limited by the
    cancellation in ``erf`` itself and the error settles around 1e-8 absolute, which is still far
    below the resolution of a quantile taken from a finite set of resamples. ``p`` of 0 or 1 gives
    -inf or +inf rather than raising, so a caller can clamp.
    """
    p = float(p)
    if not 0.0 <= p <= 1.0 or math.isnan(p):
        raise ValueError(f"a probability must be in [0, 1], got {p}")
    if p == 0.0:
        return -math.inf
    if p == 1.0:
        return math.inf
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    low, high = 0.02425, 1 - 0.02425
    if p < low:
        q = math.sqrt(-2 * math.log(p))
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    elif p <= high:
        q, r = p - 0.5, (p - 0.5) ** 2
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    else:
        q = math.sqrt(-2 * math.log(1 - p))
        x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    error = normal_cdf(x) - p                       # one Halley step on the CDF
    density = math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    if density > 0:
        step = error / density
        x -= step / (1 + x * step / 2)
    return x
