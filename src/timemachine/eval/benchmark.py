"""Reading a benchmark's per-target scores and comparing methods on them properly.

``scripts/mvgen/benchmark_score.py`` renders every method on every view set and writes one JSON per
scored region (``scores_right.json``, ``scores_full.json``, ``scores_left.json``), holding for each
method the pooled means, the per-set means and -- the part this module uses -- a score for **every
target**, keyed ``<scene>_model<N>[_vK]/<set>|<index>``. Those per-target numbers are the whole
evidence of the benchmark, and until now nothing read them: the tables in ``results/README.md`` and
``paper/figures/build_figures.py`` take the pooled mean of each method and set it beside the pooled
mean of another, which is neither paired nor aware that five targets of one place are not five
independent observations (``timemachine.eval.stats`` says why both matter).

This module turns those files into comparisons that are:

* **paired** -- every statistic is computed on per-target differences over the targets both methods
  scored, so the variation between targets, which is large and common to both, cancels;
* **clustered** -- standard errors and bootstrap resamples treat a *place* (or a view set, if asked)
  as the independent unit, not a target;
* **reported whole** -- each comparison carries the paired mean, its clustered standard error, a BCa
  cluster-bootstrap interval, the win/loss split with an exact sign test, a Holm-adjusted p-value
  over the whole table, and the difference recomputed with each place dropped in turn.

It is deliberately ignorant of how the renders were made: it reads a scores file and a sets file and
nothing else, so it runs on a laptop in under a second and needs neither a GPU nor the model.

**Cluster levels.** A target id carries its own grouping, so no extra bookkeeping is needed:

    25512_model0_v2/mod-aft/1|3
    \\_______________/ \\______/ \\_ target index within the set
            |              |
            |              +------ the view set: one choice of 3 inputs and 5 targets
            +---------------------- the reconstruction; the leading digits are the MegaScenes scene

``place`` is the default and the most conservative: all 12 NSC view sets fall into 7 places, and two
sets of one place share the landmark, often the photographer and sometimes the same afternoon.
``set`` is available for comparison, and ``target`` reproduces the unclustered standard error the
old table printed, which is useful only to show how much it understates.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from timemachine.eval import stats

# The three measures every benchmark file carries, with how to print them and which way is better.
# LPIPS is the only one where lower is better, which every table and every verdict has to respect.
METRICS: tuple[tuple[str, str, bool, str], ...] = (
    ("psnr", "PSNR (dB)", True, "{:.2f}"),
    ("ssim", "SSIM", True, "{:.3f}"),
    ("lpips", "LPIPS", False, "{:.3f}"),
)
METRIC_NAMES = tuple(name for name, _, _, _ in METRICS)
# What the methods are called in the score files, and how to print them. A file need not hold all of
# them: the iconic benchmark has no NSC column, since NSC cannot be fitted to those places.
METHOD_LABELS = {
    "released": "Released MVGenMaster (no date)",
    "ours": "Ours, inputs' appearance",
    "ours_own_look": "Ours, target's appearance",
    "nsc": "NSC, per-target embedding",
}
CLUSTER_LEVELS = ("place", "set", "target")
# "<scene>_model<N>" or "<scene>_model<N>_v2", then the set's own name after the first slash.
_SET_ID = re.compile(r"^(?P<recon>[^/]+)/(?P<rest>.+)$")
_SCENE_ID = re.compile(r"^(?P<scene>\d+)_")


def metric_label(metric: str) -> str:
    for name, label, _, _ in METRICS:
        if name == metric:
            return label
    return metric


def higher_is_better(metric: str) -> bool:
    for name, _, higher, _ in METRICS:
        if name == metric:
            return higher
    raise KeyError(f"unknown metric {metric!r}; known: {', '.join(METRIC_NAMES)}")


def format_value(metric: str, value: float) -> str:
    for name, _, _, fmt in METRICS:
        if name == metric:
            return fmt.format(value)
    return f"{value:.3f}"


# ---------------------------------------------------------------------------
# target ids
# ---------------------------------------------------------------------------
def set_of(target: str) -> str:
    """The view set a target belongs to: everything before the ``|``."""
    return target.split("|", 1)[0]


def place_of(target: str) -> str:
    """The place a target belongs to: the MegaScenes scene id at the head of its reconstruction.

    ``25512_model0_v2/mod-aft/1|3`` and ``25512_model0_v2/aft-mod/1|0`` are both place ``25512``:
    two view sets of Notre-Dame, in opposite directions in time, are one landmark and must not count
    as two independent pieces of evidence. A reconstruction whose name does not start with digits
    (nothing in the committed benchmarks, but a hand-made set could) falls back to the whole
    reconstruction name, which is still a safer cluster than the view set.
    """
    match = _SET_ID.match(set_of(target))
    recon = match.group("recon") if match else set_of(target)
    scene = _SCENE_ID.match(recon)
    return scene.group("scene") if scene else recon


def clusters_for(targets: Iterable[str], level: str = "place") -> dict[str, str]:
    """A cluster label per target at ``level`` (one of :data:`CLUSTER_LEVELS`)."""
    if level not in CLUSTER_LEVELS:
        raise ValueError(f"level must be one of {CLUSTER_LEVELS}, got {level!r}")
    pick = {"place": place_of, "set": set_of, "target": lambda t: t}[level]
    return {target: pick(target) for target in targets}


# ---------------------------------------------------------------------------
# the scores file
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scores:
    """One benchmark's per-target scores: ``per_target[method][target][metric]``."""

    per_target: dict[str, dict[str, dict[str, float]]]
    pooled: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    path: Path | None = None
    region: str = "right"

    @property
    def methods(self) -> list[str]:
        return sorted(self.per_target)

    def targets(self, method: str | None = None) -> list[str]:
        """The targets a method scored, or those every method scored."""
        if method is not None:
            return sorted(self.per_target[method])
        common: set[str] | None = None
        for scores in self.per_target.values():
            common = set(scores) if common is None else common & set(scores)
        return sorted(common or ())

    def values(self, method: str, metric: str) -> dict[str, float]:
        """``{target: value}`` for one method and metric, skipping targets that have no such score."""
        if method not in self.per_target:
            raise KeyError(f"no method {method!r} in {self.path or 'these scores'}; "
                           f"have: {', '.join(self.methods)}")
        out = {}
        for target, scores in self.per_target[method].items():
            if metric in scores and scores[metric] is not None:
                out[target] = float(scores[metric])
        if not out:
            raise KeyError(f"no {metric!r} scores for {method!r}; "
                           f"metrics present: {', '.join(sorted(next(iter(self.per_target[method].values()))))}")
        return out

    def shape(self, level: str = "place") -> dict[str, int]:
        """How many targets, sets and places the benchmark has in common across its methods."""
        targets = self.targets()
        return {"targets": len(targets), "sets": len({set_of(t) for t in targets}),
                "places": len({place_of(t) for t in targets}),
                "clusters": len(set(clusters_for(targets, level).values()))}


def load_scores(path: str | Path) -> Scores:
    """Read a ``scores_<region>.json`` written by ``scripts/mvgen/benchmark_score.py``.

    The file's shape is ``{method: {"all": ..., "per_set": ..., "per_target": {id: {metric: value}}}}``.
    A method without ``per_target`` is skipped with no complaint: older files predate it, and a
    comparison that silently used pooled means instead would be exactly the mistake this module
    exists to avoid.
    """
    path = Path(path)
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path} does not hold a benchmark's scores (expected an object at the top)")
    per_target, pooled = {}, {}
    for method, part in raw.items():
        if not isinstance(part, dict) or "per_target" not in part:
            continue
        per_target[method] = {target: dict(scores) for target, scores in part["per_target"].items()}
        if isinstance(part.get("all"), dict):
            pooled[method] = {metric: tuple(value) for metric, value in part["all"].items()
                              if isinstance(value, (list, tuple)) and len(value) == 2}
    if not per_target:
        raise ValueError(f"{path} holds no per-target scores: re-run benchmark_score.py to write them")
    region = path.stem.replace("scores_", "") or "right"
    return Scores(per_target, pooled, path, region)


# ---------------------------------------------------------------------------
# one comparison
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Comparison:
    """Everything worth saying about "method A against method B on one metric"."""

    metric: str
    this: str
    other: str
    level: str
    # The paired difference, oriented so that positive always means "this is better", whichever way
    # the metric runs. ``raw`` keeps the unoriented difference for anyone checking against the file.
    estimate: stats.Estimate
    raw: stats.Estimate
    bootstrap: stats.Bootstrap | None
    signs: stats.SignTest
    leave_one_out: stats.LeaveOneOut
    p_value: float
    p_adjusted: float | None = None

    @property
    def better(self) -> bool | None:
        """Whether ``this`` beats ``other`` on this metric, by the paired mean."""
        return None if self.estimate.mean is None else self.estimate.mean > 0

    @property
    def significant(self) -> bool:
        """Whether the Holm-adjusted sign test rejects at 0.05 and the interval excludes zero."""
        p = self.p_value if self.p_adjusted is None else self.p_adjusted
        interval = self.bootstrap
        excludes = interval is not None and (interval.low > 0 or interval.high < 0)
        return p < stats.ALPHA and excludes

    def improvement(self) -> str:
        """``+0.73`` or ``-0.23``, in the metric's own units and sign, as the scores file has them."""
        if self.raw.mean is None:
            return "-"
        return ("+" if self.raw.mean >= 0 else "") + format_value(self.metric, self.raw.mean)

    def raw_interval(self) -> tuple[float, float] | None:
        """The bootstrap interval in the metric's own units and sign, to match :meth:`improvement`.

        The statistics are computed on the oriented difference (positive is better), so for a metric
        where lower is better the endpoints have to be negated, and negating swaps them. Printing an
        interval of ``[0.168, 0.294]`` beside a difference of ``-0.234`` would be a reading trap.
        """
        if self.bootstrap is None:
            return None
        if higher_is_better(self.metric):
            return (self.bootstrap.low, self.bootstrap.high)
        return (-self.bootstrap.high, -self.bootstrap.low)

    def as_dict(self) -> dict:
        return {"metric": self.metric, "this": self.this, "other": self.other, "level": self.level,
                "oriented": self.estimate.as_dict(), "raw": self.raw.as_dict(),
                "bootstrap": None if self.bootstrap is None else self.bootstrap.as_dict(),
                "raw_interval": self.raw_interval(),
                "signs": self.signs.as_dict(), "leave_one_out": self.leave_one_out.as_dict(),
                "p_value": self.p_value, "p_adjusted": self.p_adjusted,
                "better": self.better, "significant": self.significant}


def compare(scores: Scores, this: str, other: str, metric: str, level: str = "place",
            resamples: int = stats.RESAMPLES, alpha: float = stats.ALPHA,
            seed: int = 0) -> Comparison:
    """Compare two methods on one metric, paired over targets and clustered at ``level``.

    The returned difference is **oriented**: positive means ``this`` is better, so a reader does not
    have to remember that LPIPS runs the other way. The unoriented difference, in the units and sign
    of the scores file, is kept as ``raw`` so that any number here can be checked against the file
    by hand.
    """
    mine, theirs = scores.values(this, metric), scores.values(other, metric)
    shared = stats.paired_keys(mine, theirs, clusters_for(mine, level))
    clusters = clusters_for(shared, level)
    sign = 1.0 if higher_is_better(metric) else -1.0
    raw_diff = {key: mine[key] - theirs[key] for key in shared}
    oriented = {key: sign * value for key, value in raw_diff.items()}
    signs = stats.sign_test(oriented)
    return Comparison(
        metric=metric, this=this, other=other, level=level,
        estimate=stats.clustered_mean(oriented, clusters),
        raw=stats.clustered_mean(raw_diff, clusters),
        bootstrap=stats.cluster_bootstrap(oriented, clusters, resamples=resamples, alpha=alpha,
                                          seed=seed),
        signs=signs,
        leave_one_out=stats.leave_one_cluster_out(oriented, clusters),
        p_value=signs.p_value)


def compare_all(scores: Scores, this: str, others: Sequence[str] | None = None,
                metrics: Sequence[str] = METRIC_NAMES, level: str = "place",
                resamples: int = stats.RESAMPLES, alpha: float = stats.ALPHA,
                seed: int = 0, adjust: bool = True) -> list[Comparison]:
    """Every (other method, metric) comparison against ``this``, with one Holm adjustment over all.

    The adjustment is over the whole family the caller asked for, which is the family a reader of
    the resulting table is scanning. Pass ``adjust=False`` only when the comparisons will be
    adjusted together with others elsewhere.
    """
    others = [m for m in scores.methods if m != this] if others is None else list(others)
    out = [compare(scores, this, other, metric, level, resamples, alpha, seed)
           for other in others for metric in metrics]
    if not adjust:
        return out
    adjusted = stats.holm({f"{c.other}/{c.metric}": c.p_value for c in out})
    return [Comparison(**{**c.__dict__, "p_adjusted": adjusted[f"{c.other}/{c.metric}"]}) for c in out]


# ---------------------------------------------------------------------------
# printing
# ---------------------------------------------------------------------------
def render_comparisons(comparisons: Sequence[Comparison], title: str = "") -> str:
    """A plain-text table of comparisons, one row each, for a terminal or a log."""
    if not comparisons:
        return "(no comparisons)"
    head = ("against", "metric", "difference", "95% CI (BCa)", "wins", "p (Holm)", "")
    rows = []
    for c in comparisons:
        shown = c.raw_interval()
        interval = "-" if shown is None else (
            f"[{format_value(c.metric, shown[0])}, {format_value(c.metric, shown[1])}]")
        se = "-" if c.estimate.se is None else format_value(c.metric, c.estimate.se)
        p = c.p_value if c.p_adjusted is None else c.p_adjusted
        rows.append((METHOD_LABELS.get(c.other, c.other), c.metric,
                     f"{c.improvement()} +- {se}", interval,
                     f"{c.signs.wins}/{c.signs.decided}",
                     f"{p:.2g}" if p >= 1e-4 else f"{p:.0e}",
                     "yes" if c.significant else ""))
    widths = [max(len(str(row[i])) for row in (head, *rows)) for i in range(len(head))]
    lines = []
    if title:
        lines.append(title)
    first = comparisons[0]
    lines.append(f"{METHOD_LABELS.get(first.this, first.this)}, paired by target, "
                 f"clustered by {first.level} "
                 f"({first.estimate.targets} targets in {first.estimate.clusters} {first.level}s). "
                 f"A positive difference means it is better.")
    lines.append("  ".join(str(h).ljust(w) for h, w in zip(head, widths)).rstrip())
    lines.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    for row in rows:
        lines.append("  ".join(str(cell).ljust(w) for cell, w in zip(row, widths)).rstrip())
    return "\n".join(lines)


def render_leave_one_out(comparison: Comparison) -> str:
    """One line per cluster: the difference with that cluster dropped."""
    loo = comparison.leave_one_out
    if not loo.without:
        return "(one cluster: nothing to leave out)"
    lines = [f"{comparison.this} - {comparison.other}, {comparison.metric}, "
             f"with one {comparison.level} dropped (all: "
             f"{format_value(comparison.metric, comparison.estimate.mean or float('nan'))}):"]
    for name in sorted(loo.without, key=lambda n: loo.without[n]):
        mark = "  <- moves it most" if name == loo.most_influential() else ""
        lines.append(f"  without {name:<16} {format_value(comparison.metric, loo.without[name])}{mark}")
    return "\n".join(lines)


def latex_table(scores: Scores, groups: Sequence[tuple[str | None, Sequence[str]]],
                level: str = "place", caption: str | None = None, label: str | None = None) -> str:
    """A booktabs table of each method's pooled mean with a cluster-robust standard error.

    This is the table the writeup should carry in place of one built from ``sd / sqrt(targets)``: the
    means are the same numbers, and only the uncertainty changes, from a figure that assumes 57
    independent targets to one that assumes 7 independent places. ``groups`` is a list of
    ``(heading or None, [method, ...])``, as ``paper/figures/build_figures.py`` already uses, so the
    two tables keep the same layout.
    """
    targets = scores.targets()
    clusters = clusters_for(targets, level)
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Method & " + " & ".join(
                 f"{metric_label(m)} $\\{'uparrow' if higher_is_better(m) else 'downarrow'}$"
                 for m in METRIC_NAMES) + r" \\"]
    for heading, methods in groups:
        lines.append(r"\midrule")
        if heading:
            lines.append(r"\multicolumn{4}{l}{\textbf{" + heading + r"}} \\")
        best = {}
        for metric in METRIC_NAMES:
            means = {m: stats.clustered_mean(scores.values(m, metric), clusters).mean for m in methods}
            pick = max if higher_is_better(metric) else min
            best[metric] = pick(means, key=lambda m: means[m])
        for method in methods:
            cells = []
            for metric in METRIC_NAMES:
                estimate = stats.clustered_mean(scores.values(method, metric), clusters)
                body = (f"{format_value(metric, estimate.mean)} \\pm "
                        f"{format_value(metric, estimate.se)}" if estimate.se is not None
                        else format_value(metric, estimate.mean))
                cells.append(f"$\\mathbf{{{body}}}$" if method == best[metric] else f"${body}$")
            label_text = METHOD_LABELS.get(method, method)
            lines.append((r"\quad " if heading else "") + label_text + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    body = "\n".join(lines)
    if caption is None and label is None:
        return body + "\n"
    head = [r"\begin{table}[t]", r"  \centering"]
    if caption:
        head.append(r"  \caption{" + caption + "}")
    if label:
        head.append(r"  \label{" + label + "}")
    return "\n".join(head + ["  \\small", body, r"\end{table}"]) + "\n"


def summary(scores: Scores, this: str, others: Sequence[str] | None = None,
            metrics: Sequence[str] = METRIC_NAMES, level: str = "place",
            resamples: int = stats.RESAMPLES, alpha: float = stats.ALPHA,
            seed: int = 0) -> dict:
    """Everything a run produces, as JSON-ready data: the shape, the pooled means, the comparisons."""
    targets = scores.targets()
    clusters = clusters_for(targets, level)
    pooled = {method: {metric: stats.clustered_mean(scores.values(method, metric), clusters).as_dict()
                       for metric in metrics}
              for method in scores.methods}
    comparisons = compare_all(scores, this, others, metrics, level, resamples, alpha, seed)
    return {"source": None if scores.path is None else str(scores.path),
            "region": scores.region, "level": level, "alpha": alpha, "resamples": resamples,
            "seed": seed, "shape": scores.shape(level), "pooled": pooled,
            "comparisons": [c.as_dict() for c in comparisons]}
