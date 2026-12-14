#!/usr/bin/env python
"""Compare methods on a benchmark's per-target scores: paired over targets, clustered by place.

``benchmark_score.py`` writes a score for every target of every method; this reads those scores and
says what they support. It is the comparison step the benchmark was missing: the table in
``results/README.md`` sets one method's ``mean +- sd/sqrt(57)`` beside another's, which is neither
paired (both numbers are measured on the same 57 targets, and the variation between targets cancels
in the difference) nor aware that those targets come from 7 places. See
``docs/report/statistics.md`` and ``timemachine.eval.stats``.

No GPU, no model, no renders: it reads one JSON and runs in about a second.

    # the headline comparison, as the write-up should state it
    python scripts/mvgen/benchmark_stats.py --benchmark data/benchmark/nsc \
        --this ours_own_look --against nsc released

    # how much the clustering matters: the same comparison at each level
    python scripts/mvgen/benchmark_stats.py --benchmark data/benchmark/nsc \
        --this ours_own_look --against nsc --level target --level set --level place

    # the paper's table, with cluster-robust standard errors, and the whole run as JSON
    python scripts/mvgen/benchmark_stats.py --benchmark data/benchmark/nsc --this ours_own_look \
        --latex paper/figures/generated/results_table.tex --out data/benchmark/nsc/stats_right.json

What each column means is in ``docs/report/statistics.md``; the short version:

difference    the mean of per-target differences, in the metric's own units and sign, with its
              standard error clustered at --level. Positive is better except for LPIPS, where the
              sign follows the metric and the verdict column follows the metric's direction.
95% CI        a BCa interval from resampling whole clusters, not targets. With 7 places this is a
              check on the normal interval rather than a replacement for it: where the two disagree
              the result is fragile, and the run says so.
wins          targets where this method is better, of those where the two differ, with an exact
              two-sided binomial p-value, Holm-adjusted over every comparison in the run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from timemachine.eval import benchmark, stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--benchmark", type=Path, required=True,
                   help="the benchmark's folder (holding scores_<region>.json), e.g. data/benchmark/nsc")
    p.add_argument("--region", default="right", choices=("right", "left", "full"),
                   help="which scored region to read (default: the half NSC was not fitted on)")
    p.add_argument("--this", default="ours_own_look", help="the method every comparison is for")
    p.add_argument("--against", action="append", default=[],
                   help="a method to compare against; repeat. Default: every other method in the file")
    p.add_argument("--metric", action="append", default=[], choices=list(benchmark.METRIC_NAMES),
                   help="a metric to report; repeat. Default: all three")
    p.add_argument("--level", action="append", default=[], choices=list(benchmark.CLUSTER_LEVELS),
                   help="what counts as one independent observation; repeat to compare levels "
                        "(default: place)")
    p.add_argument("--resamples", type=int, default=stats.RESAMPLES, help="bootstrap resamples")
    p.add_argument("--alpha", type=float, default=stats.ALPHA, help="two-sided level of the interval")
    p.add_argument("--seed", type=int, default=0, help="seed of the bootstrap")
    p.add_argument("--leave-one-out", action="store_true",
                   help="also print the difference with each cluster dropped in turn")
    p.add_argument("--latex", type=Path, default=None, help="write the methods table as LaTeX")
    p.add_argument("--out", type=Path, default=None, help="write the whole run as JSON")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    path = args.benchmark / f"scores_{args.region}.json"
    if not path.is_file():
        print(f"[stats] there is no {path}; run scripts/mvgen/benchmark_score.py first", file=sys.stderr)
        return 2
    try:
        scores = benchmark.load_scores(path)
    except ValueError as problem:
        print(f"[stats] {problem}", file=sys.stderr)
        return 2
    if args.this not in scores.methods:
        print(f"[stats] no method {args.this!r} in {path}; have: {', '.join(scores.methods)}",
              file=sys.stderr)
        return 2
    others = args.against or [m for m in scores.methods if m != args.this]
    missing = [m for m in others if m not in scores.methods]
    if missing:
        print(f"[stats] no method {', '.join(missing)} in {path}; have: {', '.join(scores.methods)}",
              file=sys.stderr)
        return 2
    metrics = args.metric or list(benchmark.METRIC_NAMES)
    levels = args.level or ["place"]

    shape = scores.shape()
    print(f"{path}  ({shape['targets']} targets, {shape['sets']} view sets, {shape['places']} places)\n")
    runs = {}
    for level in levels:
        comparisons = benchmark.compare_all(scores, args.this, others, metrics, level,
                                            args.resamples, args.alpha, args.seed)
        runs[level] = comparisons
        print(benchmark.render_comparisons(comparisons))
        print()
        if args.leave_one_out:
            for comparison in comparisons:
                print(benchmark.render_leave_one_out(comparison))
            print()
    if len(levels) > 1:
        print(_level_note(runs, metrics))

    if args.latex:
        groups = [(None, [m for m in ("released", "ours", "nsc", "ours_own_look")
                          if m in scores.methods])]
        text = benchmark.latex_table(scores, groups, levels[0],
                                     caption=f"Benchmark on held-out places ({args.region} half of "
                                             f"each target; mean $\\pm$ standard error over "
                                             f"{shape['places']} places, not {shape['targets']} "
                                             f"targets).",
                                     label="tab:benchmark")
        args.latex.parent.mkdir(parents=True, exist_ok=True)
        args.latex.write_text(text)
        print(f"[stats] LaTeX table written to {args.latex}")
    if args.out:
        body = {level: benchmark.summary(scores, args.this, others, metrics, level, args.resamples,
                                         args.alpha, args.seed) for level in levels}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(body, indent=2) + "\n")
        print(f"[stats] JSON written to {args.out}")
    return 0


def _level_note(runs: dict[str, list[benchmark.Comparison]], metrics: list[str]) -> str:
    """How much the standard error grows as the independent unit gets larger.

    The point of printing several levels: the ratio is the factor by which treating targets as
    independent overstates the evidence.
    """
    lines = ["Standard error by what counts as one observation (the same paired differences):"]
    order = [level for level in ("target", "set", "place") if level in runs]
    head = "  " + "metric".ljust(8) + "".join(level.ljust(12) for level in order)
    lines.append(head)
    for metric in metrics:
        cells = []
        for level in order:
            found = [c for c in runs[level] if c.metric == metric]
            se = found[0].estimate.se if found else None
            cells.append(("-" if se is None else benchmark.format_value(metric, se)).ljust(12))
        lines.append("  " + metric.ljust(8) + "".join(cells))
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    raise SystemExit(main())
