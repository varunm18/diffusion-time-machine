#!/usr/bin/env python
"""Measure how a date encoding, or a run's trained date module, behaves across the years.

This is measurement 6 of `docs/date_conditioning_arms.md` ("Date smoothness and leaks") as a command, and
the diagnostics of docs/findings.md (2026-11-30) as code rather than as a one-off script. It needs no GPU,
no MVGenMaster and no released weights: with no arguments it compares the encodings themselves, and with
``--checkpoint`` it reads the date module out of a run's checkpoint and measures that.

    # the encodings, before any training: what each one hands the MLP
    python scripts/mvgen/date_encoding_report.py

    # ms1's trained embedding against arm C's, at the same step
    python scripts/mvgen/date_encoding_report.py \
        --checkpoint data/experiments/mvgen/multi/ms1/checkpoints/step_360000.pt \
        --checkpoint data/experiments/mvgen/multi/armC/checkpoints/step_360000.pt \
        --out data/benchmark/date_checks/report.json

What the columns mean (each has a number already measured on ms1, quoted in the plan):

jitter          how far a 2-year error moves things, over a 10-year move. ms1's renders moved about half
                as much for 2 years as for 10 (ratio about 0.5), which is more than our dates deserve.
                The Fourier features alone are at 0.79; linear ramps over a decade are at 0.2 exactly.
order           of random triples of years a < b < c, the share with d(a,b) <= d(a,c). ms1's embedding
                does not order the eras (1950 vs 2000 cosine 0.60, 2000 vs 2020 only 0.12). Note that the
                tent basis is LOCAL by design - past one knot spacing two dates share no feature, so the
                distance saturates and the score is low for a good reason; the ramp basis is ordered by
                construction. On a trained embedding the score is the one that matters.
alias           the closest two years 150 or more apart ever come to pointing the same way. The Fourier
                octaves repeat every 200 years, so 2200 reads like 2000 and 2030 like 1830, both seen in
                our renders. Knots clamp instead: a date past the grid is the last knot.
fire/control    how far the half-year across Notre-Dame's fire (2019.0 to 2019.6) moves things, over the
                same half-year two years earlier. ms1's renders moved more across the fire at places that
                have nothing to do with it (+1.1 to +1.6 grey levels): the one place's edge leaked into
                every place. An encoding that cannot tell one half-year from another gives exactly 1.
pc6             how much of the variation across the years the first 6 principal directions hold (ms1's
                trained embedding: 85%).
width 1y/10y    how far averaging the encoding over an interval of that width moves it from the exact
                date's, relative to the exact date's own size. This is what ``--date-interval integrate``
                gives a view whose date is only known to a year or a decade; a run that draws a year
                inside the interval instead gets no such signal.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from timemachine.conditioning.era_encoding import DATE_ENCODINGS, KNOT_BASES, KNOT_FIRST, KNOT_LAST, KNOT_SPACING
from timemachine.mvgen.date_arms import (
    ArmSettings, embedding_from_checkpoint, embedding_report, encoding_report, load_checkpoint, report_years,
)

# What the table prints, as (heading, how to get it from a report, how to format it).
COLUMNS = (
    ("features", lambda r: r.get("features", r.get("settings", {}).get("feature_dim")), "{:>8}"),
    ("move 2y", lambda r: r["move_2_years"], "{:>8.3f}"),
    ("move 10y", lambda r: r["move_10_years"], "{:>8.3f}"),
    ("jitter", lambda r: r["jitter_ratio"], "{:>7.3f}"),
    ("order", lambda r: r["order_score"], "{:>6.2f}"),
    ("alias", lambda r: r["max_cosine_far_apart"], "{:>6.2f}"),
    ("fire/ctrl", lambda r: r["leak"]["fire_over_control"], "{:>10.4f}"),
    ("pc6", lambda r: r["variance"]["variance_share"], "{:>5.2f}"),
    ("width 1y", lambda r: r["interval"]["width_1y"], "{:>9.3f}"),
    ("width 10y", lambda r: r["interval"]["width_10y"], "{:>10.3f}"),
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, action="append", default=[],
                   help="a run's checkpoint; repeat to compare runs. Without any, the encodings are compared")
    p.add_argument("--weights", choices=("trainable", "raw_trainable"), default="trainable",
                   help="which weight group of each checkpoint to read (default: what the run evaluated)")
    p.add_argument("--encoding", choices=DATE_ENCODINGS, action="append", default=[],
                   help="encodings to report on without a checkpoint (default: all of them)")
    p.add_argument("--date-freqs", type=int, default=8, help="Fourier octaves")
    p.add_argument("--date-knot-spacing", type=float, default=KNOT_SPACING, help="years between era knots")
    p.add_argument("--date-knot-first", type=float, default=KNOT_FIRST)
    p.add_argument("--date-knot-last", type=float, default=KNOT_LAST)
    p.add_argument("--date-knot-basis", choices=KNOT_BASES, action="append", default=[],
                   help="knot bases to report on (default: all of them)")
    p.add_argument("--first-year", type=float, default=None, help="first year of the grid measured on")
    p.add_argument("--last-year", type=float, default=None)
    p.add_argument("--year-step", type=float, default=None)
    p.add_argument("--out", type=Path, default=None, help="write the whole report as JSON")
    return p.parse_args(argv)


def grid(args: argparse.Namespace) -> torch.Tensor | None:
    """The years to measure on, or None for the default grid (1840 to 2024, every tenth of a year)."""
    if args.first_year is None and args.last_year is None and args.year_step is None:
        return None
    defaults = report_years()
    first = args.first_year if args.first_year is not None else float(defaults[0])
    last = args.last_year if args.last_year is not None else float(defaults[-1])
    step = args.year_step if args.year_step is not None else float(defaults[1] - defaults[0])
    return report_years(first, last, step)


def render(rows: dict[str, dict]) -> str:
    """The table: one row per encoding or checkpoint, the columns of :data:`COLUMNS`."""
    if not rows:
        return "(nothing to report)"
    name_width = max(len("what"), *(len(name) for name in rows))
    # the column widths live in the format strings; the header is built from the same ones so they line up
    heads = [f"{'what':<{name_width}}"]
    for head, _, fmt in COLUMNS:
        width = len(fmt.format(0.0) if "f" in fmt else fmt.format(0))
        heads.append(f"{head:>{width}}")
    header = "  ".join(heads)
    lines = [header, "-" * len(header)]
    for name, report in rows.items():
        cells = [f"{name:<{name_width}}"]
        for _, pick, fmt in COLUMNS:
            try:
                cells.append(fmt.format(pick(report)))
            except (KeyError, TypeError, ValueError):
                width = len(fmt.format(0.0) if "f" in fmt else fmt.format(0))
                cells.append(f"{'-':>{width}}")
        lines.append("  ".join(cells))
    return "\n".join(lines)


def encoding_rows(args: argparse.Namespace, years: torch.Tensor | None) -> dict[str, dict]:
    """A report per encoding asked for; the knot encoding once per basis, since the bases differ."""
    wanted = args.encoding or list(DATE_ENCODINGS)
    bases = args.date_knot_basis or list(KNOT_BASES)
    rows: dict[str, dict] = {}
    for encoding in dict.fromkeys(wanted):
        if encoding == "fourier":
            rows["fourier"] = encoding_report(ArmSettings(encoding="fourier", n_freqs=args.date_freqs), years)
            continue
        for basis in dict.fromkeys(bases):
            settings = ArmSettings(encoding="knots", knot_spacing=args.date_knot_spacing,
                                   knot_first=args.date_knot_first, knot_last=args.date_knot_last,
                                   knot_basis=basis)
            name = "knots" if len(bases) == 1 else f"knots/{basis}"
            rows[name] = encoding_report(settings, years)
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    years = grid(args)
    report: dict = {"encodings": {}, "checkpoints": {}}
    if args.checkpoint:
        for path in args.checkpoint:
            if not path.is_file():
                print(f"[report] there is no checkpoint {path}", file=sys.stderr)
                return 2
            embedding = embedding_from_checkpoint(load_checkpoint(path), args.weights)
            report["checkpoints"][str(path)] = embedding_report(embedding, years)
        rows = {Path(name).name if len(args.checkpoint) > 1 else str(name): value
                for name, value in report["checkpoints"].items()}
        # a run is told apart by its folder, not by the name every run gives its checkpoints
        if len(args.checkpoint) > 1 and len({Path(p).name for p in args.checkpoint}) < len(args.checkpoint):
            rows = {f"{Path(p).parents[1].name}/{Path(p).name}": report["checkpoints"][str(p)]
                    for p in args.checkpoint}
    else:
        report["encodings"] = encoding_rows(args, years)
        rows = report["encodings"]
    measured = report_years() if years is None else years
    print(f"Date encoding report ({float(measured[0]):.0f} to {float(measured[-1]):.0f}, "
          f"{len(measured)} points)\n")
    print(render(rows))
    print("\njitter: a 2-year error over a 10-year move (lower is smoother).  order: triples of years whose "
          "distances\nare ordered (the tent basis is local by design).  alias: the closest two years 150+ apart "
          "come to\npointing the same way.  fire/ctrl: the fire's half-year over the control's (1 = no edge).  "
          "pc6: the\nvariation held by 6 directions.  width Ny: what averaging over an N-year interval moves.")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True))
        print(f"\n[report] written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
