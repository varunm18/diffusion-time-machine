#!/usr/bin/env python
"""Write the checkpoint an arm of `docs/date_conditioning_arms.md` starts from.

The arms all start from one ms1 checkpoint and must equal it at their first step, so that the comparison
against a plain continuation of that checkpoint measures the new module and not more training. An arm that
changes the date encoding cannot simply resume: a new encoding gives the date MLP a different number of
inputs, so its trained weights do not fit. This script makes the starting checkpoint explicitly, which is
better than having the trainer drop weights that do not fit:

* the source run's LoRA and appearance weights are copied, so the arm keeps everything the run learned
  about the places;
* the date module is built fresh at the arm's settings, so its output is exactly zero and the arm's first
  step equals the source checkpoint;
* the appearance statistics, the step, the dataset record and everything else a checkpoint holds are
  copied, so that ``--init-from`` can tell the run where it started and warn about a different hold-out.

The optimiser state is deliberately not carried, here or by ``--init-from``: all four arms start with a
fresh optimiser and a fresh schedule, which is what makes them comparable.

    python scripts/mvgen/fork_date_arm.py \
        --checkpoint data/experiments/mvgen/multi/ms1/checkpoints/latest.pt \
        --out data/experiments/mvgen/multi/armC/init.pt \
        --date-encoding knots --date-interval integrate

Then launch the arm from that file (``scripts/mvgen/train_multi.py --init-from .../armC/init.pt
--date-encoding knots --date-interval integrate ...``) with the same flags: the trainer refuses a launch
whose date settings are not the ones the file was written for, so a mismatch is caught before the job runs.

The control arm needs no fork: it continues the source run with its own settings.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from timemachine.conditioning.era_encoding import DATE_ENCODINGS, KNOT_BASES, KNOT_FIRST, KNOT_LAST, KNOT_SPACING
from timemachine.mvgen.date_arms import ArmSettings, check_fork, fork_for_arm, load_checkpoint


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="the run's checkpoint to fork (a latest.pt)")
    p.add_argument("--out", type=Path, required=True, help="where to write the arm's starting checkpoint")
    p.add_argument("--date-encoding", choices=DATE_ENCODINGS, required=True, help="the arm's date encoding")
    p.add_argument("--date-freqs", type=int, default=8, help='Fourier octaves (--date-encoding fourier)')
    p.add_argument("--date-hidden", type=int, default=None,
                   help="width of the date MLP's hidden layer (default: the source run's)")
    p.add_argument("--date-knot-spacing", type=float, default=KNOT_SPACING, help="years between era knots")
    p.add_argument("--date-knot-first", type=float, default=KNOT_FIRST)
    p.add_argument("--date-knot-last", type=float, default=KNOT_LAST)
    p.add_argument("--date-knot-basis", choices=KNOT_BASES, default="hat")
    p.add_argument("--seed", type=int, default=0, help="seed of the arm's new date parameters")
    p.add_argument("--record", type=Path, default=None, help="also write what was kept and replaced, as JSON")
    p.add_argument("--force", action="store_true", help="overwrite --out if it exists")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.checkpoint.is_file():
        print(f"[fork] there is no checkpoint {args.checkpoint}", file=sys.stderr)
        return 2
    if args.out.exists() and not args.force:
        print(f"[fork] {args.out} exists; pass --force to overwrite it", file=sys.stderr)
        return 2
    source = load_checkpoint(args.checkpoint)
    hidden = args.date_hidden
    if hidden is None:
        hidden = int(source.get("finetune_config", {}).get("date_hidden", 512))
    settings = ArmSettings(encoding=args.date_encoding, n_freqs=args.date_freqs, hidden_dim=hidden,
                           knot_spacing=args.date_knot_spacing, knot_first=args.date_knot_first,
                           knot_last=args.date_knot_last, knot_basis=args.date_knot_basis)
    try:
        fork, record = fork_for_arm(source, settings, seed=args.seed)
        checked = check_fork(fork)
    except ValueError as problem:
        print(f"[fork] {problem}", file=sys.stderr)
        return 1

    before, after = record["date_before"]["date_encoding"], record["date_after"]["date_encoding"]
    print(f"[fork] {args.checkpoint} (step {record['source_step']})\n"
          f"       date module: {before} -> {after}, {record['features_before']} -> {record['features_after']} "
          f"features into {record['out_dim']} dimensions, new weights (seed {args.seed})\n"
          f"       carried unchanged: {', '.join(record['carried']) or 'nothing'}"
          f"   weight groups: {', '.join(record['kept_weight_groups'])}\n"
          f"       reads back: {checked['features']} features, output exactly zero at the first step")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")        # write, then rename, as save_checkpoint does
    torch.save(fork, tmp)
    tmp.replace(args.out)
    print(f"[fork] written to {args.out}")
    if args.record:
        args.record.parent.mkdir(parents=True, exist_ok=True)
        args.record.write_text(json.dumps({**record, "check": checked, "source": str(args.checkpoint)},
                                          indent=2, sort_keys=True))
        print(f"[fork] record written to {args.record}")
    print("[fork] launch the arm with the same date settings; the trainer refuses a launch whose settings are "
          "not this file's")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
