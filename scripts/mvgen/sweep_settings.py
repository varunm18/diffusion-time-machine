#!/usr/bin/env python
"""Which training settings get the most training out of the GPU we have.

``train.py`` says gradient checkpointing is "faster, much more memory" and leaves it
there. This measures it, and the other settings that trade speed against memory, by
running the real training loop under each and reporting what it costs:

    SCRIPT=$PWD/scripts/mvgen/sweep_settings.py \\
        ARGS="--dataset $PWD/data/datasets/25512_model0_v2 \\
              --vary grad-checkpointing precision num-workers --memory-gib 48" \\
        sbatch slurm/mvgen_gpu.sbatch

    Settings sweep (baseline: baseline; job of 24 h)

      setting                        views/s   vs base       step  peak GiB  views/step
      no grad-checkpointing             12.4     1.38x      645ms      38.2           8
      baseline                           9.0     1.00x      889ms      15.0           8
      precision fp32                     6.1     0.68x     1311ms      18.4           8
      num-workers 2                      8.9     0.99x      899ms      15.0           8

    [sweep] fastest that fits: no grad-checkpointing - +38% views/s against the
    baseline, peaking at 38.2 GiB. In a 24 h job that is about 295k more views
    through the model.

Every option of ``train.py`` is accepted and passed through, so the sweep measures the
configuration you actually train with; ``--vary`` picks which knobs to turn on top of
it. Each variant runs in its own process, so one that runs out of memory is a row in
the table rather than the end of the sweep.

**Read views/s, not step time.** Settings like ``--n-targets`` and ``--grad-accum``
change how much work one step does, so their step times are not comparable with the
baseline's. The table marks those rows and ranks everything by views per second, which
is the throughput that decides how much training fits in a job.

Costs roughly ``(variants) x (warmup + steps)`` steps plus a model load per variant, so
a five-variant sweep at the defaults is a few minutes on a GPU.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from timemachine.mvgen.sweep import (
    DEFAULT_JOB_HOURS, KNOBS, REGRESSION_TOLERANCE, compare, load_summary, recommend, render,
    render_comparison, run_sweep, summarise, variants_for,
)

HERE = Path(__file__).resolve().parent
PROFILE_SCRIPT = HERE / "profile_step.py"


def load_train_script():
    """``scripts/mvgen/train.py`` as a module, for its parser and config builder."""
    spec = importlib.util.spec_from_file_location("mvgen_train_script", HERE / "train.py")
    if spec is None or spec.loader is None:                      # pragma: no cover
        raise SystemExit(f"cannot load {HERE / 'train.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def split_args(argv: list[str]) -> tuple[list[str], argparse.Namespace]:
    """Separate the sweep's own options from the ones that go to ``train.py``."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--vary", nargs="+", default=["grad-checkpointing"],
                        metavar="KNOB", help=f"settings to sweep, from {sorted(KNOBS)}")
    parser.add_argument("--sweep-steps", type=int, default=12,
                        help="measured steps per variant (default: 12)")
    parser.add_argument("--sweep-warmup", type=int, default=3,
                        help="discarded steps per variant (default: 3)")
    parser.add_argument("--memory-gib", type=float, default=None,
                        help="the card's usable memory: variants above it are not recommended")
    parser.add_argument("--job-hours", type=float, default=DEFAULT_JOB_HOURS,
                        help=f"job length to express the gain in (default: {DEFAULT_JOB_HOURS:.0f})")
    parser.add_argument("--variant-timeout", type=float, default=3600.0,
                        help="seconds before a variant is given up on (default: 3600)")
    parser.add_argument("--sweep-out", type=Path, default=None, help="write the results as JSON here")
    parser.add_argument("--compare", type=Path, default=None, metavar="JSON",
                        help="an earlier --sweep-out to compare against: says which settings got "
                             "slower since, for watching the trainer's own cost over time")
    parser.add_argument("--tolerance", type=float, default=REGRESSION_TOLERANCE,
                        help=f"changes under this are noise (default: {REGRESSION_TOLERANCE:.0%})")
    mine, rest = parser.parse_known_args(argv)
    return rest, mine


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest, mine = split_args(argv)
    try:
        variants = variants_for(mine.vary)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not PROFILE_SCRIPT.is_file():                             # pragma: no cover
        raise SystemExit(f"{PROFILE_SCRIPT} is missing: the sweep runs it once per variant")

    # The baseline's own view counts, so each variant's work per step is known. Taken
    # from the parsed configuration rather than from the dataclass defaults, so that
    # options already on the command line count.
    train = load_train_script()
    probe_args = list(rest)
    if not any(arg.startswith("--run-name") for arg in probe_args):
        probe_args += ["--run-name", "sweep"]
    cfg = train.build_config(train.parse_args(probe_args))
    defaults = {"n_ref": cfg.sampling.n_ref, "n_targets": cfg.sampling.n_targets,
                "grad_accum": cfg.grad_accum}

    print(f"[sweep] {len(variants)} variant(s), {mine.sweep_warmup} + {mine.sweep_steps} steps each; "
          f"baseline is {defaults['n_ref']} + {defaults['n_targets']} views x {defaults['grad_accum']} "
          f"accum = {(defaults['n_ref'] + defaults['n_targets']) * defaults['grad_accum']} views/step",
          flush=True)

    results = run_sweep(variants, rest, PROFILE_SCRIPT, steps=mine.sweep_steps,
                        warmup=mine.sweep_warmup, defaults=defaults,
                        timeout=mine.variant_timeout)
    summary = summarise(results, job_hours=mine.job_hours)

    print()
    print(render(summary))
    print()
    print(recommend(summary, mine.memory_gib))

    if mine.compare is not None:
        print()
        try:
            earlier = load_summary(mine.compare)
        except (OSError, ValueError) as exc:
            print(f"[sweep] cannot compare: {exc}")
        else:
            print(render_comparison(compare(earlier, summary, mine.tolerance)))

    if mine.sweep_out is not None:
        mine.sweep_out.parent.mkdir(parents=True, exist_ok=True)
        mine.sweep_out.write_text(json.dumps(
            {**summary, "memory_gib": mine.memory_gib, "base_args": rest}, indent=2))
        print(f"\n[sweep] wrote {mine.sweep_out}")
    return 0 if any(row["ok"] for row in summary["variants"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
