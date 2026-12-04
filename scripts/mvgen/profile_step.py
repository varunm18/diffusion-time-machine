#!/usr/bin/env python
"""Where a training step's time goes: the real training loop, timed by phase (GPU or CPU).

The trainer logs ``sec_per_step``, which says a step got slower but not which part of it
did. This runs the *actual* loop - same config, same sampler, same model - for a few
steps with a profiler attached and prints the breakdown:

    SCRIPT=$PWD/scripts/mvgen/profile_step.py ARGS="--dataset $PWD/data/datasets/25512_model0_v2 \\
        --profile-steps 20" sbatch slurm/mvgen_gpu.sbatch

    Step profile: 20 steps after 3 warm-up
      step: 842.1 ms median, IQR 11.4 ms (1.19 steps/s)

      phase         median       IQR   share  peak GiB
      sample_wait     12.4ms    3.1ms    1.5%      0.00
      vae_encode      96.7ms    1.2ms   11.5%      1.84
      priors          71.2ms    2.0ms    8.5%      2.31
      forward        402.3ms    6.7ms   47.8%     14.90
      backward       241.8ms    5.1ms   28.7%     15.02
      optimizer       14.9ms    0.9ms    1.8%      0.12
      unattributed     2.8ms    0.4ms    0.3%         -

Every option of ``train.py`` is accepted and means the same thing, because this builds
the run's configuration with that script's own parser: a profile is only worth reading
if it profiles the configuration you actually train with. Probes, renders and
checkpoints are turned off, and the run writes into a temporary folder unless
``--run-name`` says otherwise, so profiling never disturbs a real run's directory.

Reading the result:

* ``unattributed`` is time inside a step that no phase claimed. A few percent is
  scheduling noise; a large share means something real is not instrumented yet.
* ``sample_wait`` is how long the loop waited for a dataloader worker. Near zero means
  the workers keep up and loading is already free; a large share means raising
  ``--num-workers`` is worth more than any GPU-side optimisation.
* The phases are synchronised with CUDA, which removes some overlap a real run gets.
  Compare *shares*, not the absolute step time, against ``sec_per_step`` in the log.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch

from timemachine.mvgen.model import assert_exact_matmul
from timemachine.mvgen.profiling import StepProfiler
from timemachine.mvgen.trainer import Trainer

HERE = Path(__file__).resolve().parent


def load_train_script():
    """``scripts/mvgen/train.py`` as a module, for its parser and its config builder.

    Imported by path rather than copied: this way the profiled run is configured by the
    very code that configures a real one, and an option added to the trainer tomorrow
    works here without anyone remembering to add it twice.
    """
    spec = importlib.util.spec_from_file_location("mvgen_train_script", HERE / "train.py")
    if spec is None or spec.loader is None:                      # pragma: no cover - packaging accident
        raise SystemExit(f"cannot load {HERE / 'train.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def split_args(argv: list[str]) -> tuple[list[str], argparse.Namespace]:
    """Separate this script's own options from ``train.py``'s."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--profile-steps", type=int, default=20,
                        help="steps to summarise, after the warm-up (default: 20)")
    parser.add_argument("--profile-warmup", type=int, default=3,
                        help="steps to run and discard first: CUDA context setup, cuDNN autotuning "
                             "and lazy initialisation all land on them (default: 3)")
    parser.add_argument("--profile-out", type=Path, default=None,
                        help="also write the summary as JSON here")
    parser.add_argument("--no-sync", action="store_true",
                        help="do not synchronise CUDA at phase boundaries: measures the time to "
                             "*queue* each phase, which is only useful for studying launch overhead")
    parser.add_argument("--no-memory", action="store_true", help="skip per-phase peak memory")
    mine, rest = parser.parse_known_args(argv)
    return rest, mine


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    rest, mine = split_args(argv)
    if mine.profile_steps < 1:
        raise SystemExit("--profile-steps must be at least 1")

    train = load_train_script()
    with tempfile.TemporaryDirectory(prefix="mvgen_profile_") as scratch:
        if not any(arg.startswith("--run-name") for arg in rest):
            rest += ["--run-name", "profile", "--runs-root", scratch]
        args = train.parse_args(rest)
        cfg = train.build_config(args)

        total = mine.profile_warmup + mine.profile_steps
        # Probes, renders and checkpoints are not part of a step and would dominate a
        # short run; the trainer already keeps them out of sec_per_step, and here they
        # are simply off.
        cfg = _replace(cfg, steps=total, probe_every=0, render_every=0, save_every=0,
                       latest_every=0, log_every=max(total, 1))
        assert_exact_matmul()

        print(f"[profile] {total} steps ({mine.profile_warmup} warm-up + {mine.profile_steps} measured), "
              f"grad_accum {cfg.grad_accum}, {cfg.num_workers} workers", flush=True)
        trainer = Trainer(cfg)
        # Step 0's evaluation and its latest.pt are not part of a step either. The
        # attribute is the documented way to say the run has already started.
        trainer.started = True

        profiler = StepProfiler(warmup=mine.profile_warmup,
                                sync=False if mine.no_sync else None,
                                memory=not mine.no_memory)
        with profiler:
            trainer.train()

    print()
    print(profiler.render())
    print()
    print(_advice(profiler.summary()))

    if mine.profile_out is not None:
        mine.profile_out.parent.mkdir(parents=True, exist_ok=True)
        mine.profile_out.write_text(json.dumps(
            {"summary": profiler.summary(),
             "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
             "grad_accum": cfg.grad_accum, "num_workers": cfg.num_workers,
             "resolution": cfg.resolution, "precision": cfg.loss.precision,
             "grad_checkpointing": cfg.finetune.grad_checkpointing,
             "args": rest}, indent=2))
        print(f"\n[profile] wrote {mine.profile_out}")
    return 0


def _replace(cfg, **changes):
    """``dataclasses.replace`` on the training config, whatever its exact type is."""
    import dataclasses

    return dataclasses.replace(cfg, **changes)


def _advice(summary: dict) -> str:
    """Point at the phase worth attacking, so the table is not just numbers."""
    phases = summary.get("phases") or {}
    if not phases:
        return "[profile] no steps were measured."
    lines = []
    waiting = phases.get("sample_wait", {}).get("share", 0.0)
    if waiting > 0.15:
        lines.append(f"[profile] {waiting:.0%} of the step waits for data: raise --num-workers before "
                     "optimising anything on the GPU.")
    encode = phases.get("vae_encode", {}).get("share", 0.0)
    if encode > 0.05:
        lines.append(f"[profile] the VAE encode is {encode:.0%} of the step. Its latents depend only on the "
                     "image, so they can be precomputed once per view instead of every step.")
    leftover = phases.get("unattributed", {}).get("share", 0.0)
    if leftover > 0.10:
        lines.append(f"[profile] {leftover:.0%} is unattributed: something in the loop has no phase around it.")
    busiest = max(phases.items(), key=lambda item: item[1].get("share", 0.0))
    lines.append(f"[profile] largest phase: {busiest[0]} at {busiest[1].get('share', 0.0):.0%} of the step.")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
