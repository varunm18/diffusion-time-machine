# Which settings get the most training out of the GPU we have

`train.py` says `--no-grad-checkpointing` is "faster, much more memory" and leaves it
there. Nobody has measured how much of either, on this model, on this card, with this
data — so the setting has never been chosen, only inherited.

Training for longer is the first item of in-progress work, and it is bounded by GPU
hours. What decides how much training fits in a job is throughput, and several
settings trade it against memory. This measures them.

```bash
SCRIPT=$PWD/scripts/mvgen/sweep_settings.py \
  ARGS="--dataset $PWD/data/datasets/25512_model0_v2 \
        --vary grad-checkpointing precision num-workers --memory-gib 48" \
  sbatch slurm/mvgen_gpu.sbatch
```

```
Settings sweep (baseline: baseline; job of 24 h)

  setting                 views/s   vs base       step  peak GiB  views/step
  no grad-checkpointing      12.4     1.38x      645ms      38.2           8
  grad-accum 4                9.2     1.02x     3490ms      15.1          32 *
  num-workers 8               9.0     1.01x      884ms      15.0           8
  baseline                    9.0     1.00x      889ms      15.0           8
  n-targets 3                 8.7     0.97x      690ms      11.8           6 *
  precision fp32              6.1     0.68x     1311ms      18.4           8

  * a step does a different amount of work here, so its step time is not
    comparable; views/s is.

[sweep] fastest that fits: no grad-checkpointing - +38% views/s against the
baseline, peaking at 38.2 GiB. In a 24 h job that is about 294k more views
through the model.
```

(Illustrative layout. Run it for your numbers.)

## Read views per second, not step time

This is the trap the table is built around. Halving `--n-targets` makes every step
faster and trains on less. Doubling `--grad-accum` makes every step slower and trains
on more. Ranked by steps per second, the first looks like a win and the second like a
loss, and both readings are wrong.

So every variant records how many views one optimiser step passes through the model —
`(n_ref + n_targets) * grad_accum` — and the ranking is by **views per second**. Rows
whose work per step differs from the baseline's are marked `*`, because for those the
step-time column is not a comparison at all.

## Memory decides what is allowed

A setting that is 38% faster is worth nothing if it does not fit. Each variant reports
its peak allocation; `--memory-gib` is the card's usable memory, and the
recommendation only ever names something at or under it, saying how many faster
variants it had to pass over. Run the same sweep with the two numbers for the two
cards you can get and the answer may differ — that is the point.

A variant that runs out of memory is a row in the table, not the end of the sweep:
each one runs in its own process, which is also the only way the numbers are
comparable, since gradient checkpointing and precision are fixed when the model is
built and CUDA does not hand back fragmented memory after an OOM.

## The knobs

| `--vary` | what it changes |
| --- | --- |
| `grad-checkpointing` | recompute activations in backward, or keep them all |
| `precision` | `bf16` or `fp32` in the UNet; the warps stay fp32 either way |
| `num-workers` | dataloader processes — only helps while the loop waits for data |
| `grad-accum` | samples per optimiser step |
| `n-targets` | targets per sample |

Every `train.py` option is accepted and passed through, so the sweep measures the
configuration you actually train with, and `--vary` turns knobs on top of it. Adding a
knob is a function returning `Variant`s in `KNOBS` (`src/timemachine/mvgen/sweep.py`).

## Cost

Roughly `(variants) x (warmup + steps)` steps plus one model load per variant —
a few minutes for a five-variant sweep at the defaults (`--sweep-steps 12`,
`--sweep-warmup 3`). Raise `--sweep-steps` if the IQR in the profile output is a large
share of the median.

## Watching for regressions

Keep the JSON and compare a later sweep against it:

```bash
... --sweep-out sweep_before.json          # today
... --sweep-out sweep_after.json --compare sweep_before.json    # after a change
```

```
Against the earlier sweep (changes under 5% are noise)

  no grad-checkpointing     broke  out of memory
  baseline                   -1.4%  noise
  precision fp32            +14.0%  faster
  num-workers 8              added

  REGRESSED: no grad-checkpointing
```

Variants are matched by name, and one present in only one of the two sweeps is
reported as `added` or `removed` rather than quietly dropped — a renamed variant would
otherwise look like both. A variant that used to fit and now runs out of memory is the
loudest thing the comparison can say, so it gets its own status instead of being
lumped in with "no data".

Changes under `--tolerance` (5% by default) are called noise, because repeated sweeps
of one setting on one card move by a few percent on their own.

## What this does not tell you

Only speed and memory. Whether `bf16` trains *as well* as `fp32`, or whether three
targets learn as much as five, are questions about the loss, not the clock — the
earlier SEVA audit measured exactly that kind of thing for precision and found bf16
wanting. Use this to choose among settings you already believe are equivalent, and to
know the price of the ones that are not.

See also [`docs/profiling.md`](profiling.md), which breaks a single step into phases;
this sweep runs that profiler once per variant.
