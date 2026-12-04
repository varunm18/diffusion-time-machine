# Where a training step's time goes

The trainer logs `sec_per_step`. That number says a step got slower; it never says
which part of it did. Before this there was no timing instrumentation in the
repository at all — `perf_counter`, `cuda.synchronize` and `profiler` appear nowhere
outside tests — so every statement about training cost was an estimate.

```bash
SCRIPT=$PWD/scripts/mvgen/profile_step.py \
  ARGS="--dataset $PWD/data/datasets/25512_model0_v2 --profile-steps 20" \
  sbatch slurm/mvgen_gpu.sbatch
```

```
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
```

(Illustrative layout, not measured numbers — run it to get yours.)

It profiles the **real** loop. `scripts/mvgen/profile_step.py` builds the run's
configuration with `train.py`'s own parser and `build_config`, then runs
`Trainer.train()` with a profiler attached, so a profile describes the configuration
you actually train with and gains new options automatically. Probes, renders and
checkpoints are turned off and the run writes to a temporary folder.

## Why it says what it says

**CUDA is asynchronous.** A kernel launch returns long before the kernel runs, so
timing a GPU phase without synchronising measures the time to *queue* work and charges
the real cost to whichever phase next reads something back to the host. The profiler
synchronises at every phase boundary. That removes overlap a real run would get, so
compare **shares** against `sec_per_step`, not the absolute step time. `--no-sync`
turns it off, which is only useful for studying launch overhead.

**Nested phases are exclusive.** Time inside a phase that is inside another belongs to
the inner one, so the shares sum to the step instead of past it.

**`unattributed` is a real measurement.** It is the time inside a step that no phase
claimed. A few percent is scheduling noise; a large share means a cost nobody has
instrumented.

**The first steps are discarded.** CUDA context setup, cuDNN autotuning and lazy
initialisation all land on them (`--profile-warmup`, default 3). The summary reports
the median and interquartile range, not the mean, because one slow step moves a mean
and does not move a median.

## Instrumenting something else

One line, and it costs nothing when no profiler is running:

```python
from timemachine.mvgen.profiling import phase

with phase("my_phase"):
    ...
```

With no profiler active `phase` returns a shared no-op, which is why the calls can
live in the inner loop. Add the name to `PHASE_ORDER` so it sorts into the report
where it happens; `test_every_instrumented_phase_has_a_place_in_the_report` checks
that every name used in the instrumented modules is there.

The phases today are `sample_wait`, `vae_encode`, `priors`, `forward`, `backward` and
`optimizer`. `tests/test_mvgen_profiling.py` asserts the instrumentation is present in
`step.py` and `trainer.py`, because a deleted `phase()` call would otherwise leave the
profiler working and quietly measuring nothing.

## What to do with the answer

- **`sample_wait` large** — the dataloader workers are behind. Raise `--num-workers`
  before optimising anything on the GPU; nothing else will help until this is small.
- **`vae_encode` material** — the VAE encodes eight 512×512 views on every step, and
  its latents depend only on the image. They can be precomputed once per view, the way
  depth maps and look codes already are.
- **`forward` and `backward` dominant** — that is the model, and the levers are
  `--no-grad-checkpointing` (faster, more memory), precision, and the number of views.

The script prints this advice under the table, driven by the measured shares.

## Why this matters now

"Training for longer — the loss is still improving" is the first item of in-progress
work. Training longer is bounded by GPU hours, so a percent off the step is a percent
more training for the same allocation. This exists to make sure the percent is taken
off something that costs a percent.
