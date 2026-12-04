# How the date is encoded: era knots, and the date's interval (arm C, 2026-12-04)

Arm C of `docs/date_conditioning_arms.md`, implemented and measured. Nothing here changes what a run does
unless it is asked to: `--date-encoding` and `--date-interval` default to what every run so far trained
with, and a checkpoint saved before them resumes unchanged.

## Why

The date enters MVGenMaster through eight Fourier octaves of `t = (year - 1900) / 100`
(`sin` and `cos` of `2^k * pi * t`, k = 0..7, plus `t`), then an MLP, added to the timestep embedding of
each view. That encoding was chosen for Notre-Dame alone, where the date had one sharp edge to draw: the
fire of 15 April 2019, which separates photographs a few months apart. The shortest octave has a period
of 1.6 years, which is what makes April and March 2019 different inputs at all.

On 118 places the same shortness costs us three things, all measured on ms1
(docs/findings.md, 2026-11-30; `data/benchmark/date_checks/`):

| What we measured on ms1 | Number |
|---|---|
| Moving a target's date by 2 years changes the render | 4.4-5.4 grey levels per pixel, against 8.5-10.4 for 10 years |
| The learned embedding across one era (2015 vs 2021) | cosine 0.41, against a norm of 10.5 |
| It does not order the eras (1950 vs 2000 / 2000 vs 2020) | cosine 0.60 / 0.12 |
| Other places change more across April 2019 than across the same half-year at 2017 | +1.1 ± 0.35 (NSC places), +1.6 ± 0.3 (iconic places) |
| 2200 renders like 2000, 2030 like 1830 | seen in the renders |

The last two are the ones that matter most. One is a **leak**: Notre-Dame's edge is a feature of a single
year, and every place shares it, so a place that has nothing to do with the fire changes across April 2019.
The other is **aliasing**, and it is exact rather than approximate: the 16 periodic columns of the Fourier
features are *identical* for years 200 apart (`tests/test_era_encoding.py` checks this: the difference is
under 1e-4 against a feature norm of 2.83). Only the 17th column, `t` itself, tells 2200 from 2000 — one
number out of seventeen. That is the whole explanation of "2200 adds a Gothic tower" and "2030 looks like
1930".

## What this adds

Two settings, which are separate factors on purpose, so that a comparison can tell which did the work.
The plan bundled them into one arm; keeping them apart costs nothing and buys an answer.

### `--date-encoding knots` — era knots

Piecewise-linear ramps at knots every 10 years from 1840 to 2030, clamped outside (a date after 2030 is
the last knot, before 1840 the first). A date activates the two knots it lies between in proportion to
where it lies, so **nothing in the encoding can change faster than a decade**, no two years inside the
grid can alias onto one another, and a thin decade borrows from its neighbours through the interpolation.
Dates outside the grid hold instead of wrapping round, so extrapolation is visibly extrapolation.

Two bases, `--date-knot-basis`:

* `hat` (the default): the tent basis. Exactly two features are non-zero and they sum to 1, so a date's
  gradient reaches two knots and no more. **Local.**
* `ramp`: the reverse cumulative sum of the tents, so each feature is 0 before its knot, rises across the
  next decade and stays 1 after. The vector is monotone in the year, so far-apart eras are far apart in
  the encoding and a date's gradient reaches every knot before it. **Ordered.**

The two are one fixed linear map apart (`era_encoding.hat_to_ramp`) and the MLP's first layer is linear,
so **they can compute exactly the same functions**. What differs is the geometry the gradient sees: with
ramps, a signal shared by every later year (colour film, traffic, a city filling in) is cheap to express
and a single year's accident is dear; with tents it is the other way round. That is a claim about
optimisation, not about capacity, which is why both are here and why the choice is the team's to make on
a 2,000-step gate rather than mine to make in a docstring.

### `--date-interval integrate` — the date's own interval

A view's date is an interval, not an instant: "circa 1890" is a year wide, a dated photograph is a day
wide. Training has drawn a year inside the interval at every step (`--no-date-jitter` turns the draw off),
which is unbiased but noisy and tells the model nothing about how precise the date is. With
`--date-interval integrate` the year is the interval's midpoint and each feature is **averaged over the
interval exactly**, as Mip-NeRF integrates its positional encoding over a cone. A vague date then arrives
coarse and a precise one sharp, and the model can tell the two apart. Both encodings have a closed form:

* Fourier: the mean of `sin(w t)` over `[t - d, t + d]` is `sin(w t) * sinc(w d)`, `sinc(x) = sin(x) / x`.
  A 10-year interval leaves the 200-year octave untouched (`sinc` 0.995) and erases the 1.6-year one
  (0.045).
* Knots: the mean of a tent over an interval, from its piecewise-quadratic antiderivative, with the
  clamped tails outside the grid added exactly.

At width 0 both reduce to the point encoding, bit for bit, so one code path serves both. Inside one knot
gap the tent is affine, so the average over an interval **is** its value at the midpoint — the integral is
not an approximation there, which is also where float32 would lose the answer to cancellation (a day is
0.0027 years), so the interval arithmetic runs in float64. Both closed forms are checked against numerical
quadrature of the same functions, to 1e-5 in float32 and 2e-14 in float64.

## What the encodings look like, before any training

`python scripts/mvgen/date_encoding_report.py` (no GPU, no checkpoint, about a second):

```
what        features   move 2y  move 10y   jitter   order   alias   fire/ctrl    pc6   width 1y   width 10y
-----------------------------------------------------------------------------------------------------------
fourier           17     3.124     3.936    0.794    0.67    0.53      1.0000   0.43      0.203       0.715
knots/hat         20     0.266     0.977    0.272    0.60    0.00      1.0000   0.48      0.031       0.306
knots/ramp        19     0.193     0.812    0.237    1.00    0.45      1.0000   0.95      0.008       0.079
```

* **jitter** (a 2-year move over a 10-year move): the Fourier features are 0.79 of the way there before
  the MLP has done anything, which is where ms1's measured 0.5 in the renders comes from. Inside a decade
  the knots are exactly proportional to the gap (2 years is 0.4 of 5 years, to 1e-4).
* **order**: the ramp basis orders every triple of years; the tent basis does not, *by design* (past one
  spacing two dates share no feature, so their distance saturates). On a trained embedding this score is
  the one that means something.
* **alias**: knots cannot alias two years inside the grid at all. The Fourier row is 0.53 inside the grid
  and 0.89 for 2200 against 2000.
* **fire/ctrl** is 1 for both encodings, as it must be: no encoding *reads* the fire. But run the same
  measurement through an MLP with random weights and the Fourier encoding gives **1.3 to 1.8** while the
  knots give **0.96 to 1.01** (`tests/test_date_arms.py`). The leak does not need to be learned; the
  features hand it over.

The same command on a run's checkpoints measures the trained embedding, and the numbers are the ones the
plan quotes for ms1, so a report on ms1 is a check of this code against that measurement and a report on
an arm is the comparison:

```
python scripts/mvgen/date_encoding_report.py \
    --checkpoint data/experiments/mvgen/multi/ms1/checkpoints/step_360000.pt \
    --checkpoint data/experiments/mvgen/multi/armC/checkpoints/step_360000.pt \
    --out data/benchmark/date_checks/report.json
```

## Launching arm C

The arms start from one ms1 checkpoint and must equal it at their first step. A new encoding gives the
date MLP a different number of inputs, so its trained weights do not fit and the run cannot simply resume.
`scripts/mvgen/fork_date_arm.py` writes the starting checkpoint explicitly: the LoRA and appearance
weights are copied, the date module is built fresh (and is therefore exactly zero), the appearance
statistics, the step and the dataset record are kept, and the optimiser state is deliberately not carried,
because all four arms start with a fresh optimiser and schedule.

```bash
# 1. the arm's starting checkpoint (seconds, no GPU)
python scripts/mvgen/fork_date_arm.py \
    --checkpoint data/experiments/mvgen/multi/ms1/checkpoints/latest.pt \
    --out data/experiments/mvgen/multi/armC/init.pt \
    --date-encoding knots --record data/experiments/mvgen/multi/armC/fork.json

# 2. the gate: 2,000 steps, the probe must move and step 0 must equal ms1
python scripts/mvgen/train_multi.py --run-dir data/experiments/mvgen/multi/armC_gate \
    --scenes-file data/multiscene_plan/scenes_train_ms1.txt --look \
    --init-from data/experiments/mvgen/multi/armC/init.pt \
    --date-encoding knots --date-interval integrate --steps 2000 --probe-every 500

# 3. the control, for the same number of steps, with ms1's own settings and no fork
python scripts/mvgen/train_multi.py --run-dir data/experiments/mvgen/multi/control \
    --scenes-file data/multiscene_plan/scenes_train_ms1.txt --look \
    --init-from data/experiments/mvgen/multi/ms1/checkpoints/latest.pt --steps 50000
```

The trainer refuses a launch whose date settings are not the ones the fork was written for, so a
mismatch costs a second rather than a four-GPU job. `--date-interval integrate` is a separate flag from
the encoding: to tell the two factors apart, run knots with `draw` and knots with `integrate`, or
Fourier with `integrate`, as the GPU budget allows.

## What would make us drop it

The decision rule is the plan's: an arm is kept if it increases the wrong-date cost on Notre-Dame and the
date gap on the iconic set by at least two standard errors over the control, passes the quality guard (no
worse than 0.2 dB PSNR or 0.01 LPIPS on the NSC benchmark) and passes the null check (two modern dates at
an unchanged place must not change the building more than in the control). Arm C has two specific ways to
fail that the others do not:

1. **The fire goes.** Notre-Dame's edge is April 2019, and the knots cannot represent anything sharper
   than a decade, so the fire-state flip may fall from its +5.00 logits. If the flip drops and nothing on
   the held-out places improves, arm C is wrong and the right answer is a hybrid: knots for what is shared
   between places, and a sharp per-place signal from the references (arm A's time gaps).
2. **Nothing changes.** If the jitter and the leak were never what held the held-out places back, arm C
   will look like the control on every measurement. That is also an answer, and it is worth one 14-hour
   run to have it, because every later arm is built on top of this encoding.

## Where the code is

| What | Where |
|---|---|
| The encodings, as pure functions, with the closed forms | `src/timemachine/conditioning/era_encoding.py` |
| The date module (`DateFeatureEmbedding`), unchanged parameter names | the same file; `timemachine.mvgen.date.DateEmbedding` is it under its old name |
| Interval widths from a view table's date intervals | `src/timemachine/conditioning/date_views.py` (`interval_widths`) |
| Reading, measuring and forking a run's date module | `src/timemachine/mvgen/date_arms.py` |
| The measurements as a command | `scripts/mvgen/date_encoding_report.py` |
| The arm's starting checkpoint | `scripts/mvgen/fork_date_arm.py` |
| Tests that need nothing but torch | `tests/test_era_encoding.py` (83), `tests/test_date_arms.py` (47) |
| Tests that need MVGenMaster | `tests/test_mvgen_date_encoding.py` (19), and three in `tests/test_mvgen_step.py` |
