# How the benchmark numbers are compared

*Code: `src/timemachine/eval/stats.py`, `src/timemachine/eval/benchmark.py`,
`scripts/mvgen/benchmark_stats.py`. Claim checking: `src/timemachine/eval/claims.py`,
`scripts/report/check_claims.py`, `data/report/claims.json`. Nothing here needs a GPU or the model;
every command runs on the committed JSON in about a second.*

## The problem with the table we had

`scripts/mvgen/benchmark_score.py` renders each method on each view set and writes, for every
method, the pooled mean of each metric with `sd / sqrt(targets)` beside it. `results/README.md`
section 7 and `paper/figures/build_figures.py` set those means side by side. That is the right
thing to print for one method and the wrong thing to compare two methods with, for two separate
reasons that pull in opposite directions.

**It is not paired.** Comparing `14.17 ± 0.28` with `13.44 ± 0.21` throws away the fact that both
numbers were measured on the same 57 targets. The targets differ enormously among themselves — a
clean modern facade against a scratched 1890 print — and that variation is common to both methods,
so it cancels in a per-target difference. On our data the paired standard error of the PSNR
difference is 0.23 where the unpaired one would be 0.35.

**It counts correlated targets as independent.** The 57 targets come from 12 view sets on **7
places**. Five targets of one set share the landmark, the camera path, the same three input
photographs, and often one photographer and one afternoon. `sd / sqrt(57)` assumes 57 independent
observations. Clustering the same paired differences by place puts the standard error back up to
0.37.

The two corrections have to be applied together: pairing alone overstates a result, clustering alone
understates it.

## What the comparison does now

```
python scripts/mvgen/benchmark_stats.py --benchmark data/benchmark/nsc \
    --this ours_own_look --against nsc released
```

Every number is computed on **per-target differences**, over the targets both methods scored, with
the independent unit set by `--level` (`place` by default, `set` and `target` available):

| Column | What it is |
|---|---|
| difference | the mean paired difference, in the metric's own units and sign, with a cluster-robust standard error (the sandwich estimator, the same one the training gates use) |
| 95% CI | a BCa interval from resampling **whole clusters**, not targets. With 7 places the normal approximation behind `mean ± 1.96 SE` is doing real work, and this says how much that matters |
| wins | targets where this method is better, of those where the two differ, with an exact two-sided binomial sign test. A mean can be carried by one target; "56 of 57" cannot |
| p (Holm) | the sign test's p-value, Holm-adjusted over every comparison in the run, because a reader scanning the table for the smallest number is running all of them at once |

`--leave-one-out` adds the difference recomputed with each place dropped in turn, which answers "is
this one landmark?" directly instead of by assumption. `--level target --level set --level place`
prints the same differences at all three and a small table of how the standard error grows, which is
the clearest way to see what the old table was assuming.

## What it says about our results

Against the released backbone the result is large and it replicates. On the NSC benchmark, with the
target's appearance code, we are **+3.42 ± 0.32 dB** PSNR and **−0.128 ± 0.013** LPIPS better, and on
the iconic benchmark (11 sets, 5 places, 55 targets, built independently from posed old photographs)
**+2.55 ± 0.51 dB** and **−0.111 ± 0.011**. Dropping any single place leaves the PSNR gap above
2.5 dB.

Against NSC the picture is split, and the split is the honest result:

| Metric | Paired difference (clustered by place) | Wins | z |
|---|---|---|---|
| LPIPS | −0.234 ± 0.036 | 56 of 57 | 6.5 |
| SSIM | +0.085 ± 0.027 | 49 of 57 | 3.1 |
| PSNR | +0.73 ± 0.37 | 37 of 57 | 2.0 |

The perceptual measures carry the result; PSNR is about two standard errors and a bare majority of
targets, and with one place dropped it ranges from +0.40 to +0.89. The qualitative behaviour
explains it: from three photographs NSC renders a blurry view whose average colours match the
target, which PSNR rewards and the perceptual measures punish. So the claim the write-up should make
is "better by the perceptual measures and by a per-target majority", not "better on every measure";
the unpaired table supported the second reading, and it should not have.

Without the target's appearance code our advantage over the released backbone largely disappears:
+0.68 ± 0.27 dB on the NSC benchmark and +0.46 ± 0.43 on the iconic one, the latter within noise.
The appearance code is not a convenience, it carries most of the measured advantage.

## Checking that the write-up still says what the data says

A final write-up is assembled over days from numbers produced over weeks. Every quoted number was
right when it was typed, and nothing notices when the data behind it moves. `data/report/claims.json`
records each quoted number with the file and computation it came from, and:

```
python scripts/report/check_claims.py            # non-zero exit if anything moved
python scripts/report/check_claims.py --update   # record what the data gives now
```

answers three questions: does the committed data still give the recorded value (`DRIFT`), does each
document that quotes it still contain it (`GONE`), and is the data there at all (`NODATA`). There are
32 claims: the twelve table entries of `results/README.md` section 7, the paired differences and win
counts behind the comparisons above, the two iconic replications, and the size of each benchmark.
`--update` rewrites the registry and prints what changed; it never runs by itself, so a change is a
diff to review beside the edits to the documents. `tests/test_eval_claims.py` runs the same check as
a test, so a re-scored benchmark that nobody has written up fails the suite.

## Choices worth knowing about

- **Place, not view set, is the default cluster.** Two sets of one landmark are one landmark. Using
  the view set gives slightly smaller errors (PSNR 0.38 against 0.37, SSIM 0.020 against 0.027) and
  would be defensible, but place is the unit a reader has in mind when they ask how many independent
  places the result rests on.
- **The sign test, not a t-test, is the p-value.** It needs no distributional assumption, it is
  exact, and it is the statement that survives a metric being on an arbitrary scale. The clustered
  standard error and the bootstrap interval are reported beside it.
- **Bootstrap endpoints are not claims.** They move with the seed, and a number that moves with the
  seed is not something a document should quote. The registry records means, standard errors and
  counts.
- **No SciPy in the statistics.** The normal CDF comes from `math.erf` and the binomial tail is
  summed exactly with `math.comb`; both are checked against SciPy in the tests where it is
  installed. A table should not fail to build because of a dependency.
