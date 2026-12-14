# Testing and Validation

We checked the work at four levels:

1. **Unit tests** of every unit of code, run on CPU in seconds.
2. **Gate checks** on the GPU with the real released model, before any training run.
3. **Checks of the data**: dates, poses, depth and hold-outs.
4. **Evaluation of the trained model** on photos and places it never saw, against baselines.

## 1. Unit tests

**All 157 code files have unit tests:** 2,710 test functions in 129 test files. With parametrised cases that is
3,756 test runs, and all pass (final run, 2026-12-13): 2,325 in the core environment, 1,378 in MVGenMaster's,
and 53 in the 3D-visualization environment. **Line coverage is 91% overall:**

| Code | Lines | Covered |
|---|---|---|
| The method (`src/timemachine/mvgen`) | 4,490 | 97.8% |
| Rest of the package: conditioning, dating, MegaScenes, posing, data, eval, analysis | 2,646 | 95.6-100% |
| Scripts (`scripts/`) | 7,486 | 95.6% |
| 3D visualization (`src/viz`) | 714 | 84.3% |
| First backbone, SEVA (`src/timemachine/seva`) | 1,066 | 70.9% |
| First data-pipeline prototype (`data_pipeline/`) | 591 | 68.5% |
| Paper figure drawing (`paper/figures`) | 627 | 31.4% |

The lines left uncovered are mostly:
- code that needs a GPU or several GPUs (`path_splats.py`'s `main`; the multi-rank branches of `train_multi.py`,
  which is otherwise at 93%);
- the SEVA training loop;
- the coordinates of the two paper figures;
- each script's `if __name__ == "__main__"` line.

- **One unit = one Python file.** Every file of the package, the scripts, the paper-figure code and the earlier
  prototypes is listed in [`tests/UNITS.md`](../../tests/UNITS.md) with the test files that exercise it, written by
  `tests/unit_map.py`.
- **Fine-grained.** Each test checks one behaviour, and its name states it, for example
  `test_a_resumed_run_continues_each_ranks_stream_where_it_stopped`. Edge cases and refused inputs have their own
  tests, with the error message checked.
- **No GPU, network, weights or data.** Inputs are small and synthetic:
  - Hand-built view tables, and 24-view stand-in scene folders with tiny images and depth maps.
  - A stand-in UNet built from MVGenMaster's own ResNet blocks, with a fake VAE and sampling pipeline.
  - Commons pages saved as fixtures.
  - The network clients (Commons, S3, Weights & Biases, the vision-language judge) and the large models (Depth-Pro,
    SegFormer, VGGT, LoFTR, DINOv2, RIFE, AnySplat) are replaced by fakes, so the tests exercise our logic around
    them.
- **How to run:** `bash tests/run_all.sh` runs every test in both environments (`COVERAGE=1` adds line coverage).
  [`tests/README.md`](../../tests/README.md) explains the conventions.

What the unit tests pin down, by area (examples, not the full list):

| Area | Behaviours tested |
|---|---|
| Conditioning (`mvgen/date.py`, `model.py`) | **Exact no-op at step 0.** Fp32 and bf16 outputs equal the released model's; removing the hooks restores it. |
| | Each view gets its own date and look; both guidance halves get the same date, or "unknown" when asked. |
| | Gradients are identical with and without gradient checkpointing. |
| | LoRA and adapter weights survive a checkpoint round trip. A checkpoint with other adapter settings is refused. |
| Training step and trainer (`step.py`, `trainer.py`) | The loss equals a hand-built copy of the authors' training step. Dates are drawn inside their intervals. |
| | The date, look, LoRA, noise and view-set draws each come from their own generator, so arms are comparable. |
| | Resume is exact, and a resume on another dataset, precision or settings is refused. |
| | No autocast is left open around the conditioning in bf16. |
| Data and sampler (`data.py`, `multiscene.py`) | Targets share a date group and never straddle a period edge. References see every target. |
| | Cameras and depth are scaled consistently. Hold-outs never reach training. |
| | Scene shares are √size with a fixed Notre-Dame share. The old-anchor weights are right. |
| | Every rank's sample stream is disjoint and is continued exactly on resume. |
| | Gradients are averaged across ranks and put back in their shapes. |
| Appearance code (`look.py`) | The code's arithmetic and its standardisation. The grey and sepia conversions. |
| | Donors are matched by tone, then sky, then season. Look files are tied to their view table. |
| Evaluation (`probes.py`, `evaluation.py`, `readout.py`, benchmark scripts) | True, swapped and unknown dates on identical noise. Inside and outside the changed region. |
| | PSNR, SSIM and LPIPS, with right-half scoring and mean ± SE. The read-out fit. |
| Dating (`dating/`) | Each evidence source (EXIF, date fields, categories, titles, text) gives the right interval. Conflicts are resolved. |
| | The medium is classified, on real Commons pages. |
| Posing (`posing/`) | Umeyama and RANSAC similarity fits, rotation-first alignment, PnP on COLMAP points, farthest-point batches. |
| MegaScenes access, census, splits, metrics | Index and metadata parsing with the network faked, era counts and gates, splits without near-duplicate leaks. |
| Scripts | Each script's own functions and its `main` wiring, with its heavy calls replaced. |

**Bugs the unit tests found, all fixed and each now covered by a test:**

- **`--init-from` crash.** `train_multi.py --init-from` would have stopped with a `NameError`: a helper it calls
  was never imported. Starting an arm from another run's checkpoint takes this path.
- **Crashes on empty input:**
  - `data/images.py`: downloading a view table where every download failed.
  - `scripts/data/census.py`: a census where no scene has a large enough COLMAP model.
  - `iconic/add_posed_views.py`: nothing new to add.
  - `iconic/summarize.py`: no place matched yet.
  - `nsc/benchmark_to_nsc.py`: a workspace folder that does not exist yet.
- **`data_pipeline/find_scene.py`.** The search was documented as case-insensitive, but counted images
  case-sensitively.
- **Wrong test expectations.** Three era-encoding tests expected the wrong result; the code was right.
  - A piecewise-linear encoding averaged over an interval inside one segment equals its midpoint value.
  - Views with different inputs differ even when all their dates are unknown.
  - One test passed the same argument twice.

**Known limitations, left as they are** (documented by tests where possible):
- **Changing them would alter past results:**
  - `render_path.py` splits leftover frames by segment length, so near-ties can give uneven camera speed.
  - `vet/build_pairs.py` can give two control pairs the same id. Changing the ids would break resuming existing
    judgements.
- **Edge cases of one-off tools:** fewer than 3 modern photos in `iconic/match.py`, an empty point set in
  `nsc/scene_to_nsc.py`, and an endless loop in `seva/export_nvs_samples.py` when no year has 8 close views.
- **Needs a GPU:** `recon/path_splats.py`'s `main` (CUDA only), so that file is at 69% line coverage.

## 2. Gate checks with the real model (GPU)

These needed the released weights and a GPU, so they are scripts rather than unit tests. Each one ran before the
training it guarded.

- **Gradient precision** (`scripts/mvgen/grad_precision.py`):
  - MVGenMaster's training gradient in bf16 has cosine 0.998–1.000 with the fp32 gradient at every noise level.
  - Fp16 without a gradient scaler reaches only 0.77–0.82.
  - The same check on SEVA gave about 0, which was the root cause found by the
    [pipeline audit](../audit_2026-11-19.md): every earlier SEVA fine-tune had trained on rounding noise.
- **The training step matches the authors'** (`scripts/mvgen/check_step.py`): the same loss as a hand-built copy
  of MVGenMaster's step at five noise levels, within 0.3%.
- **Identity at step 0**: the adapted model equals the released one, and true, swapped and unknown dates give the
  same loss.
- **TF32 refused** (`assert_exact_matmul`): MVGenMaster's depth warps are fp32 matrix products, so the training,
  rendering and evaluation scripts refuse to run if TF32 could round them.
- **Data-parallel smoke test**: two ranks on one GPU, communicating through gloo (`DTM_DDP_SAME_GPU=1`).
  - The ranks stayed in sync with normal losses and probes, and checkpoints saved and resumed.
  - During the real runs, every log line checks that the ranks' weights still agree, and stops the run if not.
- **Released-model choices** (`baseline_choices.py`): which scene scale and domain label the released model prefers
  on our views, measured before we fixed them.

## 3. Checks of the data

- **Dates.** Our parser and a teammate's independent parser (`data_pipeline/`) were compared on the 4,587 Taj Mahal
  photos both could date:
  - 99.2% agree within 2 years and 100% within 10 years.
  - The era split is identical except for one photo.
  - About 40 posed old photos were spot-checked by eye, and Notre-Dame's misdated photos were fixed by hand
    (`configs/notre_dame_date_fixes.json`).
- **Poses of old photos.** VGGT-Omega re-posed the 107 old Notre-Dame photos whose COLMAP poses are known.
  - All were placed: median rotation error 2.4°, 94% within 10°, median position error 0.21 scene widths.
  - A visual check of the "confident" new poses found interiors and book pages placed consistently wrong. That led
    to content and geometric filters before any such pose was used.
- **Depth.** Depth-Pro scaled to each view's COLMAP points agrees with them to 2–3% (median). A view whose depth
  disagrees is never used as a reference. A panorama with non-positive depth is detected and skipped.
- **Hold-outs.**
  - Notre-Dame holds out whole groups of photos taken by the same photographer on the same day, so near-duplicates
    cannot leak across the split.
  - Every new scene folder is checked against the photos an existing run holds out (`mark_heldout_leaks.py`).
  - The held-out landmarks are absent from every training list.
- **Dataset statistics**: `results/dataset_report.html` (views per era, per scene, per medium).

## 3a. Checks of what the write-up says

The benchmark's comparisons and the numbers the documents quote are checked by code, not by eye
([`docs/report/statistics.md`](../statistics.md)).

- **The comparison is paired and clustered.** `scripts/mvgen/benchmark_stats.py` recomputes every
  method-against-method difference from the per-target scores, with the standard error clustered by
  place, a BCa cluster bootstrap, an exact sign test and Holm's adjustment over the table. Running
  it at `--level target --level set --level place` shows how much the pooled standard error in the
  score files understates a comparison (PSNR, ours against NSC: 0.23 pooled, 0.37 by place).
- **Every quoted number is tied to its data.** `data/report/claims.json` records 32 claims --- the
  table in `results/README.md` section 7, the paired differences and win counts behind it, the two
  iconic replications, and the size of each benchmark --- each with the file and computation it came
  from. `python scripts/report/check_claims.py` exits non-zero if the data no longer gives the
  recorded value, or if a document that quotes it no longer contains it.
- **The same check runs as a test.** `tests/test_eval_claims.py` fails if a benchmark is re-scored
  and the write-up is not updated, so the suite catches it before a reader does.

## 4. Evaluation of the trained model

All on photos, or whole landmarks, that no run trained on. Numbers are in [`results/README.md`](../../results/README.md).

- **During training** (every 2,000 steps): the loss on held-out and training view sets of Notre-Dame with the true
  date, a date from another period, and an unknown date, all on identical noise.
  - The gap "wrong date costs more" grew steadily through training.
  - Every run's curves are in its `log.jsonl` (`wandb_sync.py` mirrors them to Weights & Biases).
- **Does the date control what changed?** Held-out Notre-Dame photos, 67 targets in 22 photographer-day groups,
  ms1 at step 100,000:
  - A date across the 2019 fire flips the fire state seen by a colour-blind read-out by +4.11 logits. The
    Notre-Dame-only model reaches +1.81.
  - A wrong date costs 5.7% more loss inside the fire region than outside.
  - The date barely changes the photo's appearance (+0.06 sd). Without the appearance code it changes it by
    +0.63 sd, which is why the code was added.
- **Benchmark against Neural Scene Chronology and the released model**: 12 view sets, 7 places, 57 unseen targets,
  inputs from one period and targets from another, scored on the right half (NSC fits its appearance on the left
  half). Mean ± SE over targets:

  | Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
  |---|---|---|---|
  | Released MVGenMaster | 10.75 ± 0.22 | 0.373 ± 0.012 | 0.564 ± 0.013 |
  | NSC (per-target embedding) | 13.44 ± 0.21 | 0.356 ± 0.013 | 0.670 ± 0.012 |
  | Ours (target's appearance) | **14.17 ± 0.28** | **0.441 ± 0.015** | **0.436 ± 0.013** |

  Ours is best on every measure, with inputs before or after the targets, on the right half or the full frame.
- **Unseen landmarks across eras**, reviewed by eye: the Opéra Garnier and the Avenue de l'Opéra (traffic disappears
  back to 1900), the Sphinx (old prints in, a modern view out), and Notre-Dame along camera paths at several dates.
- **Failure cases we measured**:
  - **Year-scale jitter.** Moving the date by 2 years changes a render about half as much as 10 years.
  - **Leakage.** Notre-Dame's fire edge leaks as small changes of detail to places unrelated to the fire.
  - **Aliasing.** 2200 renders like 2000.
  - **No modernising with an old look.** Rendering forward in time with an old photo's look does not modernise the
    place.

  These motivated the era-knot encoding (`docs/date_encoding.md`), which has its own measurements and tests.
