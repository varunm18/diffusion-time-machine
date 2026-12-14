# Diffusion Time Machine: results

We fine-tune [MVGenMaster](https://github.com/ewrfcas/MVGenMaster) (multi-view diffusion: 3 input photos → new views)
so that it also takes a **capture date** per view, and a per-view **appearance code** (the color and tone of the print:
black-and-white, sepia, color), computed from each photo with no training. Asked for a date, the model should draw
the place **as it was then**; the appearance code separates "what the place looked like" from "what the photo looks like".

The main model, **ms1**, is trained on **118 landmarks at once** (about 29,000 dated, posed photos from Wikimedia
Commons via MegaScenes, from 1845 to the 2020s) with LoRA adapters, a date embedding and a appearance embedding added to the timestep
embedding. 11 more landmarks are **held out** (never trained on), and so are 10% of the photos of every training
landmark. Dataset statistics: [`dataset_report.html`](dataset_report.html) (open it in a browser).

Code: `scripts/mvgen/train_multi.py` (training), `src/timemachine/mvgen/` (model, data, evaluation),
`scripts/mvgen/render_path.py` and `scripts/mvgen/render.py` (rendering), `scripts/mvgen/eval_dates.py` (evaluation).
Running notes: [`docs/findings.md`](../docs/findings.md).

## 1. One camera path, two dates: Notre-Dame before and after the 2019 fire

![Notre-Dame, 2016 vs 2021](figures/notre_dame_apse_2016_vs_2021.gif)

Input: three real photos of the east end, all from **before** the fire (2010, 2017, 2016):

![inputs](figures/nd_apse_refs.jpg)

The model generates 21 new views along a smooth path between the inputs' cameras, all in one pass, once at the date
**2016** (left: spire and lead roof) and once at **2021** (right: roof gone, scaffolding over the crossing). Cameras,
noise and appearance code are identical; only the date changes. Frames are consistent across the path (towers, buttresses,
windows, trees stay in place). Every second frame:

| 2016 | ![2016](figures/nd_apse_2016.jpg) |
|---|---|
| **2021** | ![2021](figures/nd_apse_2021.jpg) |

Frames and cameras (for 3D reconstruction):
[`data/experiments/mvgen/multi/ms1/notre_dame_apse_path.tar.gz`](../data/experiments/mvgen/multi/ms1/notre_dame_apse_path.tar.gz)
(checkpoint step 135,000; README inside). Limitation: at the date 1850 (before the spire was built in 1859) the model
also draws the after-fire state; it has learned "spire or no spire", not the earlier state.

## 1a. Traffic disappears down the Avenue de l'Opéra, a place the model never saw: 2015, 1930, 1900

![Avenue de l'Opéra 2015, 1930, 1900](figures/avenue_opera_2015_1930_1900.gif)

Input: three photos taken on 7 September 2016 down the Avenue de l'Opéra in Paris, toward the Opéra Garnier, full of
traffic. Neither the Garnier nor the avenue is in training.

![inputs](figures/avenue_opera_inputs.jpg)

The model draws 21 new views along a camera path between the three input cameras, one pass per date. All three dates
share the cameras, the noise and the appearance code (the first input's), so only the date differs.
- 2015: traffic (cars, an SUV), color, the green dome.
- 1930: much less traffic (one small boxy vehicle), pedestrians.
- 1900: the avenue empty of cars, in black and white. At 1900 the date overrides the color appearance code.

The views are consistent enough for AnySplat 3D Gaussians at every date (input frames re-rendered at 17–18 dB). Model:
ms2 (177 training places), step 200,000, seed 1; guidance 3 against a date-free branch. Found by a search over
car-filled inputs (`data/experiments/mvgen/multi/ms2/search_samelook_1900/`). Videos and fly-throughs:
`data/experiments/mvgen/multi/ms1/share/avenue_opera_2015_1930_1900_ms2/`.

## 1b. The same on a landmark the model never saw: the Opéra Garnier, 2015 and 1890

![Opéra Garnier, 2015 vs 1890](figures/garnier_2015_vs_1890_print.gif)

Input: three modern photos of the Place de l'Opéra (2008, 2022, 2006), none of the Garnier ever trained on:

![inputs](figures/garnier_path_inputs.jpg)

21 new views along a camera path between their cameras, one pass per date, same cameras and noise. 2015: the square full
of people, in color (green dome, gilded statues). 1890: the square empty, the dome dark; shown with the appearance code of a
real 1885 print of the Garnier (date and appearance are separate inputs; with the 2015 appearance code the 1890 views come out
monochrome, `garnier_2015_vs_1890.*`). Date guidance 3 against a date-free branch. On places it never saw, the model
changes street life and the photograph, not the building itself (contrast with Notre-Dame, which it trained on).
Videos: `data/experiments/mvgen/multi/ms1/share/garnier/`.

**Traffic comes and goes, with the same appearance code at both dates (2026-11-29, ms2).** ms2 is ms1 continued with 59 more
places (177 in all); the Garnier is held out of both. Inputs: three 2012 photos of the facade from the Place de l'Opéra,
one with a bus in front:

![inputs](figures/garnier_traffic_inputs.jpg)

![Opéra Garnier, 2015 vs 1900, same appearance](figures/garnier_traffic_2015_vs_1900.gif)

The two dates share the cameras, the noise and the appearance code (the first input's); only the date differs.
- 2015: buses (a teal Paris bus, a white minibus, a coach), a crowd, French flags on the roof, gilded statues.
- 1900: the buses, the crowd and the flags are gone, the statues are no longer gilded, and the image is nearly black and
  white.

The vehicles are consistent enough across the 21 frames for AnySplat to place them in 3D. With ms1 on the same inputs,
2015 has the crowd and the flags but no buses. At 1930 (ms2) the buses stay, as they did in Paris. Videos:
`data/experiments/mvgen/multi/ms1/share/garnier_traffic_2015_vs_1900_ms2/`.

## 1c. Back to the future on landmarks the model never saw: old photos in, 2015 out

Three OLD photos of a held-out landmark are the only input; the model draws new views (a short sideways camera move
around the first input's camera) at the old date and at 2015. The 2015 views get the appearance code of a real modern photo
of the place; the old ones the inputs' appearance. Same cameras and noise for both.

**Opéra Garnier, from three prints of the 1870s and about 1900** (2026-11-29). The camera path runs between the prints'
cameras. 1876: a sepia print. 2015: color, a green copper dome, a blue sky and a crowd in front, with the facade laid out
as in the prints. This is consistent along the path: AnySplat turns each date's 21 frames into clean 3D Gaussians (input
frames re-rendered at 20–21 dB).

![inputs](figures/garnier_btf_inputs.jpg)

![Opéra Garnier 1876 vs 2015](figures/garnier_1876_vs_2015.gif)

What the date does and what the appearance does (same inputs, cameras and noise):

![date vs appearance](figures/garnier_btf_date_vs_look.jpg)

- Date 1876 with the modern appearance: still black and white. At this distance in time the date decides "old photograph".
- Date 2015 with the print's appearance: the print's border goes and the image lightens, but it stays sepia, with no green dome
  and no crowd.
- So the colors come with the modern appearance code; the crowd needs both date 2015 and a modern appearance.

**Sydney Harbour Bridge, from three 1930s photos** (1930s, 1931, 1932). 1935: the harbour with ferries and small
boats, black and white. 2015: clean color views of the bridge, the old ferries gone.

![inputs](figures/sydney_btf_inputs.jpg)

![Sydney 1935 vs 2015](figures/sydney_1935_vs_2015.gif)

**Vilnius Cathedral, from three prints of 1903 and 1912.** 1912: a monochrome print. 2015: the facade in color under a
blue sky.

![inputs](figures/vilnius_btf_inputs.jpg)

![Vilnius 1912 vs 2015](figures/vilnius_1912_vs_2015.gif)

Videos and AnySplat fly-throughs: `data/experiments/mvgen/multi/ms1/share/{garnier,sydney,vilnius}_back_to_the_future/`.
The reverse (modern photos full of cars, back in time) is harder. ms1 rarely draws vehicles in new views at any date.
ms2 does draw buses at 2015 and removes them at 1900 (section 1b), but not at 1930.

## 2. The date controls the spire on held-out Notre-Dame photos (step 100,000)

Each column is one camera whose photo was held out of training; rows are the real photo and the model's renders from the
same three input photos and noise, at different dates.

Pre-fire views, from pre-fire inputs (rows: real photo, true date, a date after the fire, an old date). Columns 2, 4, 6:
the spire disappears and scaffolding appears when only the date moves past April 2019; columns 1 and 5 show parts the
fire did not touch, and they do not change:

![pre-fire views](figures/nd100k_prefire.jpg)

After-fire views, from pre-fire inputs (rows: real photo, true date, a date before the fire). Columns 1, 2, 5: the spire is
rebuilt for a pre-fire date at cameras that only exist in after-fire photos:

![after-fire views](figures/nd100k_afterfire.jpg)

### Numbers (held-out Notre-Dame photos: 67 targets in 22 groups of photos taken by the same photographer on the same day)

| | ms1 10k | ms1 30k | ms1 60k | **ms1 100k** | Notre-Dame-only model (10k) | date only, no appearance code (10k) |
|---|---|---|---|---|---|---|
| Date flips the fire state (state classifier, logits; higher = stronger) | +0.08 | +0.70 | +2.17 | **+4.11** | +1.81 | +2.13 |
| Wrong date costs more inside the fire region than outside | +0.14% | +0.95% | +2.8% | **+5.7%** | +2.1% | |
| Date changes the photo's appearance (sd; lower = better) | +0.01 | +0.02 | +0.04 | +0.06 | +0.09 | +0.63 |
| PSNR with the target's own appearance code | 13.2 dB | 13.8 dB | 14.2 dB | **14.4 dB** | 14.0 dB | |

The multi-landmark model beats the model trained on Notre-Dame alone, on Notre-Dame. The appearance code keeps the date from
learning the photo's tone (black-and-white, sepia): without it, a date swap shifts the appearance by +0.63 sd.

## 3. Landmarks the model never trained on

Top row: real photos; the first three are the only input, the last five are hidden from the model (it gets their camera,
date and appearance code). Bottom row: the model's renders. Step 50,000.

**Opéra Garnier, 1886–1896 views from photos of 1984–2017**, each in its target's print style:

![Opéra Garnier](figures/garnier.jpg)

**Sydney Harbour Bridge, 1930–1935 views from photos of 2006–2016**:

![Sydney Harbour Bridge](figures/sydney.jpg)

The same views with the appearance code of the leftmost input (2006) instead: the appearance code controls the photographic appearance
independently of the date. It also shows what the date still misses on unseen places: a modern skyline in 1930.

![Sydney, color appearance](figures/sydney_donor.jpg)

**Great Sphinx of Giza, 2006–2007 views from photos of 1860–1964**:

![Sphinx](figures/sphinx.jpg)

**Vilnius Cathedral, 1937 views from photos of 2013–2019.** A telling mistake: every render keeps the equestrian statue
that was only erected in 1996, copied from the modern inputs. On places it never saw, the date changes tone more than
buildings; Notre-Dame, with dense photos on both sides of a dated change, is where it learned to change the building.

![Vilnius](figures/vilnius.jpg)

## 4. A training landmark: the Royal Palace of Amsterdam (held-out photos)

Rows: real photos, then renders at the true date, at 1950 and at 2010. Second column: a camera on the National Monument
while it was being built (May 1955). At the true date and at 1950 the model draws an unfinished pillar, at 2010 the
finished monument.

![Royal Palace of Amsterdam](figures/amsterdam.jpg)

## 5. Back in time on a landmark the model never saw: traffic disappears at the Opéra Garnier

Input: three modern street photos full of cars (2003, 2016, 2017):

![inputs](figures/garnier_then_now_inputs.jpg)

Each column is a real modern photo held out with the whole landmark (top row), and the model's views at that photo's
camera, with the date set to the photo's own date, 1880, 1900 and 2030. Same inputs and cameras in every row. At 1880 and
1900 the cars, delivery trucks and the articulated bus are gone, and the square holds a few pedestrians in dark,
period-looking clothes. At 2030 it is full of pedestrians instead of traffic.

![Opéra Garnier then and now](figures/garnier_then_now.jpg)

Settings: ms1 step 205,000; date guidance amplified (classifier-free guidance 5 against a date-free unconditional
branch) with the targets' appearance code set to "color". At this strength the date also turns the old views black and white
(at normal guidance it barely changes this street), and the model empties the street rather than drawing carriages.

## 6. The future (dates the model has never seen)

The date enters the model as waves with periods of 200 years down to 1.6 years plus a linear term, and no training photo
is later than 2024. So future dates are extrapolation: the waves of 2030 repeat those of 1830 and 1930, and far-future
years push the linear term outside anything seen in training. What the model then draws is still telling.

A camera path around Notre-Dame's apse from the same three pre-fire photos as in section 1:
- 2023: scaffolding over the burnt crossing, as it really was (the spire was rebuilt inside scaffolding during 2023).
- 2500: the spire is back, the scene is overgrown, and the picture decays like an old damaged print.

The 13 generated frames as they are, 9 frames per second (a RIFE x8 interpolation looked worse and is kept in
`share/notre_dame_future_2023_vs_2500/rife_x8/`):

![Notre-Dame 2023 vs 2500](figures/notre_dame_future_2023_vs_2500.gif)

**The model has never seen the restored cathedral.** Its latest Notre-Dame training photos are from November 2023
(the new spire inside scaffolding, with cranes); nothing is from 2024 or later. The spire at 2500 is the one it saw in
photos from 1859 to 2019; the rebuilt spire is a copy of it.

At 2200 the model draws a new Gothic tower beside the cathedral but keeps the scaffolding. The date's periodic
features make 2200 look like 2000 (`figures/notre_dame_future_2023_2200_2500.gif`).

![Notre-Dame future grid](figures/notre_dame_future_grid.jpg)

The full range, 2023 to 5000 (5-frame paths, normal guidance): past about 2500 every landmark decays like a damaged
print, and at 5000 it dissolves into texture. In this run the spire also comes back at 2030, though not in every run.
This is not knowledge of the 2024 restoration, which no training photo shows: the periodic date features make 2030 look
like 1830 and 1930, when the spire stood.

| Notre-Dame | Arc de Triomphe (3000: blackened, like an ancient ruin) |
|---|---|
| ![Notre-Dame 2023-5000](figures/notre_dame_future_2023_5000.jpg) | ![Arc de Triomphe 2023-5000](figures/arc_de_triomphe_future_2023_5000.jpg) |

## 7. Benchmark against Neural Scene Chronology (sparse inputs, unseen targets)

12 view sets on 7 places, 57 scored targets. Each set has 3 input photos from one period and 5 targets from another,
none of them trained on. NSC is trained per set on the same 3 photos, and its appearance embedding is fitted to each
target's left half; ours gets the target's appearance code. Scored on the right half; mean ± SE over targets:

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Released MVGenMaster (no date) | 10.75 ± 0.22 | 0.373 ± 0.012 | 0.564 ± 0.013 |
| Ours, inputs' appearance | 11.43 ± 0.23 | 0.402 ± 0.014 | 0.541 ± 0.014 |
| **Ours, target's appearance** | **14.17 ± 0.28** | **0.441 ± 0.015** | **0.436 ± 0.013** |
| NSC, target's embedding | 13.44 ± 0.21 | 0.356 ± 0.013 | 0.670 ± 0.012 |

With the target's appearance, ours is best on every measure, with inputs before or after the targets, on the right half or
the full frame. From three photos NSC renders blurry views. They match the target's average colors, which PSNR
rewards, but its SSIM and LPIPS are the worst of the four methods.

**Paired and clustered** (`python scripts/mvgen/benchmark_stats.py --benchmark data/benchmark/nsc --this
ours_own_look --against nsc released`; the table above is unpaired and pools 57 targets that come from 7 places,
see [`docs/report/statistics.md`](../docs/report/statistics.md)):

| Ours (target's appearance) against | PSNR | SSIM | LPIPS |
|---|---|---|---|
| NSC | +0.73 ± 0.37, wins 37/57 | +0.085 ± 0.027, wins 49/57 | −0.234 ± 0.036, wins 56/57 |
| Released MVGenMaster | +3.42 ± 0.32, wins 53/57 | +0.069 ± 0.007, wins 53/57 | −0.128 ± 0.013, wins 55/57 |

Against the released model the gap is large and it replicates on the iconic benchmark (+2.55 ± 0.51 dB,
−0.111 ± 0.011 LPIPS over 55 targets on 5 places). Against NSC the perceptual measures carry the result; PSNR is
about two standard errors and a bare majority of targets, and ranges from +0.40 to +0.89 depending on which place
is left out. So the fair statement is "better by the perceptual measures and on most targets", not "better on
every measure".

![Examples: ground truth, ours, NSC](figures/nsc_examples.jpg)

Eight unseen targets from six places (ground truth, ours with the target's appearance, NSC with its fitted target embedding).

![Notre-Dame benchmark set](figures/bench_notre_dame_mod_aft.jpg)

Notre-Dame, pre-fire inputs and after-fire targets: the released model keeps the spire, ours draws the burnt roof and
scaffolding, and NSC gives a blurry ghost with the spire.

![Opéra Garnier benchmark set](figures/bench_garnier_p0.jpg)

All sets: `data/benchmark/nsc/figures/`; scores: `data/benchmark/nsc/scores_{right,full}.{json,md}`.

## 8. Appearance only: changing the colors of the appearance code, not the date

![appearance edits](figures/appearance_edit_notre_dame.jpg)

One photo of Notre-Dame (2010) is given as all three references, and the model re-renders it at the same camera and the
same date. Only the target's appearance code changes (swatches in the corners show the colors asked for):
- sky set to orange;
- vegetation set to dark autumn brown;
- sky and vegetation together.

Two settings are needed:
- the image's overall mean color moves with the edit;
- appearance guidance: the unconditional half of the guidance batch gets the photo's own appearance, with guidance 2.5, so guidance
  amplifies only the edit. This is an inference option the model was not trained with.

The appearance code changes how the photograph looks and leaves the content and the date alone. Class edits are only partly local:
- an orange sky also warms the stone and the trees, like real sunset light;
- the trees edit is the most local.

Images and notes: `data/experiments/mvgen/multi/ms1/share/appearance_edit_notre_dame/`.

## 9. For the slides

**Why MVGenMaster and not SEVA.** Neither model fine-tuned (every SEVA fine-tune we have predates the 2026-11-19
precision fix, so it shows our bug, not SEVA). SEVA runs as its authors run it: 21 frames (the 8 views padded by
repeating the last), 576 px, guidance 2. The same three 2017 photos of Notre-Dame's west front (different light,
exposure and zoom; one a close-up of the rose window), the same target cameras and seed: SEVA's views are smeared and
drift to other buildings, MVGenMaster's are sharp and right (9.8 vs 13.5 dB, mean of 2 seeds). Over 7 Notre-Dame sets
MVGenMaster averages 12.0 dB and SEVA 11.1: clearly higher on 4 (easy0, easy2, the fire probe, old photos → modern
targets), tied on 2, lower on 1 (easy3). (`scripts/seva/seva_on_sample.py --frames 21`, `scripts/seva/seva_vs_mvgen_figure.py`;
renders in `data/experiments/seva/nvs_test21/`.)

![SEVA vs MVGenMaster](figures/seva_vs_mvgenmaster_easy0.jpg)

Mixed eras (modern close-ups of the portal statues in, 1876–1896 prints of the whole portal as targets; ill-posed for
both, since no input shows the portal): SEVA's stone melts into streaks, MVGenMaster draws a crisp, wrong portal.

![SEVA vs MVGenMaster, modern inputs, old targets](figures/seva_vs_mvgenmaster_modern_to_old.jpg)

**The quantitative result**: `paper/figures/pdf/results_table.pdf` (section 7, right half, grouped by whether the
method gets the target's appearance).

**Great Sphinx grid** (section 7's grid without the title or the inputs'-appearance row):

![Great Sphinx](figures/sphinx_slides.jpg)

