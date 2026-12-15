# Diffusion Time Machine

**Render a real place at a chosen date from a few photos.** Given three photos of a landmark, their cameras and their
capture dates, the model generates new views of the place, consistent with each other, *as it looked in a year we
ask for*: Notre-Dame with or without its spire, a Paris avenue with or without traffic, an opera house before and after
a century of change.

We fine-tune [MVGenMaster](https://github.com/ewrfcas/MVGenMaster), a multi-view diffusion model built on the
Stable Diffusion 2.1 U-Net, so that every view also takes **its capture date** and **its appearance code**
(24 color and tone statistics of the photo, such as black-and-white, sepia or color, and the mean color of the sky,
buildings and vegetation). The appearance code explains how the *photograph* looks, so the date has to explain how the
*place* looked. Training data: about 29,000 dated, posed photos of 118 landmarks from 1845 to the 2020s, which we
dated ourselves from Wikimedia Commons metadata (MegaScenes).

<p align="center"><img src="results/figures/notre_dame_apse_2016_vs_2021.gif" width="640"><br>
<em>Same three pre-fire photos, same cameras and noise; only the date differs. Left: 2016, with the spire.
Right: 2021, burnt roof under scaffolding. Notre-Dame is a training place; the inputs are from 2010 to 2017.</em></p>

**More results, with videos:** [`results/README.md`](results/README.md). **Running notes of everything we tried,
including what failed:** [`docs/findings.md`](docs/findings.md).

---

## Results at a glance

**Places the model never saw.** Three modern photos of the held-out Opéra Garnier in Paris, rendered along a camera
path at two dates with the same appearance code (left: 2015, with buses, a crowd and flags; right: 1900):

<p align="center"><img src="results/figures/garnier_traffic_2015_vs_1900.gif" width="640"></p>

**Benchmark against Neural Scene Chronology (NSC)** on 57 photos the model never trained on (12 view sets in 7 places;
inputs from one period, targets from another; scored on the right half of every target, since NSC fits its per-image
appearance embedding on the left half):

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| MVGenMaster (released) | 10.75 | 0.373 | 0.564 |
| NSC (per-target embedding) | 13.44 | 0.356 | 0.670 |
| **Ours** | **14.17** | **0.441** | **0.436** |

<p align="center"><img src="results/figures/sphinx_slides.jpg" width="760"><br>
<em>Great Sphinx, inputs from 1858, 1875 and 1964 (top), targets from 2013–2015. Released MVGenMaster keeps the old
prints' look; NSC, fit to three photos, smears; ours draws the place in the target's appearance.</em></p>

Typeset tables and figures for the paper and slides are in [`paper/figures/`](paper/figures) (PDFs and PNG previews).

---

## Method

<p align="center"><img src="paper/figures/previews/method.png" width="900"></p>

- **Backbone (frozen): MVGenMaster.** The references' latents and the noisy targets' latents go through the SD 2.1
  U-Net with multi-view self-attention. Its 3D priors (the references forward-warped into every target camera with
  Depth-Pro depth, Plücker rays, and a 3D position encoding) go through a small strided CNN and are added to the
  first features.
- **Date.** Each view's year `d` becomes `t = (d - 1900) / 100`, Fourier features `sin/cos(2^k π t)` for
  k = 0..7 plus `t` (17 numbers), and an MLP to 1280, added to the timestep embedding read by every ResBlock.
- **Appearance code.** 24 numbers per view, computed from the photo with no training: the image's mean color and
  spread, the mean color of five SegFormer class groups (sky, building, vegetation, ground, water) and the tone
  (gray, sepia or color). A second MLP adds it to the timestep embedding the same way.
- **Trained:** the two MLPs (0.67M parameters each) and LoRA adapters of rank 32 (10.3M). Their outputs start at zero,
  so at step 0 the model *is* MVGenMaster. Loss: MVGenMaster's v-prediction loss on the target views.
- **Inference:** one pass per date with the same cameras and noise. Up to 25 views along a camera path are consistent
  enough for a feed-forward 3D Gaussian splatting model (AnySplat) to build a fly-through at that date.

Code: [`src/timemachine/mvgen/`](src/timemachine/mvgen) (`date.py` the date and appearance embeddings, `model.py`
loading and adapters, `step.py` the training step, `data.py` view sets, `trainer.py`, `evaluation.py`).

## Data: dated, posed photos from MegaScenes

<p align="center"><img src="paper/figures/previews/data.png" width="900"></p>

MegaScenes gives Wikimedia Commons photos of ~425K places with COLMAP reconstructions, but no reliable dates. We:

1. **Date every photo** from its Commons metadata (EXIF, date fields, categories, titles), as an interval with a
   confidence, and label its medium (photo, postcard, painting, print...): [`src/timemachine/dating/`](src/timemachine/dating).
2. **Survey places** ("census"): photos per era, how many old photos are posed and linked to modern ones
   ([`docs/census/`](docs/census) for the 802 largest scenes; extended to 5,000 scenes in `data/`).
3. **Pose old photos** that COLMAP left out, into the modern reconstruction (VGGT-Omega + alignment):
   [`src/timemachine/posing/`](src/timemachine/posing).
4. **Build scene folders** for MVGenMaster: views, Depth-Pro depth scaled to the COLMAP points, co-visibility,
   appearance codes ([`scripts/mvgen/build_scene.py`](scripts/mvgen/build_scene.py),
   [`prepare_depth.py`](scripts/mvgen/prepare_depth.py), [`prepare_look.py`](scripts/mvgen/prepare_look.py)).

131 places selected (49 with at least 10 old photos COLMAP posed and linked to modern ones, 52 with fewer, 30
modern-only; every training view keeps its COLMAP pose: our own posing was used for the iconic test sets), 13 of them held
out entirely (11 could be built; ms1 trains on the other 118); a second run (ms2) adds 59 places (177 in training).

---

## Repository layout

```
src/timemachine/
  mvgen/          THE METHOD: date + appearance conditioning of MVGenMaster: model, training step, data,
                  multi-scene mixture, trainer, probes, evaluation, appearance codes, changed regions,
                  date-encoding arms, step profiling and throughput sweeps
  conditioning/   shared by both backbones: date encodings (Fourier, era knots) + embedding, LoRA, which views
                  see their date
  megascenes/     MegaScenes access: S3 bucket, index, Commons metadata, COLMAP models, poses
  dating/         Commons metadata -> date intervals and media (one parser per evidence source)
  analysis/       the census (era counts, posed counts, gates)
  posing/         posing old photos into modern COLMAP models (VGGT-Omega, retrieval, alignment)
  data/, eval/    single-scene datasets, hold-outs, splits, metrics
  seva/           the first backbone, date-conditioned Stable Virtual Camera (kept for reference)
scripts/
  mvgen/          training, rendering, evaluation, benchmark, camera paths, figures (the main entry points)
  data/           MegaScenes index, metadata/poses/dates per scene, census, VGGT posing, single-scene datasets
  nsc/            the Neural Scene Chronology baseline (sparse and dense)
  recon/          AnySplat 3D Gaussian fly-throughs of generated views
  vet/            vetting places for historical change (old/modern photo pairs, a vision-language judge)
  seva/           the SEVA backbone's scripts (baseline, training, probes)
slurm/            cluster job scripts (A6000 / H200)
configs/          probe and evaluation view sets, date fixes
tests/            unit tests for every unit of code (tests/UNITS.md maps them), run by tests/run_all.sh
paper/figures/    the method and data figures and the tables (TikZ, built by build_figures.py)
results/          result write-up with figures and videos
docs/             proposal, literature review, plans, findings log, census tables, audit
src/viz/, notebooks/, scripts/run_3d_pipeline.py, scripts/splat_mvgen_year.py
                  3D reconstruction and Gaussian splatting tools, Rerun viewer, Colab notebooks
data_pipeline/    the first date-parsing prototype
```

Guides: [`scripts/README.md`](scripts/README.md) lists every script by stage;
[`docs/report/project_structure.md`](docs/report/project_structure.md) shows how the pieces connect;
[`tests/README.md`](tests/README.md) explains the tests.

---

## Running it

The cluster scripts assume Slurm and GPUs (A6000 48 GB or H200); paths are relative to the repository root.

### 1. Our package and the data pipeline

```bash
uv venv --python 3.11 .venv
uv pip install -e ".[dev]"                      # timemachine + pytest
bash tests/run_all.sh                           # every unit test, in both environments (CPU, a few minutes)

python scripts/data/fetch_index.py              # MegaScenes index files + scene table (~310 MB, once)
python scripts/data/process_scenes.py --top 800 # per scene: Commons metadata, COLMAP poses, dates (cached)
python scripts/data/census.py                   # era counts, posed counts, gates -> data/tables/census_*.csv
sbatch slurm/census_cpu.sbatch                  # the same as a CPU job, for hundreds of scenes
```

Data goes to `data/` (git-ignored); set `TIMEMACHINE_DATA` to put it elsewhere.

### 2. MVGenMaster

MVGenMaster runs from its own checkout and environment, which we never edit:

```bash
git clone https://github.com/ewrfcas/MVGenMaster.git external/MVGenMaster
git -C external/MVGenMaster checkout 23ea32e
uv venv --python 3.10 external/MVGenMaster/.venv
uv pip install --python external/MVGenMaster/.venv -r external/MVGenMaster/requirements.txt
uv pip install --python external/MVGenMaster/.venv -e .        # timemachine, editable
# weights into external/MVGenMaster/check_points/: pretrained_model (MVGenMaster's release), depth_pro.pt,
# DUSt3R_ViTLarge_BaseDecoder_512_dpt.pth, and stable-diffusion-2-1 (VAE, UNet config, scheduler) from the
# Hugging Face mirror sd2-community/stable-diffusion-2-1 (the original repository is gone)
```

Tests of the method run in that environment, from its checkout (`tests/run_all.sh` does this):

```bash
cd external/MVGenMaster && .venv/bin/python -m pytest ../../tests/test_mvgen_*.py ../../tests/scripts/test_mvgen_*.py
```

### 3. Scene folders, training, rendering, evaluation

`slurm/mvgen_gpu.sbatch` runs a script on one A6000 inside the MVGenMaster checkout and environment (give it an
absolute script path):

```bash
# a scene folder: posed + dated views and images (then prepare_depth.py and prepare_look.py add depth and appearance)
SCRIPT=$PWD/scripts/mvgen/build_scene.py ARGS="--scene-id 195324 --out-root $PWD/data/datasets" sbatch slurm/mvgen_gpu.sbatch
# multi-scene training on one node (resumes from <RUN_DIR>/checkpoints/latest.pt)
RUN_DIR=$PWD/data/experiments/mvgen/multi/ms1 ARGS="--scenes-file $PWD/data/multiscene_plan/scenes_train_ms1.txt --look" \
    sbatch --gres=gpu:h200-sxm:4 slurm/mvgen_multi.sbatch
# a camera path through a place at several dates (one multi-view generation per date)
SCRIPT=$PWD/scripts/mvgen/render_path.py ARGS="--checkpoint <ckpt> --dataset <scene folder> --refs <3 views> \
    --dates 1876 2015 --frames 21 --out <dir>" sbatch slurm/mvgen_gpu.sbatch
# does the date matter where the place changed? (held-out photos, inside and outside the changed region)
SCRIPT=$PWD/scripts/mvgen/eval_dates.py ARGS="--help" sbatch slurm/mvgen_gpu.sbatch
# the benchmark: render every method, score (right half, as NSC fits on the left), comparison sheets
SCRIPT=$PWD/scripts/mvgen/benchmark_render.py ARGS="--sets $PWD/data/benchmark/nsc/sets.json --checkpoint <ckpt> \
    --out $PWD/data/benchmark/nsc" sbatch slurm/mvgen_gpu.sbatch
SCRIPT=$PWD/scripts/mvgen/benchmark_score.py ARGS="--root $PWD/data/benchmark/nsc --methods released ours \
    ours_own_look nsc --region right" sbatch slurm/mvgen_gpu.sbatch
.venv/bin/python scripts/mvgen/benchmark_grids.py --root data/benchmark/nsc
# 3D: AnySplat fly-through of the generated views (its own environment, external/recon_env)
external/recon_env/.venv/bin/python scripts/recon/anysplat_path.py --help
```

Every script documents its arguments (`--help`) and what it writes. The paper figures and tables are rebuilt with
`python paper/figures/make_assets.py && python paper/figures/build_figures.py` (TikZ, XeLaTeX).

### 4. Baselines

- **Released MVGenMaster:** `benchmark_render.py --methods released`.
- **Neural Scene Chronology** (per-scene NeRF with time and per-image appearance): `scripts/nsc/` converts view sets
  and scenes to its format, trains it (sparse: the same 3 photos; dense: all 983 Notre-Dame photos) and fits each
  target's appearance embedding on its left half (`nsc_fit_render.py`).

---

## The first backbone: Stable Virtual Camera (SEVA)

We started with [SEVA](https://github.com/Stability-AI/stable-virtual-camera) (date FiLM layers and LoRA on its
U-Net, `src/timemachine/seva/`, `scripts/seva/`). We moved to MVGenMaster on 2026-11-19:

- SEVA fragments on in-the-wild photos unless run with its native 21 frames, and even then it smears or drifts to
  other buildings on inconsistent inputs. On the same Notre-Dame view sets, untouched MVGenMaster scores 12.0 dB to
  SEVA's 11.1 (7 sets; [`results/figures/seva_vs_mvgenmaster_easy0.jpg`](results/figures/seva_vs_mvgenmaster_easy0.jpg)).
- MVGenMaster was trained on MegaScenes and draws its targets from depth-warped references, so geometry stays put
  and the conditioning only has to change what changed.
- A pipeline audit on that date also found that every SEVA fine-tune so far had trained in half precision on rounding
  noise ([`docs/audit_2026-11-19.md`](docs/audit_2026-11-19.md)); MVGenMaster's gradient was checked in bf16 before
  any training.

```bash
bash scripts/seva/setup_seva.sh                     # SEVA into external/ (once)
uv pip install -e ".[seva,plots]"
SCRIPT=scripts/seva/train_dated_seva.py ARGS="--dataset data/datasets/25512_model0 --run-name <run> \
    --probes configs/probes_notre_dame.json" sbatch slurm/seva_gpu.sbatch
```

---

## Other tools in this repository

### 3D reconstruction and Gaussian splatting

Reconstruct a scene from images (DUSt3R), train 3D Gaussian splats (MSplat on Apple Silicon, GSplat with CUDA) and
inspect them in Rerun; also per-year splats of generated views (`scripts/splat_mvgen_year.py`) and Colab notebooks
for AnySplat (`notebooks/`). Design notes: [`docs/visualization_pipeline.md`](docs/visualization_pipeline.md).

```bash
python scripts/run_3d_pipeline.py --image_dir data/sample_images/riverview --workspace data/workspaces/riverview \
  --view_reconstruction --splat --visualize          # --msplat (macOS) or --gsplat (CUDA)
```

```python
from src.viz import DUST3R, MSplat, GSplat, visualize
dust3r = DUST3R(); dust3r.run(image_dir="data/sample_images/riverview", output_workspace="workspace/riverview")
splatter = MSplat()   # or GSplat() with CUDA
splatter.train("workspace/riverview")
visualize("workspace/riverview")
```

### Text-to-image starting point

`generate.py` generates a historical-looking image from a text prompt with Stable Diffusion 1.5
(`python generate.py "A realistic historical photograph of the Eiffel Tower in winter, 1889" --output out.png`;
setup with `python -m pip install -r requirements.txt`).

## Documents

- [`docs/Time_Machine_Project_Proposal.pdf`](docs/Time_Machine_Project_Proposal.pdf): the proposal.
- [`docs/literature_review.md`](docs/literature_review.md): related work.
- [`docs/findings.md`](docs/findings.md): what we learned, in order, including failures and fixes.
- [`docs/mvgenmaster_time_plan.md`](docs/mvgenmaster_time_plan.md), [`docs/multiscene_plan.md`](docs/multiscene_plan.md):
  the plans for date-conditioned MVGenMaster and the multi-scene experiment.
- [`docs/audit_2026-11-19.md`](docs/audit_2026-11-19.md): the pipeline audit that led to the switch.
- [`docs/data_pipeline.md`](docs/data_pipeline.md): the dating pipeline in detail.
- [`docs/report/`](docs/report): the final report's project structure, deliverables, and testing and validation.
