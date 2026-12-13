# Project Structure

The repository is one Python package, `timemachine` (`src/timemachine`), with command-line scripts
around it (`scripts/`), cluster job files (`slurm/`), tests (`tests/`) and documents (`docs/`, `results/`,
`paper/`). The package holds the logic; a script parses arguments, calls the package and writes files.
MVGenMaster itself is the authors' code, cloned into `external/MVGenMaster` and never edited: our package
wraps it (adapters, conditioning hooks, data) from the outside.

```
diffusion-time-machine/
├── src/timemachine/            the package
│   ├── mvgen/                  THE METHOD: date- and appearance-conditioned MVGenMaster
│   │   ├── model.py            load the released model; attach LoRA, date and look adapters; checkpoints
│   │   ├── date.py             the conditioner: per-view date and look embeddings added to the timestep embedding
│   │   ├── data.py             a scene folder as training samples: co-visibility sampler, cameras, depth, hold-out
│   │   ├── multiscene.py       many scene folders as one numbered sample stream (shares, hold-outs, look statistics)
│   │   ├── step.py             one training step: MVGenMaster's v-prediction loss with dates and looks
│   │   ├── trainer.py          single-scene trainer: optimiser, EMA, resume, logging, probes
│   │   ├── look.py             the appearance ("look") code: 24 colour/tone statistics per photo, its training draws
│   │   ├── regions.py          where a scene changed across a period edge (changed-region maps)
│   │   ├── probes.py           training-time probes: loss with true / swapped / unknown dates, renders
│   │   ├── evaluation.py       held-out evaluation: losses and renders inside/outside the changed region
│   │   ├── readout.py          colour-blind fire-state read-out used to score renders
│   │   ├── date_arms.py        date-encoding arms (Fourier vs era knots) and their checkpoints
│   │   └── profiling.py, sweep.py   step timing and throughput sweeps
│   ├── conditioning/           shared by both backbones: date encodings (Fourier, era knots), LoRA, which views see dates
│   ├── dating/                 Commons metadata → date interval + confidence, and medium (photo, postcard, print...)
│   │   └── sources/            one parser per evidence source: EXIF, date fields, categories, titles, free text
│   ├── megascenes/             MegaScenes access: S3 bucket, index, Commons metadata, COLMAP models, poses
│   ├── posing/                 posing old photos into modern COLMAP models (retrieval, LoFTR + PnP, VGGT-Omega, alignment)
│   ├── data/, eval/, analysis/ single-scene datasets, cameras, hold-outs, splits, metrics, retrieval baseline, census
│   ├── seva/                   the first backbone (date-conditioned Stable Virtual Camera), kept for reference
│   └── config.py               data locations (TIMEMACHINE_DATA)
├── src/viz/                    3D reconstruction (DUSt3R), Gaussian splatting (MSplat/GSplat), Rerun viewer, AnySplat
├── scripts/                    command-line entry points, by stage: see scripts/README.md
│   ├── data/                   MegaScenes index → metadata, poses, dates per scene → census; posing old photos
│   ├── vet/, iconic/           choosing places with visible change; harvesting old photos of iconic places
│   ├── mvgen/                  scene folders, training, rendering, evaluation, benchmark, camera paths
│   ├── nsc/                    the Neural Scene Chronology baseline
│   ├── recon/                  3D Gaussian splats of generated camera paths
│   └── seva/                   the SEVA backbone's scripts
├── slurm/                      job files: one GPU (mvgen_gpu), a task queue, multi-GPU training (mvgen_multi), CPU census
├── configs/                    probe and evaluation view sets, hand date fixes for Notre-Dame
├── tests/                      unit tests (one or more files per unit; tests/UNITS.md maps them), runner, helpers
├── paper/figures/              method/data figures and score tables (TikZ), their PDFs and previews
├── results/                    results write-up with figures and videos; dataset report
├── docs/                       proposal, literature review, plans, findings log, census tables, audit, this report
├── notebooks/                  Colab notebooks (AnySplat, gsplat, MegaScenes exploration)
├── data_pipeline/              the first date-parsing prototype (superseded by src/timemachine/dating)
├── generate.py                 the text-to-image starting point (Stable Diffusion 1.5)
├── external/                   (git-ignored) MVGenMaster, SEVA, AnySplat, NeuSC checkouts and their environments
└── data/                       (git-ignored except small results) datasets, runs, checkpoints, benchmark outputs
```

## How the pieces connect

```
MegaScenes (S3) ──► scripts/data: metadata, COLMAP poses, dates ──► census ──► place selection (vet/, census tables)
                                                                                     │
old photos (Commons) ──► posing/ (LoFTR + PnP, VGGT) ───────────────────────────────┤
                                                                                     ▼
            scripts/mvgen/build_scene.py ─► prepare_depth.py ─► prepare_look.py ─► scene folder
            (views.parquet, images, co-visibility,      (Depth-Pro scaled     (look codes)     │
             sparse points, scene.json)                  to COLMAP points)                     │
                                                                                               ▼
   released MVGenMaster ─► mvgen/model.py (+ LoRA, date and look adapters) ─► train_multi.py (SceneMixture, step.py)
                                                                                               │ checkpoints
                                                                                               ▼
         render.py / render_path.py (any date) ─► eval_dates.py, benchmark_*.py (vs released, NSC) ─► results/, paper/
                                                     └► recon/ (AnySplat 3D fly-throughs per date)
```

## Two environments

- **Core** (`.venv`, Python 3.11, `uv pip install -e ".[dev]"` plus the `torch`, `posing` and `seva` extras for those
  parts): the package except `mvgen`, the data pipeline, posing, SEVA and the data scripts.
- **MVGenMaster's** (`external/MVGenMaster/.venv`, Python 3.10, its own `requirements.txt` plus our package installed
  editable): the method and its scripts; launched from the checkout (`slurm/mvgen_gpu.sbatch` does this).

Setup, the commands for each stage and the cluster jobs are in the [README](../../README.md#running-it); every script
documents its own arguments (`--help`).

## Where things are written

`data/` (or `$TIMEMACHINE_DATA`): `data/megascenes/` MegaScenes index files, raw metadata and COLMAP models,
`data/tables/` the scene table, per-scene image metadata, poses and dates, and the census tables, `data/posing/`
poses of old photos,
`data/datasets/<scene>_model<k>/` scene folders, `data/experiments/mvgen/` runs (each with `config.json`,
`log.jsonl`, `checkpoints/`, `probes/`), `data/benchmark/` benchmark sets, renders and scores. The multi-scene
scene folders and checkpoints are on project storage (`/fs/nexus-projects/wildnvs/diffusion-time-machine/`)
and linked from `data/`.

## Design rules the code follows

- **Package vs scripts.** Reusable logic is in `src/timemachine`, with a module docstring that explains its
  contract; scripts stay thin and say in their header what they read, write and how to launch them.
- **Loosely coupled to MVGenMaster.** No file of the authors' checkout is edited. Adapters are attached with
  forward hooks and parameter wrappers, so the released model is exactly recovered with them removed (tested).
- **Reproducible by construction.** Every random draw comes from a generator seeded by (seed, sample number), so
  resumed runs, data-loading workers and GPUs draw the same samples; single-scene checkpoints carry fingerprints
  of the data they were trained on (views, regions, look codes), and a resume on other data is refused.
- **Extensible.** A new scene is a folder built by the same scripts; a new date encoding is one entry in
  `conditioning/era_encoding.py`; a new evidence source for dating is one module in `dating/sources/`.
