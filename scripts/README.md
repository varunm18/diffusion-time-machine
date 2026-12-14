# Scripts

Command-line entry points, grouped by the stage of the project they belong to. The logic lives in the package
(`src/timemachine`); a script parses its arguments, calls the package and writes files. Every script starts
with a docstring that says what it does, what it reads and writes, and how to launch it (`--help` prints it).
GPU scripts run through `slurm/mvgen_gpu.sbatch` (one A6000) or `slurm/mvgen_multi.sbatch` (all GPUs of a node).
Their tests are listed per file in [`tests/UNITS.md`](../tests/UNITS.md).

**Where to start:** the method is trained by [`mvgen/train_multi.py`](mvgen/train_multi.py) on scene folders built
by [`mvgen/build_scene.py`](mvgen/build_scene.py), [`mvgen/prepare_depth.py`](mvgen/prepare_depth.py) and
[`mvgen/prepare_look.py`](mvgen/prepare_look.py), and used by [`mvgen/render.py`](mvgen/render.py) (view sets) and
[`mvgen/render_path.py`](mvgen/render_path.py) (camera paths).

## 1. Dated MegaScenes (`data/`)

| Script | What it does |
|---|---|
| `fetch_index.py` | Step 0: download the MegaScenes index files and build the scene table. |
| `process_scenes.py` | Steps 1-3 per scene: harvest Commons metadata, fetch COLMAP poses, date every image (cached). |
| `process_scenes_generic_ua.py` | The same with a generic HTTP User-Agent, for large census runs. |
| `census.py` | Step 4: era counts, posed counts and the go/no-go gate of every processed scene. |
| `pose_old_photos.py` | Pose old photos into a scene's COLMAP model: retrieval, LoFTR matches, PnP on the model's 3D points. |
| `pose_with_vggt.py` | Pose old photos with VGGT-Omega, anchored to the COLMAP model (GPU). |
| `pose_check_sheet.py` | Contact sheet to check the poses of `pose_old_photos.py` by eye. |
| `build_scene_dataset.py` | Single-scene dataset of the first backbone (SEVA): posed, dated views with images. |
| `make_splits.py` | Train / val / test splits of a single-scene dataset without leaking near-duplicates. |

## 2. Choosing places (`vet/`, `iconic/`)

| Script | What it does |
|---|---|
| `vet/select_shortlist.py` | Places that could test the date: enough dated old photos, a modern reconstruction, never trained on. |
| `vet/build_pairs.py` | Old/modern photo pairs of the shortlisted places. |
| `vet/judge_change.py` | Rate the physical change between two photos of a place with a vision-language model. |
| `vet/rank_places.py` | Rank the vetted places by visible change. |
| `vet/run_vet.sh` | The three steps above as one resumable H200 job. |
| `iconic/places.py` | The iconic changed places: their MegaScenes scene and Commons categories and searches. |
| `iconic/commons.py`, `iconic/sources.py` | A polite Wikimedia Commons client; category walks and file searches. |
| `iconic/explore.py` | Print a Commons category tree, to choose what to harvest. |
| `iconic/harvest.py` | Harvest and date every Commons file of a place. |
| `iconic/old_photos.py` | Pick the old photographs of each place and download them. |
| `iconic/match.py`, `iconic/run_match.sh` | Match old photos to modern posed photos (DINOv2, GPU). |
| `iconic/contact_sheet.py`, `iconic/summarize.py` | Contact sheets and per-place summaries of the harvest. |
| `iconic/add_posed_views.py` | Append old photos we posed ourselves to a scene folder. |
| `iconic/make_iconic_sets.py` | View sets of the iconic places, for the benchmark tools. |

## 3. Scene folders for MVGenMaster (`mvgen/`)

| Script | What it does |
|---|---|
| `build_dataset.py` | The Notre-Dame folder (dataset v2: hand date fixes, changed regions). |
| `build_scene.py` | The folder of any MegaScenes scene: posed, dated views, co-visibility, sparse points, `scene.json`. |
| `prepare_depth.py` | Depth-Pro depth per view, scaled to the view's COLMAP points (GPU). |
| `prepare_look.py` | Appearance ("look") codes: 24 colour and medium statistics per view (SegFormer classes). |
| `prepare_regions.py`, `show_regions.py` | Where the scene changed at a period edge, per view; overlay sheets to check them. |
| `mark_heldout_leaks.py` | Exclude from new folders every photo an existing run holds out. |
| `pool_worker.py` | Shared task pool: any number of GPU workers claim depth/look tasks from one file. |
| `write_scene_lists.py` | Training and held-out scene lists of the multi-scene run, from the folders that are ready. |
| `dataset_stats.py` | Statistics of the multi-scene dataset as one JSON file. |

## 4. Training (`mvgen/`)

| Script | What it does |
|---|---|
| `train_multi.py` | **The main run:** date and look conditioning on many scenes, data parallel on all GPUs of a node. |
| `train.py` | Single-scene training (Notre-Dame experiments: gates, look1 arms). |
| `wandb_sync.py` | Mirror a multi-scene run to Weights & Biases from its files. |
| `grad_precision.py` | Gate before training: is the gradient sound in bf16? (cosine with fp32) |
| `check_step.py` | GPU check: our training step still gives the released model's recorded loss. |
| `baseline_choices.py` | Which scene scale and domain label the released model prefers on our views. |
| `profile_step.py`, `sweep_settings.py` | Where a step's time goes; which training settings give the most views per second. |
| `fork_date_arm.py`, `date_encoding_report.py` | Start a date-encoding arm from a checkpoint; measure how a date encoding behaves across years. |

## 5. Evaluation and baselines (`mvgen/`, `nsc/`)

| Script | What it does |
|---|---|
| `mvgen/render.py` | Render view sets at chosen dates and noise seeds. |
| `mvgen/make_eval_sets.py`, `mvgen/eval_dates.py` | Held-out evaluation sets; does the date matter inside the changed region? (loss and renders) |
| `mvgen/fit_readout.py` | Fit the colour-blind fire-state read-out used to score renders. |
| `mvgen/nvs_test.py` | The released model on our own view sets (cameras, real targets). |
| `mvgen/scene_sets.py` | Cross-period view sets of any scene, for date sweeps. |
| `mvgen/look_edit.py` | Appearance only: re-render a photo with some class colours of its look code changed. |
| `mvgen/make_benchmark_sets.py` | The benchmark's view sets (targets no run trained on). |
| `mvgen/benchmark_render.py`, `mvgen/benchmark_score.py`, `mvgen/benchmark_grids.py` | Render every method, score PSNR/SSIM/LPIPS (full frame or right half), comparison sheets. |
| `mvgen/benchmark_stats.py` | Compare methods on those scores properly: paired over targets, clustered by place, with a cluster bootstrap, a sign test and Holm's adjustment ([`docs/report/statistics.md`](../docs/report/statistics.md)). No GPU. |
| `report/check_claims.py` | Check every number the write-up quotes against the committed data it came from. No GPU. |
| `nsc/benchmark_to_nsc.py`, `nsc/nsc_fit_render.py` | Neural Scene Chronology baseline on the benchmark sets (sparse), with per-target embeddings. |
| `nsc/scene_to_nsc.py`, `nsc/score_dense.py` | Dense NSC on every Notre-Dame training photo, scored on held-out ones. |

## 6. Camera paths, videos and 3D (`mvgen/`, `recon/`, top level)

| Script | What it does |
|---|---|
| `mvgen/render_path.py` | A smooth camera path through a scene at several dates (one generation per date). |
| `mvgen/search_paths.py`, `mvgen/search_sheets.py` | Search held-out scenes for paths whose dates differ most; contact sheets of the best. |
| `mvgen/rife_path.py` | Frame interpolation (RIFE) for smoother path videos. |
| `mvgen/share_path.py` | A share folder for one path result (videos, inputs, fly-throughs). |
| `recon/anysplat_path.py`, `recon/path_splats.py` | Feed-forward (AnySplat) and optimised 3D Gaussian splats of a generated path, one per date. |
| `splat_mvgen_year.py`, `run_3d_pipeline.py` | DUSt3R + Gaussian splatting + Rerun viewer on images or per-year renders. |

## 7. The first backbone, SEVA (`seva/`, kept for reference)

`setup_seva.sh` (install), `train_dated_seva.py` (training), `seva_baseline.py`, `eval_heldout.py`,
`render_probes.py`, `ablate_checkpoint.py`, `inspect_checkpoint.py`, `plot_training.py`, `retrieval_baseline.py`,
`export_nvs_samples.py`, `seva_on_sample.py`, `seva_vs_mvgen_figure.py`. Why we moved to MVGenMaster:
[the README](../README.md#the-first-backbone-stable-virtual-camera-seva).
