# Deliverables

**Method and trained models**
- **Date- and appearance-conditioned MVGenMaster** (`src/timemachine/mvgen`, `src/timemachine/conditioning`): per-view
  capture date and a 24-number appearance code, added to the timestep embedding of the frozen released model, with
  rank-32 LoRA. At step 0 it is exactly the released model.
- **Multi-scene, multi-GPU training** (`scripts/mvgen/train_multi.py`, `slurm/mvgen_multi.sbatch`): data parallel
  across the GPUs of a node, reproducible numbered sample streams, resumable across job time limits.
- **Trained checkpoints**:
  - **ms1**: 118 landmarks, about 29,000 training photos, 362,000 steps.
  - **ms2**: ms1 continued with 59 more landmarks (177 in all, 43,530 training photos), 310,000 steps.
  - **Notre-Dame-only runs**: the gate experiments (gates 1-3) and experiment look1, arms A, A2, B and D.
  - The large checkpoint files are on project storage (`/fs/nexus-projects/wildnvs/diffusion-time-machine/checkpoints`)
    and linked from `data/experiments/mvgen/`. The multi-scene runs' training logs, settings files
    (`data/multiscene_plan/ms*_args.txt`) and scene lists are in git.
- **Date-encoding study** (`docs/date_encoding.md`, `conditioning/era_encoding.py`, `mvgen/date_arms.py`): era-knot
  encoding and interval-averaged dates (arm C), with measurements of why the Fourier encoding leaks and aliases.

**Data**
- **Dated MegaScenes**:
  - A dating pipeline for Wikimedia Commons photos (`src/timemachine/dating`): a date interval with a confidence,
    plus the medium (photo, postcard, print...).
  - The census of the 802 largest scenes (`docs/census/`), extended to 5,000 scenes.
- **Posed old photos**: old photos registered into modern COLMAP models with VGGT-Omega and LoFTR + PnP
  (`src/timemachine/posing`), with an evaluation against known poses.
- **Multi-scene dataset**:
  - Scene folders for 188 landmarks (177 for training, 11 held out entirely), each with posed and dated views,
    Depth-Pro depth scaled to COLMAP, co-visibility, appearance codes and a held-out split.
  - Statistics: `results/dataset_report.html`.
- **Evaluation sets**:
  - The benchmark against Neural Scene Chronology: 12 view sets, 7 places, 57 unseen targets (`data/benchmark/nsc`).
  - Five iconic changed places: 11 cross-era view sets (`data/benchmark/iconic`).
  - Notre-Dame's held-out evaluation sets (`configs/look1_eval_sets.json`).

**Evaluation and tools**
- **Evaluation pipeline**:
  - Training probes for true, swapped and unknown dates.
  - Held-out date evaluation inside and outside the changed region (`eval_dates.py`), with a colour-blind state
    read-out.
  - The benchmark renderer and scorer: PSNR, SSIM and LPIPS on the full frame or the right half
    (`benchmark_*.py`).
- **Baselines**:
  - Released MVGenMaster.
  - Neural Scene Chronology, sparse and dense (`scripts/nsc`).
  - The first backbone, date-conditioned SEVA (`src/timemachine/seva`), and a retrieval baseline.
- **Rendering at any date**:
  - View sets (`render.py`).
  - Smooth camera paths (`render_path.py`) with RIFE interpolation.
  - 3D Gaussian fly-throughs per date (AnySplat, `scripts/recon`).
  - A 3D visualization package (`src/viz`): DUSt3R, Gaussian splatting and a Rerun 4D timeline viewer.
- **Data-preparation tooling**:
  - Scene builders, and depth, appearance-code and changed-region preparation.
  - A shared GPU task pool (`pool_worker.py`) and leak checks between runs' hold-outs.

**Results and documents**
- **Results write-up with videos** (`results/README.md`): date control on held-out Notre-Dame photos, unseen
  landmarks across eras, the benchmark table, and failure cases.
- **Paper figures and tables** (`paper/figures`): method and data figures, plus score tables, built from code.
- **Documents** (`docs/`):
  - The proposal, the literature review and the plans.
  - The running findings log (every experiment, including failures).
  - The pipeline audit, and the date-encoding, profiling and sweep reports.
  - The final presentation and these report sections.
- **User guide**: the [README](../../README.md) (setup and every stage's commands), [`scripts/README.md`](../../scripts/README.md)
  (every script by stage), and per-script `--help`.
- **Tests**: unit tests of every unit of code (see [`tests/UNITS.md`](../../tests/UNITS.md)), plus a one-command
  runner for both environments (`tests/run_all.sh`).
