# 3D Visualization & Reconstruction Pipeline

This document summarizes the design, architecture, implementation decisions, and usage of the 3D visualization and reconstruction pipeline in this repository.

---

## 1. Overview & Goals

The Diffusion Time Machine generates historical views of scenes across time. To evaluate, verify, and ground these generations, we require a robust 3D representation:
1. **Geometric Grounding & Pose Estimation:** Accurately estimate camera poses ($c2w$ / $w2c$) and intrinsics ($K$) from unposed multi-view imagery.
2. **Dense 3D Scene Representation:** Fit continuous 3D Gaussian Splats (3DGS) to capture view-dependent radiance, geometry, and textures.
3. **Interactive 3D Inspection:** Seamlessly inspect camera frustums, pinhole projections, original photos, and dense 3D Gaussians in an interactive viewer.

---

## 2. Architecture & Data Flow

The pipeline operates in three stages:

```
                          Uncalibrated Images
                                  │
                                  ▼
     ┌────────────────────────────────────────────────────────┐
     │ Step 1: DUSt3R Reconstruction (src/viz/reconstruction) │
     │  - Pairwise stereo matching & global point optimization│
     │  - Exports camera intrinsics & poses (transforms.json) │
     │  - Exports sparse/dense point cloud (points3D.ply)     │
     └────────────────────────────┬───────────────────────────┘
                                  │
                                  ▼
     ┌────────────────────────────────────────────────────────┐
     │ Step 2: 3DGS Optimization (src/viz/splat)              │
     │  - MSplat: Apple Metal GPU compute (macOS)             │
     │  - GSplat: CUDA rasterization (Windows / Linux)        │
     │  - Rasterizes & optimizes 3D Gaussians from cameras    │
     │  - Exports scene_3dgs.ply and scene_3dgs.splat         │
     └────────────────────────────┬───────────────────────────┘
                                  │
                                  ▼
     ┌────────────────────────────────────────────────────────┐
     │ Step 3: Rerun 3D Visualizer (src/viz/viewer)           │
     │  - Native EWA Gaussian Splatting (GaussianSplats3D)    │
     │  - Solid surface opacity boost & scale controls        │
     │  - Camera frustums with aligned input photo overlays   │
     └────────────────────────────────────────────────────────┘
```

### Directory Structure & Artifacts

Each reconstruction workspace adheres to standard NeRF/COLMAP conventions:

```
workspace/<scene_name>/
├── images -> /path/to/source/images/     # Symlink to avoid duplicating raw image bytes
├── transforms.json                       # Camera poses, intrinsics (OPENCV RDF convention)
├── sparse/
│   └── 0/
│       └── points3D.ply                  # Initial point cloud from DUSt3R
├── scene_3dgs.ply                        # Optimized 3D Gaussian Splat scene
└── scene_3dgs.splat                      # Lightweight binary splat format
```

---

## 3. Key Technical Decisions & Challenges Solved

### A. Modular `mini-dust3r` vs. Monolithic Submodules
- **Prior state:** The project previously relied on a cloned `dust3r` git submodule with nested dependencies, requiring manual subfolder installations and fragile path hacks.
- **Resolution:** Replaced the submodule with the pip-installable [`mini-dust3r`](https://github.com/cvg/mini-dust3r) package. Cleaned `.gitmodules` and deleted the `submodules/` directory entirely.

### B. High-Performance Visualization via Rerun SDK
- **Prior state:** Early prototypes experimented with web viewers (Viser) which suffered from WebGL context loss and poor handling of dense splats on local hardware.
- **Resolution:** Integrated [`rerun-sdk`](https://rerun.io) (`>=0.40.0`). Rerun provides native Rust/Metal GPU EWA Gaussian Splatting (`rr.GaussianSplats3D`), interactive camera flythroughs, pinhole camera frustums, and side-by-side multi-view inspection.
- **Deprecation Fixes:** Migrated away from deprecated `timeless=True` to Rerun's modern `static=True` API for persistent 3D entities.
- **Session Cleanup:** Added proactive disconnection handling (`disconnect_orphaned_recordings()`) to eliminate gRPC connection crashes when reopening or relaunching viewers after closing a previous window.

### C. Dense Surface Opacity & Visual Quality
- **Problem:** Initial 3DGS checkpoints often appeared ghostly or translucent because initial sigmoid opacities start around $\sigma(-2.197) \approx 0.10$ (10%). Sparse point clouds rendered as faint single-pixel dots.
- **Resolution:**
  - Added an adjustable opacity boost (`--opacity_mult`, default `3.0x`–`5.0x`) in `src/viz/viewer.py` to render dense, solid surfaces.
  - Implemented unit quaternion normalization for all Gaussian orientations: $q / \|q\|$.
  - Extracted base RGB colors from degree-0 spherical harmonics ($C_0 = \sqrt{1 / 4\pi} \approx 0.28209$).
  - Added adaptive radius scaling for point clouds so vertices render as solid 3D spheres scaled to the scene bounding box.

### D. Dual Compute Acceleration: `msplat` (macOS) & `gsplat` (CUDA / Windows / Linux)
- **Apple Silicon (macOS):** Utilizes `msplat` to train 3D Gaussians locally on Apple Silicon Metal compute shaders without requiring external CUDA.
- **NVIDIA GPU (Windows / Linux):** Utilizes `gsplat` with CUDA rasterization and adaptive density control for fast Windows and Linux GPU execution.
- Cross-platform dependency specification in `requirements.txt` (`msplat; sys_platform == 'darwin'` and `gsplat`) ensures clean installations on both macOS and Windows/Linux.

### E. Unified Package & Requirements
- Consolidates all root dependencies into a single root [`requirements.txt`](file:///Users/varun/Documents/673/diffusion-time-machine/requirements.txt).
- Avoids duplicated or conflicting dependency files.

---

## 4. Codebase Organization

The visualization pipeline is structured as follows:

```
diffusion-time-machine/
├── src/
│   └── viz/
│       ├── __init__.py             # Lazy exports (DUST3R, MSplat, GSplat, viewer, anysplat helpers)
│       ├── reconstruction.py       # mini-DUSt3R pose estimation & transforms.json generator
│       ├── splat.py                # MSplat (Metal) and GSplat (CUDA) 3DGS trainers & exporters
│       ├── anysplat.py             # AnySplat shims, T4 FP16/SDPA guard, Sim(3) align & export
│       └── viewer.py               # Rerun 3D/4D viewer, frustums, streak filter, --show_diff
├── scripts/
│   ├── run_3d_pipeline.py          # End-to-end 3D CLI (DUSt3R -> 3DGS -> Rerun)
│   └── splat_mvgen_year.py         # Per-year & Sim(3)/pose-aligned 4D MVGenMaster -> 3DGS CLI
├── tests/
│   ├── viz/
│   │   ├── test_anysplat.py        # Unit tests for Sim(3) alignment, shims, logit export
│   │   ├── test_reconstruction.py  # Unit tests for DUSt3R reconstruction
│   │   ├── test_splat.py           # Unit tests for MSplat & GSplat training & exports
│   │   └── test_viewer.py          # Unit tests for Rerun logging, streak filter & 3D diff
│   └── scripts/
│       ├── test_run_3d_pipeline.py # Unit tests for 3D CLI orchestration
│       └── test_splat_mvgen_year.py# Unit tests for MVGenMaster 4D workspace preparation
└── notebooks/
    ├── colab_anysplat_test.ipynb   # Google Colab feed-forward AnySplat + 4D RRD export
    ├── colab_gsplat_test.ipynb     # Google Colab CUDA gsplat test notebook
    ├── view_notre_dame_apse_path.ipynb # Local/Colab Notre-Dame 4D timeline viewer
    └── struct_splat_test.ipynb     # Exploratory StructSplat notebook
```

---

## 5. Usage Guide

### Running the End-to-End 3D CLI

Run the full pipeline on a set of images:

```bash
python scripts/run_3d_pipeline.py \
  --image_dir data/sample_images/riverview \
  --workspace data/workspaces/riverview \
  --view_reconstruction \
  --splat \
  --visualize
```

#### CLI Options (`scripts/run_3d_pipeline.py`):
| Flag | Description | Default |
|---|---|---|
| `--image_dir` | Path to input images directory | `data/sample_images/riverview` |
| `--workspace` | Destination workspace for outputs | `workspace` |
| `--view_reconstruction` | Preview DUSt3R point cloud and poses in Rerun immediately | `False` |
| `--msplat` | Run Metal 3DGS optimization (macOS Apple Silicon) | `False` |
| `--gsplat` | Run CUDA 3DGS optimization (Windows / Linux) | `False` |
| `--splat` | Auto-select 3DGS optimization (`msplat` on macOS, `gsplat` on CUDA) | `False` |
| `--iterations` | Override 3DGS optimization steps | `7000` |
| `--save_rrd` | Save recording to a `.rrd` file instead of spawning the GUI | `None` |
| `--visualize` | Launch interactive Rerun viewer after optimization | `False` |
| `--opacity_mult` | Splat opacity multiplier (boost to make surfaces solid) | `3.0` |
| `--scale_mult` | Splat radius multiplier | `1.0` |
| `--device` | Compute device (`mps`, `cuda`, `cpu`, or auto-detect) | Auto |

### Running 4D Aligned MVGenMaster Splatting (`scripts/splat_mvgen_year.py`)

Lift generated multi-year camera paths into aligned `scene_3dgs.ply` workspaces using shared DUSt3R poses/seeds (`keep_crs=True`) and export a scrubbable `.rrd`:

```bash
python scripts/splat_mvgen_year.py \
  --path_dir data/experiments/mvgen/multi/ms1 \
  --years 2016 2021 \
  --use_dust3r \
  --dust3r_keyframes 21 \
  --max_points 500000 \
  --iterations 7000 \
  --opacity_mult 1.0 \
  --save_rrd data/workspaces/nd_4d_hq/notre_dame_4d.rrd
```

### Inspecting an Existing 3D or 4D Reconstruction

Note that `target` is a **positional** argument (not `--target`):

```bash
# View an existing workspace folder (reads scene_3dgs.ply + transforms.json + images)
python -m src.viz.viewer data/workspaces/riverview

# View a specific standalone PLY file with custom opacity boost
python -m src.viz.viewer data/workspaces/riverview/scene_3dgs.ply --opacity_mult 4.0

# Scrub across multiple aligned years in 4D with 3D structural change highlights (--show_diff)
python -m src.viz.viewer \
  --timeline 2016:data/workspaces/nd_4d_hq/mvgen_2016 2021:data/workspaces/nd_4d_hq/mvgen_2021 \
  --opacity_mult 3.0 \
  --show_diff \
  --save_rrd data/workspaces/nd_4d_hq/notre_dame_4d_diff.rrd
```

### Feed-Forward AnySplat Pipeline (`src/viz/anysplat.py` & Colab)

For sparse 21-frame trajectories, [`notebooks/colab_anysplat_test.ipynb`](file:///Users/varun/Documents/673/diffusion-time-machine/notebooks/colab_anysplat_test.ipynb) runs `lhjiang/anysplat` per year with Colab-safe pure-PyTorch `xformers`/`torch_scatter` shims and pre-Ampere (T4) FP16 + chunked-SDPA guards, then uses `export_anysplat_workspace(...)` to Sim(3)-align `2021` poses/Gaussians onto `2016`, convert probability opacities to logits, and build a 4D Rerun recording.

### Python API

```python
from src.viz import DUST3R, MSplat, GSplat, visualize, visualize_timeline

# Step 1: Camera Pose Estimation & Point Cloud
dust3r = DUST3R(device="mps")
dust3r.run(
    image_dir="data/sample_images/riverview",
    output_workspace="data/workspaces/riverview",
)

# Step 2: 3D Gaussian Splat Optimization
# Use MSplat on macOS Apple Silicon, or GSplat on Windows/Linux with CUDA:
splatter = MSplat(iterations=7000)   # or GSplat(iterations=7000)
splatter.train("data/workspaces/riverview")

# Step 3: Interactive Rerun Visualization (or 4D timeline with diff layers)
visualize("data/workspaces/riverview", opacity_mult=3.0)
# visualize_timeline([(2016, "ws_2016"), (2021, "ws_2021")], show_diff=True)
```

---

## 6. Verification & Test Suite

All unit tests are isolated and run in seconds using mocks to verify fine-grained units without downloading multi-gigabyte models or requiring GPU execution:

```bash
# Run visualization, script, data pipeline, and eval metric suites
.venv/bin/pytest tests/viz/ tests/scripts/ tests/data_pipeline/ tests/test_metrics.py

# Or run the full repository suite (SEVA tests auto-skip if seva is not installed)
.venv/bin/pytest
```

- **Current Status:** `57` passing unit tests across `tests/viz/` and `tests/scripts/`, `148` passing across `tests/viz/`, `tests/scripts/`, `tests/data_pipeline/`, and `tests/test_metrics.py`, and `587 passed, 18 skipped` (optional `seva` / `mvgen` environment tests) across the full repository suite.

