# Tests

Unit tests for every unit of code: one Python file of `src/` or `scripts/` is one unit, and
[`UNITS.md`](UNITS.md) lists each unit with the test files that exercise it (written by
`python tests/unit_map.py > tests/UNITS.md`).

## Running them

The code runs in two Python environments, so the tests do too:

```bash
bash tests/run_all.sh                 # both environments, a few minutes on CPU
COVERAGE=1 bash tests/run_all.sh      # also line coverage per file
```

- **Core environment** (`.venv`, Python 3.11): our package, the dating and census pipeline, posing, the SEVA
  backbone and the data scripts. `.venv/bin/python -m pytest tests`
- **MVGenMaster's environment** (`external/MVGenMaster/.venv`, Python 3.10, run from its checkout): the method
  (`timemachine.mvgen`) and its scripts. Some tests read the released model's `config.yaml` relative to the
  checkout. `cd external/MVGenMaster && .venv/bin/python -m pytest ../../tests/test_mvgen_*.py ../../tests/scripts/test_mvgen_*.py`
- **3D visualization** (`tests/viz`, `tests/scripts/test_run_3d_pipeline.py`, `test_splat_mvgen_year.py`): need
  trimesh, mini_dust3r and rerun (`requirements.txt`). They skip themselves where those are missing; `run_all.sh`
  runs them with `external/viz_test_env` when it exists. That environment is the core one plus the viz packages,
  made without touching the core one (whose OpenCV the viz requirements would replace):

  ```bash
  uv venv external/viz_test_env/.venv --python "$(.venv/bin/python -c 'import sys; print(sys._base_executable)')"
  .venv/bin/python -c 'import site; print(site.getsitepackages()[0])' \
      > external/viz_test_env/.venv/lib/python3.11/site-packages/zz_core_env.pth     # see the core packages
  uv pip install --python external/viz_test_env/.venv/bin/python --no-deps trimesh plyfile "rerun-sdk>=0.40.0" \
      mini-dust3r attrs psutil beartype jaxtyping
  ```

Tests that need a missing environment skip with the reason (`-rs` prints it); none fails for that.

## What a test here is

- **Unit tests, one behaviour each.** Names are sentences that state the behaviour
  (`test_ranks_take_disjoint_numbers_that_together_cover_every_number`); edge cases and refusals
  (`pytest.raises(..., match=...)`) have their own tests.
- **No GPU, no network, no model weights, no data folder.** Inputs are small and synthetic: hand-built view tables,
  24-view stand-in scene folders with tiny images and depth maps (`write_folder` in `test_mvgen_trainer.py`),
  a stand-in UNet built from MVGenMaster's own blocks, a fake VAE and pipeline. Network clients (Commons, S3,
  Weights & Biases, vision-language models) and heavy models (Depth-Pro, SegFormer, VGGT, LoFTR, DINOv2) are
  replaced by fakes; the tests check the logic around them. Committed fixtures: `fixtures/commons_pages.json`
  (real Commons metadata pages).
- **Scripts are tested as modules.** `from tests.helpers import load_script; m = load_script("mvgen/pool_worker")`
  imports a script without running its `main`, so its functions are tested one by one; `main` itself is tested
  with its heavy calls replaced.

## Layout

| Files | Units |
|---|---|
| `test_mvgen_*.py` | `src/timemachine/mvgen`: data and sampler, model and adapters, training step, trainer, probes, evaluation, look codes, changed regions, multi-scene mixture, date encodings, profiling, sweeps |
| `test_<package>_<module>.py`, `test_<area>.py` | the other packages of `src/timemachine` (dating, megascenes, posing, data, eval, analysis, conditioning, seva) |
| `scripts/test_<area>_<script>.py` | one per script of `scripts/<area>/` |
| `data_pipeline/`, `viz/` | the first data-pipeline prototype and the 3D-visualization package |
| `helpers.py`, `unit_map.py`, `run_all.sh` | the script loader, the unit map and the runner |

Larger checks that need a GPU, the released weights or real data are not unit tests and live with the scripts
(e.g. `scripts/mvgen/grad_precision.py`, `check_step.py`); see
[`docs/report/testing_validation.md`](../docs/report/testing_validation.md).
