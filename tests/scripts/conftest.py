"""Skip the tests of the 3D-pipeline scripts when the visualization dependencies are missing.

``scripts/run_3d_pipeline.py`` and ``scripts/splat_mvgen_year.py`` import ``src.viz``, which needs trimesh,
mini_dust3r, rerun and friends (the same package list as ``tests/viz/conftest.py``); without them those
two test files are left out instead of crashing the collection. Every other script test here needs only
the environment its own header names.
"""

import importlib.util

_NEEDED = ("trimesh", "mini_dust3r", "rerun", "plyfile", "cv2", "scipy")
_NEEDS_3D = ["test_run_3d_pipeline.py", "test_splat_mvgen_year.py"]

collect_ignore_glob = []
if any(importlib.util.find_spec(name) is None for name in _NEEDED):
    collect_ignore_glob = _NEEDS_3D
