"""Unit tests of ``src/viz/__init__.py``, the 3D-visualization package's lazy exports.

Covered: every exported name resolves to the attribute of the submodule its table names, on first access, and is
then cached in the package; an unknown name raises ``AttributeError``; ``__all__`` lists exactly the exports; and
importing the package alone loads none of the heavy submodules. The submodules are replaced by stand-ins, so this
runs in the core environment without trimesh, mini_dust3r or rerun:

    .venv/bin/python -m pytest tests/test_viz_package.py
"""
import importlib
import subprocess
import sys
import types

import pytest

import src.viz as viz
from tests.helpers import REPO


@pytest.fixture
def fresh(monkeypatch):
    """The package with stand-in submodules (one attribute per export) and none of its exports cached yet."""
    for name in viz._EXPORTS:
        monkeypatch.delitem(viz.__dict__, name, raising=False)
    stand_ins = {}
    for name, (submodule, attribute) in viz._EXPORTS.items():
        full = "src.viz" + submodule
        module = stand_ins.setdefault(full, types.ModuleType(full))
        setattr(module, attribute, f"<{attribute} of {full}>")
    for full, module in stand_ins.items():
        monkeypatch.setitem(sys.modules, full, module)
    yield viz
    for name in viz._EXPORTS:
        viz.__dict__.pop(name, None)


def test_every_export_resolves_to_its_submodules_attribute(fresh):
    for name, (submodule, attribute) in fresh._EXPORTS.items():
        assert getattr(fresh, name) == f"<{attribute} of src.viz{submodule}>"


def test_a_resolved_export_is_cached_in_the_package(fresh, monkeypatch):
    calls = []
    real = importlib.import_module
    monkeypatch.setattr(importlib, "import_module", lambda *a, **k: calls.append(a) or real(*a, **k))
    first = fresh.MSplat
    second = fresh.MSplat
    assert first == second and len(calls) == 1 and "MSplat" in fresh.__dict__


def test_an_unknown_name_raises_attribute_error():
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchThing'"):
        viz.NoSuchThing


def test_all_lists_exactly_the_exports():
    assert sorted(viz.__all__) == sorted(viz._EXPORTS)


def test_importing_the_package_loads_no_heavy_submodule():
    assert all(name.startswith((".reconstruction", ".splat", ".viewer", ".anysplat"))
               for name, _ in viz._EXPORTS.values())
    code = "import sys, src.viz; print(sorted(m for m in sys.modules if m.startswith('src.viz.')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                         cwd=str(REPO)).stdout.strip()
    assert out == "[]"
