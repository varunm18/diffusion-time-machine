"""Small helpers shared by the test files.

``load_script`` imports a command-line script (``scripts/<area>/<name>.py``) as a module, so its functions
can be unit tested without running its ``main``. The scripts are not a package, and two areas may have a
script of the same name, so each is loaded from its path under a unique module name.

    from tests.helpers import load_script
    pool_worker = load_script("mvgen/pool_worker")
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO = Path(__file__).resolve().parents[1]


def load_script(relative: str) -> ModuleType:
    """``scripts/<relative>.py`` as a module (cached in ``sys.modules`` as ``script_<area>_<name>``)."""
    path = REPO / "scripts" / f"{relative}.py"
    name = "script_" + relative.replace("/", "_")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module          # dataclasses and pickling look the module up by name
    spec.loader.exec_module(module)
    return module
