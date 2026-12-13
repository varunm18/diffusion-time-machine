#!/usr/bin/env python
"""Map every unit of code (one Python file) to the test files that exercise it, as a Markdown table.

A test file exercises a unit when it imports the module (``timemachine.mvgen.data``, ``src.viz.splat``,
``data_pipeline.date_parser``) or loads the script (``load_script("mvgen/train_multi")``, a path such as
``scripts/mvgen/render.py``, or ``scripts.recon.anysplat_path``). The number of test functions of each test
file is counted from its source (parametrised cases count once). Used to write ``tests/UNITS.md``:

    python tests/unit_map.py > tests/UNITS.md
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
UNIT_ROOTS = ("src/timemachine", "src/viz", "scripts", "data_pipeline", "paper/figures")
GROUPS = [  # (heading, path prefix) in the order of the table
    ("The method: date-conditioned MVGenMaster (`src/timemachine/mvgen`)", "src/timemachine/mvgen/"),
    ("Date encodings, LoRA, which views see a date (`src/timemachine/conditioning`)", "src/timemachine/conditioning/"),
    ("Dating Commons photos (`src/timemachine/dating`)", "src/timemachine/dating/"),
    ("MegaScenes access (`src/timemachine/megascenes`)", "src/timemachine/megascenes/"),
    ("Posing old photos (`src/timemachine/posing`)", "src/timemachine/posing/"),
    ("Datasets, hold-outs, splits, metrics (`src/timemachine/data`, `eval`, `analysis`, `config.py`)",
     ("src/timemachine/data/", "src/timemachine/eval/", "src/timemachine/analysis/", "src/timemachine/config.py")),
    ("First backbone, SEVA (`src/timemachine/seva`, kept for reference)", "src/timemachine/seva/"),
    ("3D reconstruction and splatting (`src/viz`)", "src/viz/"),
    ("Scripts: method (`scripts/mvgen`)", "scripts/mvgen/"),
    ("Scripts: data (`scripts/data`, `scripts/iconic`, `scripts/vet`)", ("scripts/data/", "scripts/iconic/", "scripts/vet/")),
    ("Scripts: baselines and 3D (`scripts/nsc`, `scripts/recon`, top-level scripts)",
     ("scripts/nsc/", "scripts/recon/", "scripts/run_", "scripts/splat_")),
    ("Scripts: SEVA (`scripts/seva`, kept for reference)", "scripts/seva/"),
    ("First data-pipeline prototype (`data_pipeline`)", "data_pipeline/"),
    ("Paper figures and tables (`paper/figures`)", "paper/figures/"),
]


def units() -> list[Path]:
    """Every non-empty Python file under the unit roots, except package ``__init__`` files without code."""
    found = []
    for root in UNIT_ROOTS:
        for path in sorted((REPO / root).rglob("*.py")):
            text = path.read_text(errors="ignore")
            if "__pycache__" in path.parts or not text.strip():
                continue
            if path.name == "__init__.py" and not re.search(r"^(def|class) ", text, re.M):
                continue
            found.append(path.relative_to(REPO))
    return found


def patterns(unit: Path) -> list[re.Pattern]:
    """How a test file refers to ``unit``."""
    parts = unit.with_suffix("").parts
    if parts[0] == "src" and parts[-1] == "__init__":       # a package's own code: imported as the package
        package = ".".join(parts[1:-1]) if parts[1] == "timemachine" else ".".join(parts[:-1])
        return [re.compile(rf"^\s*import {re.escape(package)}(\s+as\s|\s*$)", re.M),
                re.compile(rf"^\s*from {re.escape(package)} import", re.M)]
    if parts[0] == "src":
        module = ".".join(parts[1:]) if parts[1] == "timemachine" else ".".join(parts)
        package, name = module.rsplit(".", 1)
        return [re.compile(rf"\b{re.escape(module)}\b"),
                re.compile(rf"from {re.escape(package)} import\s*\(?[^)]*?\b{name}\b", re.S)]
    if parts[0] == "data_pipeline":
        return [re.compile(rf"\bdata_pipeline\.{parts[1]}\b")]
    if parts[0] == "paper":             # imported by name with paper/figures on the path
        return [re.compile(rf"\bimport {parts[-1]}\b"), re.compile(rf"importorskip\(\s*[\"']{parts[-1]}[\"']")]
    rel = "/".join(parts[1:])                                     # scripts/<rel>.py
    found = [re.compile(rf"load_script\(\s*[\"']{re.escape(rel)}[\"']"), re.compile(rf"scripts/{re.escape(rel)}\.py"),
             re.compile(rf"\bscripts\.{re.escape('.'.join(parts[1:]))}\b")]
    if len(parts) == 3:                 # scripts/<area>/<name>.py: a path built from its parts, with the area named
        area, name = parts[1], parts[2]
        found.append(re.compile(rf"[\"']{area}[\"']\s*/\s*[\"']{name}\.py[\"']"))
        if area == "mvgen":             # the older test files' own loader takes the bare name of an mvgen script
            found.append(re.compile(rf"load_script\(\s*[\"']{name}[\"']"))
    return found


def test_files() -> dict[Path, str]:
    return {p.relative_to(REPO): p.read_text(errors="ignore") for p in sorted((REPO / "tests").rglob("test_*.py"))}


def count_tests(text: str) -> int:
    return len(re.findall(r"^\s*(?:async\s+)?def test_", text, re.M))


def main() -> None:
    tests = test_files()
    covered: dict[Path, list[Path]] = defaultdict(list)
    for unit in units():
        for test, text in tests.items():
            if any(p.search(text) for p in patterns(unit)):
                covered[unit].append(test)
    print("# Units of code and their tests\n")
    print("Written by `python tests/unit_map.py > tests/UNITS.md`. A unit is one Python file; its tests are the test "
          "files that import it or load it as a script (with their number of test functions). How to run them: "
          "[`tests/README.md`](README.md).\n")
    all_units = units()
    with_tests = sum(1 for u in all_units if covered[u])
    print(f"**{with_tests} of {len(all_units)} units have tests; "
          f"{sum(count_tests(t) for t in tests.values())} test functions in {len(tests)} test files.**\n")
    for heading, prefix in GROUPS:
        prefixes = prefix if isinstance(prefix, tuple) else (prefix,)
        rows = [u for u in all_units if any(str(u).startswith(p) for p in prefixes)]
        if not rows:
            continue
        print(f"## {heading}\n\n| Unit | Tests |\n|---|---|")
        for unit in rows:
            cells = ", ".join(f"[`{t.relative_to('tests')}`]({t.relative_to('tests')}) ({count_tests(tests[t])})"
                              for t in covered[unit]) or "none"
            print(f"| `{unit}` | {cells} |")
        print()


if __name__ == "__main__":
    main()
