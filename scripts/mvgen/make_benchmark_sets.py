#!/usr/bin/env python
"""The test set of the benchmark against Neural Scene Chronology: view sets whose targets no run trained on.

Each set is 3 references (the input photos) and 5 targets of ANOTHER period, so that the date has to say what the
targets show: ``inputs_after`` sets have old targets and modern references, ``inputs_before`` sets the reverse.

* Held-out scenes (``data/multiscene_plan/scenes_heldout.txt``; no view of them was ever trained on): per scene and
  target period, one set drawn by the training sampler with every reference from the other period
  (``scripts/mvgen/scene_sets.py``'s rule), with a fixed seed that no earlier experiment used, so that the sets are
  not chosen by looking at results. A scene without an anchor in a period gets no set for it.
* Notre-Dame (a training scene): the look1 evaluation sets (``configs/look1_eval_sets.json``) whose targets are on
  the other side of the 2019 fire: ``modern->after`` (inputs before) and ``after->modern`` (inputs after); set index
  ``--nd-index`` of each (not set 0, which picked the demo views). Only targets that the runs held out are scored
  (look1's ``scored`` flags).

    python scripts/mvgen/make_benchmark_sets.py --out data/benchmark/nsc/sets.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig
from timemachine.mvgen.multiscene import scene_edges

REPO = Path(__file__).resolve().parents[2]
ND = REPO / "data" / "datasets" / "25512_model0_v2"


def heldout_scene_sets(folder: Path, seed: int) -> list[dict]:
    edges = scene_edges(folder)
    config = ViewSamplingConfig(period_edges=edges, cross_period_prob=1.0)
    scene = MVGenScene(folder, config, seed=seed, require_depth=True, scale="scene")
    n_periods = len(edges) + 1
    out = []
    for period in range(n_periods):
        if not (scene.period[scene.anchors] == period).any():
            continue
        scene.config = replace(config, anchor_period_weights=tuple(float(p == period) for p in range(n_periods)))
        for attempt in range(200):
            rows, n_ref = scene.draw(attempt, epoch=0, seed=seed)
            if not (scene.period[rows[:n_ref]] == period).any():      # every reference from another period
                break
        else:
            continue
        dates = scene.dates[rows]
        direction = "inputs_after" if dates[:n_ref].min() > dates[n_ref:].max() else (
            "inputs_before" if dates[:n_ref].max() < dates[n_ref:].min() else "mixed")
        out.append({"name": f"{folder.name}/p{period}", "dataset": str(folder), "rows": [int(r) for r in rows],
                    "n_ref": int(n_ref), "direction": direction, "scored": [True] * (len(rows) - n_ref),
                    "dates": [round(float(d), 3) for d in dates], "source": f"sampler seed {seed}, target period {period}"})
    return out


def notre_dame_sets(index: int) -> list[dict]:
    plan = json.loads((REPO / "configs" / "look1_eval_sets.json").read_text())
    scene = MVGenScene(ND, ViewSamplingConfig(period_edges=tuple(plan["period_edges"])), require_depth=False)
    out = []
    for cell, direction in (("modern->after", "inputs_before"), ("after->modern", "inputs_after")):
        s = plan["cells"][cell]["sets"][index]
        rows = [int(r) for r in s["rows"]]
        out.append({"name": f"25512_model0_v2/{s['name']}", "dataset": str(ND), "rows": rows, "n_ref": int(s["n_ref"]),
                    "direction": direction, "scored": [bool(x) for x in s["scored"]],
                    "dates": [round(float(scene.dates[r]), 3) for r in rows],
                    "source": f"configs/look1_eval_sets.json {cell} set {index}"})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--nd-index", type=int, default=1)
    parser.add_argument("--scenes", nargs="*", help="held-out folder names (default: every held-out scene)")
    args = parser.parse_args()
    held = [Path(p) for p in (REPO / "data/multiscene_plan/scenes_heldout.txt").read_text().split()]
    if args.scenes:
        held = [p for p in held if p.name in args.scenes]
    sets = []
    for folder in held:
        found = heldout_scene_sets(folder, args.seed)
        print(f"{folder.name}: {[(s['name'], s['direction'], s['dates']) for s in found]}", flush=True)
        sets += found
    sets += notre_dame_sets(args.nd_index)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sets, indent=1))
    print(f"{len(sets)} sets, {sum(sum(s['scored']) for s in sets)} scored targets -> {args.out}")


if __name__ == "__main__":
    main()
