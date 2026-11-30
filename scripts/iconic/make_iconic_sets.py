#!/usr/bin/env python
"""View sets of the iconic changed places (``data/iconic``, folders under ``datasets_iconic``), for the benchmark tools.

Same format as ``scripts/mvgen/make_benchmark_sets.py`` (``benchmark_render.py``, ``benchmark_score.py`` and
``benchmark_grids.py`` read it). Every set has 3 references and 5 targets from another era, all co-visible, drawn by a
fixed rule with a fixed seed (not by looking at results):

* ``old targets`` (inputs after): 5 old views that share modern partners (views from 2000 on with reliable depth,
  >= ``--min-shared`` common 3D points), and the 3 modern views that share the most points with them. A place with a
  dated event in its old photos gets one such set per side of it (Hiroshima: the bomb, 6 August 1945; Coventry: the
  Blitz, 14 November 1940).
* ``old references`` (inputs before): 3 old views with reliable depth that share partners, and the 5 modern views
  that share the most points with them.

Old = the place's "then" window (by 1960; Sydney Opera House 1959-1973, its construction). Several sets of a place
never share a target.

    .venv/bin/python scripts/iconic/make_iconic_sets.py --out data/benchmark/iconic/sets.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/fs/nexus-projects/wildnvs/diffusion-time-machine/datasets_iconic")
PLACES = {  # folder: (name, then-window (from, to), event edges inside it)
    "537_model0": ("Stari Most", (1800, 1960), ()),
    "261113_model0": ("Piccadilly Circus", (1800, 1960), ()),
    "160281_model0": ("Hiroshima Peace Memorial", (1800, 1960), (1945.6,)),
    "27953_model0": ("Coventry Cathedral", (1800, 1960), (1940.87,)),
    "102311_model3": ("Sydney Opera House", (1959, 1973.5), ()),
}


def depth_ok(folder: Path, n: int) -> np.ndarray:
    stats = pd.read_parquet(folder / "depth_stats.parquet")
    ok = np.zeros(n, dtype=bool)
    ok[stats["row"].to_numpy()] = stats["ok"].to_numpy(dtype=bool)
    return ok


def best_partners(covis: np.ndarray, rows: list[int], pool: np.ndarray, k: int, min_shared: int) -> list[int]:
    """The ``k`` views of ``pool`` sharing the most points with ``rows`` in all (each with at least one of them)."""
    shared = covis[np.ix_(pool, rows)].astype(np.int64)
    score = np.where((shared >= min_shared).any(1), shared.sum(1), -1)
    order = np.argsort(-score, kind="stable")
    return [int(pool[i]) for i in order[:k] if score[i] > 0]


def draw_sets(folder: Path, name: str, window: tuple[float, float], edges: tuple[float, ...], seed: int,
              min_shared: int) -> list[dict]:
    views = pd.read_parquet(folder / "views.parquet")
    covis = np.load(folder / "covisibility.npy")
    ok = depth_ok(folder, len(views)) & views["usable"].to_numpy(dtype=bool)
    date = views["date_mid"].to_numpy()
    old = np.flatnonzero((date >= window[0]) & (date < window[1]) & views["usable"].to_numpy(dtype=bool))
    modern = np.flatnonzero((date >= 2000) & ok)
    rng = np.random.default_rng(seed)
    sets, used = [], set()

    def record(kind, refs, targets, era):
        rows = [int(r) for r in refs] + [int(t) for t in targets]
        dates = [round(float(date[r]), 3) for r in rows]
        direction = "inputs_after" if min(dates[:3]) > max(dates[3:]) else (
            "inputs_before" if max(dates[:3]) < min(dates[3:]) else "mixed")
        sets.append({"name": f"{folder.name}/{kind}{era}", "place": name, "dataset": str(folder), "rows": rows,
                     "n_ref": 3, "direction": direction, "scored": [True] * len(targets), "dates": dates,
                     "source": f"make_iconic_sets.py seed {seed}, min_shared {min_shared}"})

    # old targets, one set per era between the event edges
    bounds = [window[0], *edges, window[1]]
    for e in range(len(bounds) - 1):
        era = old[(date[old] >= bounds[e]) & (date[old] < bounds[e + 1])]
        has_partner = era[(covis[np.ix_(era, modern)] >= min_shared).any(1)] if len(era) else era
        for seed_view in rng.permutation(has_partner):
            if seed_view in used:
                continue
            partners = modern[covis[seed_view, modern] >= min_shared]
            candidates = [t for t in has_partner if t not in used]
            together = sorted(candidates, key=lambda t: -int((covis[t, partners] >= min_shared).sum()))
            targets = [seed_view] + [t for t in together if t != seed_view][:4]
            if len(targets) < 5:
                break
            refs = best_partners(covis, targets, modern, 3, min_shared)
            if len(refs) < 3:
                continue
            record("old_targets", refs, targets, f"_era{e}" if edges else "")
            used.update(targets)
            break
    # old references, then modern targets
    old_ref = old[ok[old]]
    for seed_view in rng.permutation(old_ref):
        mates = [r for r in old_ref if r != seed_view and covis[seed_view, r] >= min_shared]
        if len(mates) < 2:
            mates = sorted([r for r in old_ref if r != seed_view], key=lambda r: -int(covis[seed_view, r]))
        refs = [seed_view] + mates[:2]
        targets = best_partners(covis, refs, modern, 5, min_shared)
        if len(targets) == 5:
            record("old_references", refs, targets, "")
            break
    return sets


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--min-shared", type=int, default=20)
    args = p.parse_args()
    sets = []
    for folder, (name, window, edges) in PLACES.items():
        found = draw_sets(ROOT / folder, name, window, edges, args.seed, args.min_shared)
        print(f"{name}: " + "; ".join(f"{s['name'].split('/')[1]} {s['direction']} {s['dates']}" for s in found),
              flush=True)
        sets += found
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(sets, indent=1))
    print(f"{len(sets)} sets, {sum(len(s['scored']) for s in sets)} targets -> {args.out}")


if __name__ == "__main__":
    main()
