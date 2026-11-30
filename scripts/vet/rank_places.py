#!/usr/bin/env python
"""Rank vetted places by visible historical change (``judge_change.py`` output on ``build_pairs.py`` pairs).

Per place: the judged old/modern pairs that show the same part of the place (``same_place`` and some overlap), their
mean rating and the share of pairs with each kind of change; the same for the modern-vs-modern control pairs; and
``change = rating - control rating`` (what the old photos add over the judge's baseline for the place). Joined with
the census counts (``scene_stats.csv``: old photos and how many match a modern posed photo) and the shortlist
(Wikidata inception, events, held-out flag). Writes ``<dir>/ranking.csv`` sorted by ``score`` = change x
min(1, matched old photos / 20) (a place needs both visible change and enough old views of it).

    .venv/bin/python scripts/vet/rank_places.py data/vet/candidates
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

FLAGS = ["built_or_demolished", "altered", "traffic", "people", "street", "vegetation", "ground"]


def main() -> None:
    root = Path(sys.argv[1])
    j = pd.DataFrame([json.loads(line) for line in (root / "judged.jsonl").read_text().splitlines() if line.strip()])
    j = j[(j.same_place == True) & (j.overlap.isin(["small", "large"])) & j.rating.notna()]  # noqa: E712
    for f in FLAGS:
        j[f] = j[f].fillna(False).astype(bool)
    real, ctrl = j[~j.control.astype(bool)], j[j.control.astype(bool)]
    per = real.groupby("scene_id").agg(pairs=("rating", "size"), rating=("rating", "mean"),
                                       **{f: (f, "mean") for f in FLAGS},
                                       oldest=("a_year", "min"), example=("changes", lambda s: "; ".join(
                                           sorted({c for cs in s if isinstance(cs, list) for c in cs[:1]})[:4])))
    per = per.join(ctrl.groupby("scene_id").agg(control_pairs=("rating", "size"), control_rating=("rating", "mean")))
    per["change"] = per.rating - per.control_rating.fillna(0)
    stats = pd.read_csv(root / "scene_stats.csv").set_index("scene_id")
    short = pd.read_csv(root / "shortlist.csv").set_index("scene_id")[
        ["heldout", "qid", "inception", "dissolved", "events", "classes", "shared_with_training"]]
    t = stats.join(per, how="left").join(short, how="left")
    t["score"] = t.change.fillna(0) * (t.old_matched_06.fillna(0) / 20).clip(upper=1)
    t = t.sort_values("score", ascending=False)
    t.round(3).to_csv(root / "ranking.csv")
    cols = ["scene", "heldout", "old_photos", "old_matched_06", "pairs", "rating", "control_rating", "change",
            "built_or_demolished", "altered", "traffic", "score"]
    print(t[cols].head(40).round(2).to_string())


if __name__ == "__main__":
    main()
