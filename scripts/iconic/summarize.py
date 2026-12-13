#!/usr/bin/env python
"""Per-place summary of the harvest: old photos outside vs inside MegaScenes, by decade, and how many match.

Counts "old photos" as kinds ``photo`` and ``unknown`` (probably photos) in the place's old window (``era ==
"main"``: by 1960, by 1973 for the Sydney Opera House); postcards and 1961-1990 photos are counted in their own
columns. "Matched" means the best DINOv2 similarity to a modern posed photo is at least 0.6 (or 0.5, 0.4).

Where the place changed a lot (a ruin vs the intact building, a construction site vs the finished building), true old
views often score only 0.3-0.5, so ``manual_review.csv`` (written by hand after looking at the contact sheets) adds
how many old-window images really show the place, as photos and as postcards, and down to which similarity the
sheets were checked. The recommendation uses those counts when present (>= 15 true views: pose; 10-14: maybe; else
skip), else the automatic counts (>= 15 matched at 0.6: pose; >= 15 at 0.5 or >= 10 at 0.6: look first; else skip).

Writes ``data/iconic/summary.csv`` and prints it as a Markdown table.

    .venv/bin/python scripts/iconic/summarize.py
"""
from __future__ import annotations

import re
from functools import cache

import pandas as pd

from old_photos import MIN_CONFIDENCE
from places import PLACES, Place
from timemachine.config import DataPaths
from timemachine.megascenes.index import load_categories

PATHS = DataPaths()
OUT = PATHS.root / "iconic"
PHOTO_KINDS = ("photo", "unknown")
ENOUGH = 15
TRAINING_LISTS = ("scenes_train.txt", "scenes_train_ms1.txt", "scenes_train_ms2.txt")


@cache
def training_scenes() -> frozenset[str]:
    """Names of the scenes any multi-scene run trained on (dataset paths ``.../<scene_id>_model<k>`` in the lists)."""
    ids = set()
    for name in TRAINING_LISTS:
        path = PATHS.root / "multiscene_plan" / name
        if path.exists():
            ids |= {int(m.group(1)) for m in re.finditer(r"/(\d+)_model", path.read_text())}
    return frozenset(scene for scene, sid in load_categories(PATHS.categories).items() if sid in ids)


def by_decade(old: pd.DataFrame) -> str:
    """``"1900s:3 1910s:5 ... wide:2"`` (``wide``: dated only to a range wider than 20 years)."""
    counts = old.decade.value_counts().sort_index()
    text = " ".join(f"{d}s:{n}" for d, n in counts.items())
    wide = int(old.decade.isna().sum())
    return f"{text} wide:{wide}" if wide else text


def scene_old_count(place: Place) -> int:
    """Old real photos in the MegaScenes scene itself, by the repo's census tables (same window and confidence)."""
    dates = pd.read_parquet(PATHS.dates_table(place.scene_id))
    return int(((dates.medium == "photo") & (dates.date_hi <= place.main_until + 1)
                & (dates.date_confidence >= MIN_CONFIDENCE)).sum())


def recommend(row: dict) -> str:
    """From the manual count of true views if there is one, else from the automatic matches."""
    if pd.notna(row.get("true_views")):
        views = int(row["true_views"])
        return "pose" if views >= ENOUGH else "maybe" if views >= 10 else "skip"
    if row["matched_06"] >= ENOUGH:
        return "pose"
    if row["matched_05"] >= ENOUGH or row["matched_06"] >= 10:
        return "look first"
    return "skip"


def summarize_place(place: Place) -> dict | None:
    folder = OUT / str(place.scene_id)
    if not (folder / "matches.parquet").exists():
        return None
    files = pd.read_parquet(folder / "files.parquet", columns=["file_key"])
    m = pd.read_parquet(folder / "matches.parquet")
    modern = pd.read_parquet(folder / "modern.parquet")
    main = m[(m.era == "main") & m.kind.isin(PHOTO_KINDS)]
    cards = m[(m.era == "main") & (m.kind == "postcard")]
    late = m[(m.era == "late") & m.kind.isin(PHOTO_KINDS)]
    row = {
        "scene_id": place.scene_id, "place": place.label, "old_window": f"<= {place.main_until}",
        "harvested_files": len(files),
        "old_photos": len(main),
        "old_outside_megascenes": int((~main.in_megascenes).sum()),
        "old_inside_megascenes": int(main.in_megascenes.sum()),
        "scene_old_photos_census": scene_old_count(place),
        "old_kind_unknown": int((main.kind == "unknown").sum()),
        "old_in_training_scenes": int(main.megascenes_scenes.map(lambda s: bool(set(s) & training_scenes())).sum()),
        "old_by_decade": by_decade(main),
        "modern_posed": len(modern),
        "matched_06": int((main.similarity >= 0.6).sum()),
        "matched_05": int((main.similarity >= 0.5).sum()),
        "matched_04": int((main.similarity >= 0.4).sum()),   # looser: distant views of the place score 0.3-0.5
        "matched_06_outside_megascenes": int(((main.similarity >= 0.6) & ~main.in_megascenes).sum()),
        "matched_06_not_posed": int(((main.similarity >= 0.6) & ~main.posed_in_scene).sum()),
        "old_posed_in_scene": int(main.posed_in_scene.sum()),
        "postcards": len(cards),
        "postcards_matched_06": int((cards.similarity >= 0.6).sum()),
        "late_photos_to_1990": len(late),
        "late_matched_06": int((late.similarity >= 0.6).sum()),
    }
    return row


def markdown_table(df: pd.DataFrame) -> str:
    """A GitHub Markdown table (pandas' ``to_markdown`` needs ``tabulate``, which the venv lacks)."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main() -> None:
    rows = [r for r in map(summarize_place, PLACES) if r is not None]
    if not rows:
        print("no place has been matched yet (scripts/iconic/match.py writes matches.parquet)")
        return
    table = pd.DataFrame(rows)
    review = OUT / "manual_review.csv"
    if review.exists():
        table = table.merge(pd.read_csv(review).drop(columns=["place"], errors="ignore"), on="scene_id", how="left")
    table["recommendation"] = [recommend(r) for r in table.to_dict("records")]
    table.to_csv(OUT / "summary.csv", index=False)
    cols = {"place": "place", "old_window": "window", "old_outside_megascenes": "old outside MS",
            "old_inside_megascenes": "old inside MS", "matched_06": "≥0.6", "matched_05": "≥0.5", "matched_04": "≥0.4",
            "postcards_matched_06": "cards ≥0.6", "late_matched_06": "late ≥0.6", "true_views": "true views",
            "matched_06_outside_megascenes": "≥0.6 outside MS",
            "modern_posed": "modern posed", "recommendation": "recommendation"}
    cols = {k: v for k, v in cols.items() if k in table}
    print(markdown_table(table[list(cols)].rename(columns=cols)))
    print()
    print(markdown_table(table[["place", "old_by_decade"]]))


if __name__ == "__main__":
    main()
