#!/usr/bin/env python
"""Places that could test the date: enough dated old photos and a modern reconstruction, never trained on.

From the census tables of every processed scene (``data/tables/{dates,poses}``), per scene: real photographs dated
by 1960 (``date_hi <= 1960``, ``date_confidence >= 0.5``), how many are posed, and the modern (2005+) photos posed in
the largest model. Kept: ``--min-old`` old photos and ``--min-modern`` modern posed photos. Dropped: places in the
training lists (ms1 and ms2 datasets) and scenes sharing more than ``--max-shared`` of their files with them; the
held-out places are kept and flagged (they are the current test places). Joined with the Wikidata change history
(``data/multiscene_plan/change/wikidata_change.parquet``) and the class labels. Writes ``<out>`` (CSV with a
``place`` label for the judge's prompt).

    .venv/bin/python scripts/vet/select_shortlist.py --out data/vet/shortlist.csv
"""
from __future__ import annotations

import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd

from timemachine.config import DataPaths

PLAN = Path("data/multiscene_plan")


def scene_ids(listing: Path) -> set[int]:
    return {int(re.match(r"(\d+)_model", Path(line.strip()).name).group(1))
            for line in listing.read_text().splitlines() if line.strip()}


def file_key(name: str) -> str:
    return unicodedata.normalize("NFC", name.rsplit("/", 1)[-1]).replace(" ", "_")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-old", type=int, default=15)
    p.add_argument("--min-modern", type=int, default=60)
    p.add_argument("--max-shared", type=float, default=0.2)
    args = p.parse_args()
    paths = DataPaths()
    scenes = pd.read_parquet(paths.scene_table)[["scene_id", "scene", "n_files"]]
    train = scene_ids(PLAN / "scenes_train_ms2.txt") | scene_ids(PLAN / "scenes_train_ms1.txt")
    heldout = scene_ids(PLAN / "scenes_heldout.txt")
    rows = []
    for f in (paths.tables / "dates").glob("*.parquet"):
        if not f.stem.isdigit():
            continue
        sid = int(f.stem)
        try:
            dates = pd.read_parquet(f, columns=["file_key", "date_lo", "date_hi", "date_mid", "date_confidence", "medium"])
        except Exception:               # a scene whose dating failed (empty table without these columns)
            continue
        pf = paths.tables / "poses" / f"{sid}.parquet"
        poses = pd.read_parquet(pf, columns=["model", "file_key"]) if pf.exists() else pd.DataFrame(columns=["model", "file_key"])
        photos = dates[dates.medium == "photo"]
        old = photos[(photos.date_hi <= 1960) & (photos.date_confidence >= 0.5)]
        biggest = poses.groupby("model").size().idxmax() if len(poses) else None
        in_big = set(poses[poses.model == biggest].file_key) if biggest is not None else set()
        rows.append({"scene_id": sid, "old_photos": len(old), "old_pre1920": int((old.date_hi <= 1920).sum()),
                     "old_posed": int(old.file_key.isin(set(poses.file_key)).sum()),
                     "old_posed_big": int(old.file_key.isin(in_big).sum()),
                     "modern_posed_big": int(photos[photos.file_key.isin(in_big) & (photos.date_lo >= 2005)].shape[0]),
                     "decades": int((old.date_mid // 10).nunique())})
    t = pd.DataFrame(rows).merge(scenes, on="scene_id")
    t = t[(t.old_photos >= args.min_old) & (t.modern_posed_big >= args.min_modern)]
    t["heldout"] = t.scene_id.isin(heldout)
    t = t[~t.scene_id.isin(train)]
    # files shared with training places (the same photos under several categories)
    index = pd.read_parquet(paths.images_index, columns=["cat", "image"])
    index["file_key"] = index["image"].map(file_key)
    train_names = set(scenes[scenes.scene_id.isin(train)].scene)
    train_files = set(index[index.cat.isin(train_names)].file_key)
    shared = index[index.cat.isin(set(t.scene))].drop_duplicates(["cat", "file_key"]).assign(
        shared=lambda d: d.file_key.isin(train_files)).groupby("cat").shared.mean()
    t["shared_with_training"] = t.scene.map(shared).fillna(0).round(3)
    t = t[(t.shared_with_training <= args.max_shared) | t.heldout]
    qid = pd.read_parquet(PLAN / "beyond/proxies/scene_qid_classes.parquet")
    wd = pd.read_parquet(PLAN / "change/wikidata_change.parquet")
    t = t.merge(qid, on="scene", how="left").merge(wd, on="qid", how="left")
    t["place"] = t.scene.str.replace("_", " ")
    t = t.sort_values("old_photos", ascending=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(args.out, index=False)
    print(f"{len(t)} places ({int(t.heldout.sum())} held out); old photos median {t.old_photos.median():.0f}")


if __name__ == "__main__":
    main()
