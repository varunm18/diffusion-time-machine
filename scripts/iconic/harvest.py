#!/usr/bin/env python
"""Harvest every Commons file of an iconic place's categories and searches, and date it with the repo's own code.

For each place in ``places.py``:

1. walk its categories and run its searches (``sources.collect``), logging every category visited or skipped
   (``<out>/<scene_id>/walk.csv``);
2. look every file up in ``images_index.parquet`` (``image_name`` normalized with ``file_key``: NFC, spaces to
   underscores) to know which MegaScenes scenes already hold it;
3. metadata: files of a scene whose census table exists (``data/tables/image_metadata/<id>.parquet``, parsed from
   MegaScenes' ``raw_metadata.json``, i.e. the same Commons API output, crawled 2023-24) reuse that row; every other
   file is fetched live (``prop=imageinfo``, 50 titles per query, raw pages cached in ``raw_pages.jsonl.gz``) and
   parsed with ``timemachine.megascenes.metadata.parse_page``. This keeps the number of API calls low: a generic
   User-Agent gets about 10 calls per minute;
4. date and type every file with ``timemachine.dating.pipeline.date_metadata_table``, passing the harvested
   categories a file was found in (plus its MegaScenes subcategories) as its "subcategories";
5. write ``files.parquet`` (one row per file) and ``notes.md`` (the sources and why).

    .venv/bin/python scripts/iconic/harvest.py                 # every place
    .venv/bin/python scripts/iconic/harvest.py --place 160281  # one place
    .venv/bin/python scripts/iconic/harvest.py --place 160281 --dry-run   # walk only
"""
from __future__ import annotations

import argparse
import gzip
import json
import unicodedata
import zlib
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from commons import Commons
from places import BY_ID, PLACES, Place
from sources import Collected, collect
from timemachine.config import DataPaths
from timemachine.dating.pipeline import date_metadata_table
from timemachine.megascenes.index import file_key, load_categories
from timemachine.megascenes.metadata import parse_page, records_to_frame

PATHS = DataPaths()
OUT = PATHS.root / "iconic"
_MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".tif": "image/tiff",
         ".tiff": "image/tiff", ".gif": "image/gif", ".webp": "image/webp"}


# ----------------------------------------------------------------------------------------------------------------
# MegaScenes lookups
# ----------------------------------------------------------------------------------------------------------------
def megascenes_rows(keys: set[str]) -> pd.DataFrame:
    """Rows of ``images_index.parquet`` (``cat``, ``image``, ``file_key``) for the given file keys.

    The index stores names with spaces; both Unicode normal forms are looked up, then keys are re-normalized.
    """
    names = set()
    for key in keys:
        name = key.replace("_", " ")
        names |= {name, unicodedata.normalize("NFD", name)}
    hits = pq.read_table(PATHS.images_index, columns=["cat", "image", "image_name"],
                         filters=[("image_name", "in", sorted(names))]).to_pandas()
    hits["file_key"] = hits["image_name"].map(file_key)
    return hits[hits.file_key.isin(keys)][["cat", "image", "file_key"]]


def known_metadata(index_rows: pd.DataFrame, place: Place) -> pd.DataFrame:
    """Census metadata rows (one per file key) of files held by scenes with a local metadata table.

    The place's own scene is preferred; adds ``metadata_from`` (the scene) and ``bucket_scene_id``/``bucket_path``
    (where the image sits in the MegaScenes bucket).
    """
    scene_ids = load_categories(PATHS.categories)
    order = sorted(index_rows.cat.unique(), key=lambda c: c != place.scene)
    frames, seen = [], set()
    for cat in order:
        table = PATHS.image_metadata_table(scene_ids.get(cat, -1))
        if not table.exists():
            continue
        rows = index_rows[(index_rows.cat == cat) & ~index_rows.file_key.isin(seen)].drop_duplicates("file_key")
        meta = pd.read_parquet(table)
        meta = meta[meta.file_key.isin(set(rows.file_key))].drop_duplicates("file_key")
        meta = meta.assign(metadata_from=f"megascenes:{cat}", bucket_scene_id=scene_ids[cat],
                           bucket_path=meta.file_key.map(rows.set_index("file_key")["image"]))
        frames.append(meta)
        seen |= set(meta.file_key)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ----------------------------------------------------------------------------------------------------------------
# Live metadata (cached)
# ----------------------------------------------------------------------------------------------------------------
def load_cached_pages(path: Path) -> dict[str, dict]:
    """Raw API pages already fetched, keyed by ``File:`` title.

    A run killed mid-write leaves a truncated last gzip member: the pages read before it are kept and the file is
    rewritten cleanly, so later appends start from a valid file.
    """
    if not path.exists():
        return {}
    pages, truncated = {}, False
    with gzip.open(path, "rt", encoding="utf-8") as f:
        try:
            for line in f:
                page = json.loads(line)
                pages[page["title"]] = page
        except (EOFError, OSError, json.JSONDecodeError, zlib.error):
            truncated = True
    if truncated:
        print(f"  {path.name} was truncated; kept {len(pages)} pages", flush=True)
        tmp = path.with_name(path.name + ".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            f.writelines(json.dumps(p, ensure_ascii=False) + "\n" for p in pages.values())
        tmp.replace(path)
    return pages


def fetch_pages(api: Commons, titles: list[str], cache: Path) -> dict[str, dict]:
    """Metadata pages for ``titles``, fetching only those not cached yet (appended to the cache as they come)."""
    pages = load_cached_pages(cache)
    todo = [t for t in titles if t not in pages]
    print(f"  live metadata: {len(pages)} cached, {len(todo)} to fetch ({-(-len(todo) // 50)} calls)", flush=True)
    with gzip.open(cache, "at", encoding="utf-8") as f:
        for i in range(0, len(todo), 500):
            for page in api.imageinfo(todo[i:i + 500]):
                pages[page["title"]] = page
                f.write(json.dumps(page, ensure_ascii=False) + "\n")
            f.flush()
            print(f"    {min(i + 500, len(todo))}/{len(todo)}", flush=True)
    return pages


def live_metadata(pages: list[dict]) -> pd.DataFrame:
    """Parsed live pages, plus the fields ``parse_page`` does not keep (mime, thumbnail)."""
    meta = records_to_frame([parse_page(p) for p in pages])
    info = [p["imageinfo"][0] for p in pages]
    return meta.assign(metadata_from="commons_api", mime=[i.get("mime", "") for i in info],
                       thumb_url=[i.get("thumburl", "") for i in info],
                       description_url=[i.get("descriptionurl", "") for i in info])


# ----------------------------------------------------------------------------------------------------------------
# Putting it together
# ----------------------------------------------------------------------------------------------------------------
def build_table(api: Commons, place: Place, got: Collected, folder: Path) -> pd.DataFrame:
    """One dated row per harvested file."""
    title_key = {t: file_key(t) for t in got.found}
    index_rows = megascenes_rows(set(title_key.values()))
    known = known_metadata(index_rows, place)
    known_keys = set(known.file_key) if len(known) else set()
    pages = fetch_pages(api, [t for t, k in title_key.items() if k not in known_keys], folder / "raw_pages.jsonl.gz")
    live = live_metadata([pages[t] for t in got.found if t in pages and title_key[t] not in known_keys])
    if len(known):
        known = known.drop(columns=["scene_id"]).assign(
            mime=known.title.map(lambda t: _MIME.get(Path(t).suffix.lower(), "")), thumb_url="", description_url="")
    meta = pd.concat([known, live], ignore_index=True).drop_duplicates("file_key")

    # Harvest provenance, by file key; the categories a file was found in count as its subcategories for dating.
    found_in, sources = {}, {}
    for title, key in title_key.items():
        found_in.setdefault(key, set()).update(got.found_in.get(title, []))
        sources.setdefault(key, set()).update(got.found[title])
    ms_subcats = meta["subcats"] if "subcats" in meta.columns else [None] * len(meta)
    meta["subcats"] = [sorted({c.replace("_", " ") for c in [*_as_list(s), *found_in.get(k, ())]})
                       for s, k in zip(ms_subcats, meta.file_key)]
    dates = date_metadata_table(meta)
    out = meta.rename(columns={"date_source": "page_date_source"}).merge(dates, on="file_key", validate="one_to_one")
    out["found_in"] = out.file_key.map(lambda k: sorted(found_in.get(k, ())))
    out["sources"] = out.file_key.map(lambda k: sorted(sources.get(k, ())))
    out["found_by_search_only"] = out.sources.map(lambda s: all(x.startswith("search:") for x in s))
    scenes = index_rows.groupby("file_key")["cat"].agg(lambda c: sorted(set(c)))
    out["megascenes_scenes"] = out.file_key.map(lambda k: scenes.get(k, []))
    out["in_megascenes"] = out.megascenes_scenes.map(lambda s: place.scene in s)
    out["in_extra_scenes"] = out.megascenes_scenes.map(lambda s: any(c in place.extra_scenes for c in s))
    out["in_other_megascenes"] = out.megascenes_scenes.map(lambda s: any(c != place.scene for c in s))
    # Where each file sits in the MegaScenes bucket, if anywhere (old photos are fetched from there first).
    first = index_rows.drop_duplicates("file_key").set_index("file_key")
    out = out.reindex(columns=[*out.columns.drop(["bucket_path", "bucket_scene_id"], errors="ignore"),
                               "bucket_path", "bucket_scene_id"])
    out["bucket_path"] = out.bucket_path.fillna(out.file_key.map(first["image"]))
    out["bucket_scene_id"] = out.bucket_scene_id.fillna(
        out.file_key.map(first["cat"]).map(load_categories(PATHS.categories))).astype("Int64")
    out.insert(0, "scene_id", place.scene_id)
    return out


def _as_list(value: object) -> list:
    """A list from a list/array cell, [] for a missing one (None or NaN)."""
    return [] if value is None or isinstance(value, float) else list(value)


def write_notes(place: Place, walk: pd.DataFrame, files: pd.DataFrame, path: Path) -> None:
    """``notes.md``: what was harvested for the place and why, with file counts per source."""
    lines = [f"# {place.label} (MegaScenes scene {place.scene}, id {place.scene_id})", "", place.notes, "",
             "## Category sources", ""]
    for cat in place.categories:
        label = f"category:{cat.name}"
        visited = int(((walk.source == label) & (walk.status == "harvested")).sum())
        n_files = int(files.sources.map(lambda s, lab=label: lab in s).sum())
        extra = f"follows {cat.depth} level(s) of subcategories" if cat.depth else "own files only"
        only = f", only subcategories matching `{cat.only}`" if cat.only else ""
        lines.append(f"- **{cat.name}**: {cat.reason} ({extra}{only}). {visited} categories visited, "
                     f"{n_files} files.")
    lines += ["", "## Searches (full text over file pages)", ""]
    for s in place.searches:
        n_files = int(files.sources.map(lambda x, lab=f"search:{s.query}": lab in x).sum())
        lines.append(f"- `{s.query}`: {s.reason}. {n_files} files.")
    skipped = walk[walk.status.str.startswith("skipped")]
    lines += ["", "## Not followed", "",
              f"{len(skipped)} subcategories were skipped (interiors, artworks, people, maps, other monuments, "
              "later years; see `walk.csv` for each one and why)."]
    if place.skip:
        lines.append(f"Place-specific skip pattern: `{place.skip}`.")
    lines += ["", f"{len(files)} files in all, {int(files.in_megascenes.sum())} of them already in the MegaScenes "
              f"scene; metadata reused from MegaScenes for {int(files.metadata_from.str.startswith('megascenes').sum())}"
              f" files, fetched live for {int((files.metadata_from == 'commons_api').sum())}."]
    path.write_text("\n".join(lines) + "\n")


def harvest_place(api: Commons, place: Place, dry_run: bool = False) -> None:
    folder = OUT / str(place.scene_id)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"== {place.label} ({place.scene_id})", flush=True)
    walk_cache, listing_cache = folder / "collected.json", folder / "listings.json"
    if walk_cache.exists() and not dry_run:
        got = Collected.load(walk_cache)
    else:
        listings = json.loads(listing_cache.read_text()) if listing_cache.exists() else {}
        try:
            got = collect(api, place.categories, place.searches, place.skip, listings)
        finally:  # keep what was listed even if the walk fails halfway
            listing_cache.write_text(json.dumps(listings, ensure_ascii=False))
        got.save(walk_cache)
    walk = pd.DataFrame(got.log)
    walk.to_csv(folder / "walk.csv", index=False)
    print(f"  {len(got.found)} files from {walk[walk.status == 'harvested'].category.nunique()} categories and "
          f"{len(place.searches)} searches; {int(walk.status.str.startswith('skipped').sum())} subcats skipped "
          f"({api.requests} API requests so far)", flush=True)
    if dry_run:
        return
    files = build_table(api, place, got, folder)
    files.to_parquet(folder / "files.parquet", index=False)
    write_notes(place, walk, files, folder / "notes.md")
    print(f"  wrote {len(files)} files ({int(files.in_megascenes.sum())} already in the scene; "
          f"{api.requests} API requests so far)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--place", type=int, action="append", help="scene id (repeatable); default: every place")
    p.add_argument("--dry-run", action="store_true", help="walk the categories only (always re-walks)")
    args = p.parse_args()
    api = Commons()
    for place in [BY_ID[i] for i in args.place] if args.place else PLACES:
        harvest_place(api, place, args.dry_run)


if __name__ == "__main__":
    main()
