#!/usr/bin/env python
"""Pick the old photographs of each harvested place and download them (~960 px standard Commons thumbnails).

An old photo (see :func:`select_old`) is a raster image dated (``date_confidence >= MIN_CONFIDENCE``, so decade
categories count) with ``date_hi <= EXTRA_UNTIL + 1``, and either

* ``medium == "photo"`` (kind ``photo``),
* ``medium == "postcard"`` (kind ``postcard``: usually photographic, sometimes drawn; counted separately), or
* ``medium == "unknown"`` with nothing in its title, description or categories suggesting an artwork, map or
  document (kind ``unknown``; old files with no medium keyword in place categories are mostly photos).

Aerial and satellite views are left out (they cannot be posed with ground-level photos).

``era`` is ``main`` when the photo falls in the place's old window (``date_hi <= main_until + 1``: by 1960, or by
1973 for the Sydney Opera House) and ``late`` for the rest up to 1990 (e.g. Checkpoint Charlie's 1961-1989 years).
Images go to ``data/iconic/<scene_id>/images/<pageid>.jpg`` (cached): files MegaScenes already holds come from its
S3 bucket (shrunk to 1024 px), the others are Commons thumbnails at a standard width (960 px, or the largest standard
width below a narrower original; Wikimedia throttles original files and non-standard widths), fetched one at a time
under the client's rate limit.
Writes ``old_photos.parquet`` next to ``files.parquet``.

    .venv/bin/python scripts/iconic/old_photos.py            # every harvested place
    .venv/bin/python scripts/iconic/old_photos.py --place 537 --no-download
"""
from __future__ import annotations

import argparse
import fcntl
import io
import re
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

import timemachine.megascenes.s3 as s3
from commons import THUMB_WIDTH, Commons
from places import BY_ID, PLACES, Place
from timemachine.config import DataPaths

s3.USER_AGENT = "research-data-client/0.1"

OUT = DataPaths().root / "iconic"
MIN_CONFIDENCE = 0.3      # admits era categories ("X in the 1920s", confidence 0.35); build_pairs.py used 0.5
EXTRA_UNTIL = 1990        # also keep 1961-1990 photos, counted apart from the main window
RASTER = {"image/jpeg", "image/png", "image/tiff", "image/gif", "image/webp"}
STANDARD_WIDTHS = (120, 250, 330, 500, 960, 1280, 1920, 3840)   # Wikimedia's pre-rendered thumbnail widths
MIN_WIDTH = 250           # smaller originals are skipped
MAX_FAILURES_IN_A_ROW = 5
MAX_DECADE_WIDTH = 20     # years; wider dates ("before 1946") are old for sure but get no decade
BUCKET_SIDE = 1024        # files already in MegaScenes come from its bucket, shrunk to this size
_NOT_A_PHOTO = re.compile(
    r"\bpaint|drawing|\bdrawn\b|illustrat|engrav|etching|lithograph|woodcut|woodblock|ukiyo|poster|"
    r"\bmaps?\b|\bplans?\b|blueprint|elevation|stamp|\bcoins?\b|banknote|sketch|watercolou?r|aquarel|"
    r"\bin art\b|artwork|cartoon|comic|caricature|replica|diorama|\bmodel\b|newspaper|magazine|manuscript|"
    r"logo|emblem|coat of arms|\bflag\b|medal|gemälde|zeichnung|kupferstich|stahlstich|plakat|landkarte|"
    r"stadtplan|油絵|水彩|版画|浮世絵|錦絵|地図|図面",
    re.I,
)
_JAPANESE_POSTCARD = re.compile(r"絵葉書|絵はがき")
# Aerial and satellite views: real photos, but not ground-level views that could be posed with the place's photos.
_AERIAL = re.compile(r"\baerial\b|satellite|orthophoto|bird'?s[- ]eye|luftbild|vue aérienne|航空写真|空中写真|空撮",
                     re.I)


def looks_like_artwork(row: pd.Series) -> bool:
    """Title, description or categories mention an artwork, map or document."""
    text = " | ".join([row.title, row.object_name or "", (row.description or "")[:500],
                       *[c for c in row.categories]])
    return bool(_NOT_A_PHOTO.search(text))


def is_aerial(row: pd.Series) -> bool:
    """Title or categories say it is an aerial or satellite view."""
    return bool(_AERIAL.search(" | ".join([row.title, *row.categories])))


def kind_of(row: pd.Series) -> str | None:
    """``photo``, ``postcard``, ``unknown`` (probably a photo) or None (not a photo, or an aerial view)."""
    if is_aerial(row):
        return None
    if row.medium in ("photo", "postcard"):
        return row.medium
    if row.medium != "unknown":
        return None
    if _JAPANESE_POSTCARD.search(row.title):
        return "postcard"
    return None if looks_like_artwork(row) else "unknown"


def select_old(files: pd.DataFrame, place: Place) -> pd.DataFrame:
    """Old photographs of a place's harvested files, with ``kind`` and ``era`` columns."""
    dated = files[files.mime.isin(RASTER) & files.date_hi.notna() & (files.date_confidence >= MIN_CONFIDENCE)
                  & (files.date_hi <= EXTRA_UNTIL + 1)].copy()
    old = dated.assign(kind=[kind_of(row) for _, row in dated.iterrows()]).dropna(subset=["kind"])
    old["era"] = (old.date_hi <= place.main_until + 1).map({True: "main", False: "late"})
    old["loosely_dated"] = old.date_width > MAX_DECADE_WIDTH
    old["decade"] = (old.date_mid // 10 * 10).astype("Int64").mask(old.loosely_dated)
    old["image"] = [f"images/{pid}.jpg" for pid in old.pageid]
    return old.sort_values(["era", "date_mid"]).reset_index(drop=True)


def thumb_width_for(original_width: int) -> int | None:
    """The standard thumbnail width to request: 960 px, or the largest standard width below a smaller original."""
    if original_width > THUMB_WIDTH:
        return THUMB_WIDTH
    smaller = [w for w in STANDARD_WIDTHS if w < original_width]
    return max(smaller) if smaller and max(smaller) >= MIN_WIDTH else None


def thumb_url_for(url: str, width: int) -> str | None:
    """Standard-width thumbnail URL of an upload.wikimedia.org original (TIFFs render to JPEG, page 1)."""
    m = re.match(r"(https://upload\.wikimedia\.org/wikipedia/commons)/(\w/\w\w)/([^/?]+)$", (url or "").split("?")[0])
    if not m:
        return None
    base, hashed, name = m.groups()
    if name.lower().endswith((".tif", ".tiff")):
        return f"{base}/thumb/{hashed}/{name}/lossy-page1-{width}px-{name}.jpg"
    return f"{base}/thumb/{hashed}/{name}/{width}px-{name}"


def save_rgb(data: bytes, dest: Path, side: int | None = None) -> bool:
    """Decode an image and save it as RGB JPEG (shrunk to ``side`` px if given); False if it does not decode."""
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")  # originals may be rotated
    except Exception:  # noqa: BLE001 - a broken file is simply skipped
        return False
    if side:
        image.thumbnail((side, side), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    image.save(tmp, format="JPEG", quality=92)
    tmp.replace(dest)  # atomic: a killed run never leaves a truncated image that looks done
    return True


def fetch_from_commons(api: Commons, url: str, dest: Path) -> bool:
    """Download one Commons thumbnail and save it as RGB JPEG."""
    raw = dest.with_suffix(".download")
    try:
        return api.download(url, raw) and save_rgb(raw.read_bytes(), dest)
    finally:
        raw.unlink(missing_ok=True)


def fetch_old_photo(api: Commons, bucket: s3.MegaScenesBucket, row, dest: Path, commons: bool = True) -> bool:
    """One old photo: from the MegaScenes bucket if MegaScenes holds it, else a standard-width Commons thumbnail
    (never the original file: Wikimedia throttles those); cached."""
    if dest.exists():
        return True
    if isinstance(row.bucket_path, str) and row.bucket_path:
        try:
            if save_rgb(bucket.get(s3.image_key(int(row.bucket_scene_id), row.bucket_path)), dest, BUCKET_SIDE):
                return True
        except Exception:  # noqa: BLE001 - fall back to Commons
            pass
    if not commons:
        return False
    width = thumb_width_for(int(row.width))
    url = thumb_url_for(row.url, width) if width else None
    return bool(url) and fetch_from_commons(api, url, dest)


class Breaker:
    """Stops Commons downloads for the rest of the run after ``limit`` failures in a row (e.g. persistent 429s)."""

    def __init__(self, limit: int = MAX_FAILURES_IN_A_ROW):
        self.limit, self.failures = limit, 0

    @property
    def open(self) -> bool:
        return self.failures >= self.limit

    def record(self, ok: bool) -> None:
        self.failures = 0 if ok else self.failures + 1
        if self.open and not ok:
            print(f"    {self.limit} Commons downloads failed in a row: no more Commons downloads this run",
                  flush=True)


def download_all(old: pd.DataFrame, folder: Path, commons: bool = True, breaker: Breaker | None = None) -> pd.Series:
    """Fetch every old photo, one at a time (Wikimedia asks for serial requests); returns which are on disk.

    ``commons=False`` only takes what is on disk or in the MegaScenes bucket; so does an open ``breaker``.
    """
    api, bucket = Commons(retries=2), s3.MegaScenesBucket()
    breaker = breaker or Breaker()
    ok = pd.Series(False, index=old.index)
    for i, (idx, row) in enumerate(download_order(old).iterrows(), 1):
        dest = folder / row.image
        free = dest.exists() or isinstance(row.bucket_path, str)
        ok[idx] = fetch_old_photo(api, bucket, row, dest, commons and not breaker.open)
        if not free and commons and not breaker.open:
            breaker.record(bool(ok[idx]))
        if i % 50 == 0:
            print(f"    {i}/{len(old)} ({int(ok.sum())} on disk)", flush=True)
    return ok


def download_order(old: pd.DataFrame) -> pd.DataFrame:
    """Files in the MegaScenes bucket first (no Wikimedia request), then old-window photos, postcards, the rest."""
    cost = old.bucket_path.isna().astype(int)
    rank = (old.era != "main").astype(int) * 2 + (old.kind == "postcard").astype(int)
    return old.assign(_cost=cost, _rank=rank).sort_values(["_cost", "_rank", "date_mid"])


@contextmanager
def download_lock():
    """One downloader at a time across processes (all of them share the cluster's IP and its Wikimedia quota)."""
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ".download.lock", "w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--place", type=int, action="append", help="scene id (repeatable); default: every place")
    p.add_argument("--no-download", action="store_true", help="select only")
    p.add_argument("--bucket-only", action="store_true", help="fetch only what the MegaScenes bucket holds")
    p.add_argument("--main-only", action="store_true", help="download only photos of the old window (era 'main')")
    args = p.parse_args()
    breaker = Breaker()
    for place in [BY_ID[i] for i in args.place] if args.place else PLACES:
        folder = OUT / str(place.scene_id)
        if not (folder / "files.parquet").exists():
            print(f"{place.label}: not harvested yet")
            continue
        old = select_old(pd.read_parquet(folder / "files.parquet"), place)
        if not args.no_download:
            todo = old[old.era == "main"] if args.main_only else old
            with download_lock():
                download_all(todo, folder, not args.bucket_only, breaker)
        old["downloaded"] = old.image.map(lambda rel: (folder / rel).exists())
        old.to_parquet(folder / "old_photos.parquet", index=False)
        main_era = old[old.era == "main"]
        print(f"{place.label}: {len(old)} old ({len(main_era)} by {place.main_until}: "
              f"{main_era.kind.value_counts().to_dict()}; {int((~main_era.in_megascenes).sum())} not in MegaScenes)",
              flush=True)


if __name__ == "__main__":
    main()
