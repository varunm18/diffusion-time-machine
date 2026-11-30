#!/usr/bin/env python
"""Contact sheets of each place's old photos next to their best modern match (light CPU work).

One pair per old photo, old on the left and its best-matching modern posed photo on the right, flush; pairs sorted
by similarity (best first) and packed into rows. Labels are white text with a thin dark outline drawn on the image
(no band): on the old photo its year (or decade/range when that is all the date says) and the similarity, plus
``postcard``/``medium?`` for those kinds, ``in MS`` when the file is already in the MegaScenes scene and ``posed`` when it is
already registered in one of the scene's COLMAP models; on the modern
photo its year. Sheets: ``data/iconic/<scene_id>/contact_main_NN.jpg`` (the place's old window) and
``contact_late_NN.jpg`` (1961-1990 photos, where the old window ends at 1960).

    .venv/bin/python scripts/iconic/contact_sheet.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from places import BY_ID, PLACES
from timemachine.config import DataPaths

OUT = DataPaths().root / "iconic"
HEIGHT = 260            # panel height
MAX_ASPECT = 1.8        # wider panels are center-cropped to this aspect
SHEET_WIDTH = 2000
GAP = 10                # between pairs (the two panels of a pair are flush)
PAIRS_PER_SHEET = 36
FONTS = ("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf")


def font(size: int) -> ImageFont.ImageFont:
    """DejaVu Sans Bold (its path differs between login and compute nodes), else PIL's default font."""
    for path in FONTS:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def panel(path: Path) -> Image.Image:
    """An image scaled to HEIGHT, center-cropped if wider than MAX_ASPECT."""
    image = Image.open(path).convert("RGB")
    w, h = image.size
    if w / h > MAX_ASPECT:
        new_w = int(h * MAX_ASPECT)
        image = image.crop(((w - new_w) // 2, 0, (w - new_w) // 2 + new_w, h))
    return image.resize((max(1, round(image.width * HEIGHT / image.height)), HEIGHT), Image.LANCZOS)


def label(image: Image.Image, top: str, bottom: str = "") -> None:
    """White outlined text in the top-left and bottom-left corners."""
    draw = ImageDraw.Draw(image)
    draw.text((8, 6), top, fill="white", font=font(22), stroke_width=2, stroke_fill="black")
    if bottom:
        draw.text((8, HEIGHT - 30), bottom, fill="white", font=font(18), stroke_width=2, stroke_fill="black")


def date_text(row: pd.Series) -> str:
    """The year, or the decade/range when the date is that coarse."""
    lo, hi = int(row.date_lo), int(round(row.date_hi))
    if hi - lo <= 1:
        return str(lo)
    if lo % 10 == 0 and hi - lo == 10:
        return f"{lo}s"
    return f"{lo}-{hi - 1}"


def pair_image(folder: Path, row: pd.Series) -> Image.Image:
    """Old photo and its best modern match side by side, labeled."""
    old, new = panel(folder / row.image), panel(folder / row.match_image)
    tags = [f"{row.similarity:.2f}"] + (["postcard"] if row.kind == "postcard" else []) + \
        (["medium?"] if row.kind == "unknown" else []) + (["in MS"] if row.in_megascenes else []) + \
        (["posed"] if row.get("posed_in_scene", False) else [])
    label(old, date_text(row), "  ".join(tags))
    label(new, str(int(row.match_year)))
    pair = Image.new("RGB", (old.width + new.width, HEIGHT))
    pair.paste(old, (0, 0))
    pair.paste(new, (old.width, 0))
    if pair.width > SHEET_WIDTH:
        pair = pair.resize((SHEET_WIDTH, round(HEIGHT * SHEET_WIDTH / pair.width)))
    return pair


def pack(pairs: list[Image.Image]) -> Image.Image:
    """Pairs packed left to right into rows of at most SHEET_WIDTH, on white."""
    rows, row, width = [], [], 0
    for p in pairs:
        if row and width + GAP + p.width > SHEET_WIDTH:
            rows.append(row)
            row, width = [], 0
        width += (GAP if row else 0) + p.width
        row.append(p)
    if row:
        rows.append(row)
    sheet = Image.new("RGB", (SHEET_WIDTH, len(rows) * (HEIGHT + GAP) - GAP), "white")
    for r, items in enumerate(rows):
        x = 0
        for p in items:
            sheet.paste(p, (x, r * (HEIGHT + GAP)))
            x += p.width + GAP
    return sheet


def sheets_for(folder: Path, matches: pd.DataFrame, prefix: str) -> list[Path]:
    """Write the sheets of one era; returns their paths."""
    rows = matches.sort_values("similarity", ascending=False)
    for stale in folder.glob(f"{prefix}_*.jpg"):
        stale.unlink()
    out = []
    for page, start in enumerate(range(0, len(rows), PAIRS_PER_SHEET), 1):
        chunk = rows.iloc[start:start + PAIRS_PER_SHEET]
        path = folder / f"{prefix}_{page:02d}.jpg"
        pack([pair_image(folder, r) for _, r in chunk.iterrows()]).save(path, quality=85)
        out.append(path)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--place", type=int, action="append", help="scene id (repeatable); default: every place")
    args = p.parse_args()
    for place in [BY_ID[i] for i in args.place] if args.place else PLACES:
        folder = OUT / str(place.scene_id)
        if not (folder / "matches.parquet").exists():
            continue
        matches = pd.read_parquet(folder / "matches.parquet")
        for era in ("main", "late"):
            paths = sheets_for(folder, matches[matches.era == era], f"contact_{era}")
            print(f"{place.label} {era}: {len(paths)} sheets", flush=True)


if __name__ == "__main__":
    main()
