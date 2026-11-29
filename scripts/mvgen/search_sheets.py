#!/usr/bin/env python
"""Contact sheets of the best candidates of ``search_paths.py``: per candidate its 3 inputs, then 4 frames per date.

Candidates are ranked by ``change`` (content difference between the dates beyond tone) among those whose ``flicker``
is at most the ``--max-flicker`` quantile, best of each scene first (so every scene appears), then the rest.
Writes ``<search>/sheet_<k>.jpg`` with ``--per-sheet`` candidates each; labels are white text on the images.

    python scripts/mvgen/search_sheets.py --search data/experiments/mvgen/multi/search_heldout --sheets 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--search", type=Path, required=True)
    p.add_argument("--per-sheet", type=int, default=6)
    p.add_argument("--sheets", type=int, default=3)
    p.add_argument("--max-flicker", type=float, default=0.75, help="keep candidates up to this flicker quantile")
    p.add_argument("--thumb", type=int, default=150)
    args = p.parse_args()
    scores = json.loads((args.search / "scores.json").read_text())
    flick = np.quantile([m["score"]["flicker"] for m in scores.values()], args.max_flicker)
    ok = sorted(((n, m) for n, m in scores.items() if m["score"]["flicker"] <= flick),
                key=lambda nm: -nm[1]["score"]["change"])
    first, seen = [], set()
    for n, m in ok:
        if m["scene"] not in seen:
            first.append((n, m))
            seen.add(m["scene"])
    ranked = first + [nm for nm in ok if nm not in first]
    T, font = args.thumb, ImageFont.truetype(FONT, 13)
    for k in range(args.sheets):
        chunk = ranked[k * args.per_sheet:(k + 1) * args.per_sheet]
        if not chunk:
            break
        rows = 3 * len(chunk)
        sheet = Image.new("RGB", (4 * T, rows * T))
        draw = ImageDraw.Draw(sheet)
        for i, (name, meta) in enumerate(chunk):
            folder = args.search / name
            years = [f"{d['year']:.0f}" for d in meta["dates"]]
            y0 = 3 * i * T
            for j in range(3):
                sheet.paste(Image.open(folder / f"input{j}.jpg").resize((T, T)), (j * T, y0))
            frames = sorted((folder / years[0]).glob("f*.jpg"))
            pick = np.linspace(0, len(frames) - 1, 4).round().astype(int)
            for r, year in enumerate(years):
                for c, idx in enumerate(pick):
                    sheet.paste(Image.open(folder / year / f"f{idx:02d}.jpg").resize((T, T)), (c * T, y0 + (r + 1) * T))
                draw.text((4, y0 + (r + 1) * T + 3), year, fill="white", font=font, stroke_width=1, stroke_fill="black")
            label = f"#{k * args.per_sheet + i} {name.split('__')[0]} {meta['direction']} {meta['mode']} chg {meta['score']['change']:.2f}"
            draw.text((3 * T + 4, y0 + 3), label[:40], fill="white", font=font, stroke_width=1, stroke_fill="black")
            draw.text((3 * T + 4, y0 + 20), f"inputs {meta['input_dates']}"[:40], fill="white", font=font,
                      stroke_width=1, stroke_fill="black")
        sheet.save(args.search / f"sheet_{k}.jpg", quality=85)
    (args.search / "ranking.json").write_text(json.dumps([n for n, _ in ranked], indent=1))
    print(f"{len(scores)} candidates, {len(ok)} steady enough; sheets in {args.search}")


if __name__ == "__main__":
    main()
