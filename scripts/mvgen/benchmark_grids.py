#!/usr/bin/env python
"""One comparison sheet per benchmark set: the inputs, the real targets, then one row per method (seed 0).

Reads the benchmark root of ``benchmark_render.py`` (``sets.json``, ``inputs/``, ``gt/``, ``<method>/<set>/s0_t<j>.png``
or ``t<j>.png`` for deterministic methods such as NSC) and writes ``<root>/figures/<set>.jpg``. Captions: the inputs'
and targets' capture years, and "(not scored)" for targets the scores leave out. A method with no render for a set
gets an empty row.

    python scripts/mvgen/benchmark_grids.py --root data/benchmark/nsc --methods released ours ours_own_look nsc

For slides: ``--sets 131955_model0/p1 --no-title --methods released ours_own_look nsc --out <dir>`` (one set, no title
line, the method rows given).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT, FONT_BOLD = "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
LABELS = {"released": "released MVGenMaster", "ours": "ours (inputs' appearance)",
          "ours_own_look": "ours (target's appearance)", "nsc": "NSC (target's embedding)"}
SCENES = {"131955_model0": "Great Sphinx", "1752_model0": "Sydney Harbour Bridge", "195324_model0": "Opéra Garnier",
          "24906_model0": "Vilnius Cathedral", "261095_model1": "Yosemite", "3531_model0": "Forth Bridge",
          "25512_model0_v2": "Notre-Dame", "537_model0": "Stari Most", "261113_model0": "Piccadilly Circus",
          "160281_model0": "Hiroshima Peace Memorial", "27953_model0": "Coventry Cathedral",
          "102311_model3": "Sydney Opera House"}


def render_of(root: Path, method: str, key: str, j: int) -> Path | None:
    for name in (f"s0_t{j}.png", f"t{j}.png"):
        path = root / method / key / name
        if path.exists():
            return path
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=["released", "ours", "ours_own_look", "nsc"])
    p.add_argument("--thumb", type=int, default=170)
    p.add_argument("--sets", nargs="+", help="only these sets (names as in sets.json); default all")
    p.add_argument("--no-title", action="store_true", help="leave out the title line (scene, direction, set name)")
    p.add_argument("--gt-label", default="Ground truth")
    p.add_argument("--out", type=Path, help="output folder (default <root>/figures)")
    args = p.parse_args()
    root, T = args.root, args.thumb
    z = T / 170                                              # text and margins scale with the thumbnails
    L, cap, gap = round(195 * z), round(18 * z), round(4 * z)
    out = args.out or root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    sets = [s for s in json.loads((root / "sets.json").read_text()) if not args.sets or s["name"] in args.sets]
    top = round((6 if args.no_title else 34) * z)
    bold, small = ImageFont.truetype(FONT_BOLD, round(15 * z)), ImageFont.truetype(FONT, round(13 * z))
    for s in sets:
        key, n, dates = s["name"].replace("/", "__"), s["n_ref"], s["dates"]
        n_targets = len(dates) - n
        rows = [("Inputs", [root / "inputs" / key / f"r{j}.png" for j in range(n)], [f"{y:.0f}" for y in dates[:n]]),
                (args.gt_label, [root / "gt" / key / f"t{j}.png" for j in range(n_targets)],
                 [f"{y:.0f}" + ("" if ok else " (not scored)") for y, ok in zip(dates[n:], s["scored"])])]
        rows += [(LABELS.get(m, m)[:1].upper() + LABELS.get(m, m)[1:], [render_of(root, m, key, j) for j in range(n_targets)], None) for m in args.methods]
        sheet = Image.new("RGB", (L + n_targets * (T + gap), top + len(rows) * (T + cap)), "white")
        draw = ImageDraw.Draw(sheet)
        direction = "inputs AFTER targets" if s["direction"] == "inputs_after" else "inputs BEFORE targets"
        if not args.no_title:
            draw.text((6, 8), f"{SCENES.get(s['name'].split('/')[0], s['name'])} · {direction} · {s['name']}",
                      fill="black", font=bold)
        for i, (label, files, captions) in enumerate(rows):
            y = top + i * (T + cap)
            draw.text((6, y + cap + T // 2 - round(8 * z)), label, fill="black", font=small)
            for j, path in enumerate(files):
                if path is not None and path.exists():
                    sheet.paste(Image.open(path).convert("RGB").resize((T, T), Image.LANCZOS), (L + j * (T + gap), y + cap - round(2 * z)))
                if captions:
                    draw.text((L + j * (T + gap) + 2, y), captions[j], fill=(160, 60, 0) if i == 0 else (0, 90, 160),
                              font=small)
        sheet.save(out / f"{key}.jpg", quality=86)
    print(f"{len(sets)} sheets in {out}")


if __name__ == "__main__":
    main()
