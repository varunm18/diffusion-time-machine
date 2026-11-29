#!/usr/bin/env python
"""One comparison sheet per benchmark set: the inputs, the real targets, then one row per method (seed 0).

Reads the benchmark root of ``benchmark_render.py`` (``sets.json``, ``inputs/``, ``gt/``, ``<method>/<set>/s0_t<j>.png``
or ``t<j>.png`` for deterministic methods such as NSC) and writes ``<root>/figures/<set>.jpg``. Captions: the inputs'
and targets' capture years, and "(not scored)" for targets the scores leave out. A method with no render for a set
gets an empty row.

    python scripts/mvgen/benchmark_grids.py --root data/benchmark/nsc --methods released ours ours_own_look nsc
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT, FONT_BOLD = "/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"
LABELS = {"released": "released MVGenMaster", "ours": "ours (inputs' look)", "ours_own_look": "ours (target's look)",
          "nsc": "NSC (target's embedding)"}
SCENES = {"131955_model0": "Great Sphinx", "1752_model0": "Sydney Harbour Bridge", "195324_model0": "Opéra Garnier",
          "24906_model0": "Vilnius Cathedral", "261095_model1": "Yosemite", "3531_model0": "Forth Bridge",
          "25512_model0_v2": "Notre-Dame"}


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
    args = p.parse_args()
    root, T, L = args.root, args.thumb, 195
    out = root / "figures"
    out.mkdir(exist_ok=True)
    sets = json.loads((root / "sets.json").read_text())
    bold, small = ImageFont.truetype(FONT_BOLD, 15), ImageFont.truetype(FONT, 13)
    for s in sets:
        key, n, dates = s["name"].replace("/", "__"), s["n_ref"], s["dates"]
        n_targets = len(dates) - n
        rows = [("inputs", [root / "inputs" / key / f"r{j}.png" for j in range(n)], [f"{y:.0f}" for y in dates[:n]]),
                ("real target", [root / "gt" / key / f"t{j}.png" for j in range(n_targets)],
                 [f"{y:.0f}" + ("" if ok else " (not scored)") for y, ok in zip(dates[n:], s["scored"])])]
        rows += [(LABELS.get(m, m), [render_of(root, m, key, j) for j in range(n_targets)], None) for m in args.methods]
        sheet = Image.new("RGB", (L + n_targets * (T + 4), 34 + len(rows) * (T + 18)), "white")
        draw = ImageDraw.Draw(sheet)
        direction = "inputs AFTER targets" if s["direction"] == "inputs_after" else "inputs BEFORE targets"
        draw.text((6, 8), f"{SCENES.get(s['name'].split('/')[0], s['name'])} · {direction} · {s['name']}",
                  fill="black", font=bold)
        for i, (label, files, captions) in enumerate(rows):
            y = 34 + i * (T + 18)
            draw.text((6, y + T // 2 - 8), label, fill="black", font=small)
            for j, path in enumerate(files):
                if path is not None and path.exists():
                    sheet.paste(Image.open(path).convert("RGB").resize((T, T)), (L + j * (T + 4), y + 16))
                if captions:
                    draw.text((L + j * (T + 4) + 2, y), captions[j], fill=(160, 60, 0) if i == 0 else (0, 90, 160),
                              font=small)
        sheet.save(out / f"{key}.jpg", quality=86)
    print(f"{len(sets)} sheets in {out}")


if __name__ == "__main__":
    main()
