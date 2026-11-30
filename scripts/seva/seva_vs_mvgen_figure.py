#!/usr/bin/env python
"""Plain SEVA vs plain MVGenMaster on the same 3 inputs and 5 target cameras (one exported sample set).

Rows: the inputs (with capture years), the real targets, SEVA (``scripts/seva/seva_on_sample.py``) and MVGenMaster
(``scripts/mvgen/nvs_test.py``, class label 0), same seed; row labels on the left, as in ``benchmark_grids.py``.
Optional ``--targets`` picks and orders the targets shown (indices 3-7 of the sample).

    .venv/bin/python scripts/seva/seva_vs_mvgen_figure.py --set old_from_modern --seva-dir data/experiments/seva/nvs_test21 \
        --mvgen-dir data/experiments/mvgen/nvs_test_mixed --out data/experiments/seva/figures/old_from_modern.jpg
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/dejavu/DejaVuSans.ttf"
SAMPLES = Path("data/experiments/mvgen/samples")
SEVA = Path("data/experiments/seva/nvs_test")
MVGEN = Path("data/experiments/mvgen/nvs_test")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--set", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--targets", type=int, nargs="+", default=[3, 4, 5, 6, 7])
    p.add_argument("--thumb", type=int, default=300)
    p.add_argument("--seva-dir", type=Path, default=SEVA, help="seva_on_sample.py outputs (e.g. the 21-frame ones)")
    p.add_argument("--mvgen-dir", type=Path, default=MVGEN, help="nvs_test.py outputs")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    meta = json.loads((SAMPLES / args.set / "sample.json").read_text())["views"]
    n_in = sum(v["is_input"] for v in meta)
    T = args.thumb
    z = T / 170
    L, cap, gap = round(150 * z), round(18 * z), round(4 * z)
    font = ImageFont.truetype(FONT, round(13 * z))
    rows = [("Inputs", [SAMPLES / args.set / f"view_{i}.png" for i in range(n_in)], True),
            ("Ground truth", [SAMPLES / args.set / f"view_{j}.png" for j in args.targets], True),
            ("SEVA", [args.seva_dir / args.set / f"seed{args.seed}_view{j}.png" for j in args.targets], False),
            ("MVGenMaster", [args.mvgen_dir / args.set / f"label0_seed{args.seed}_view{j}.png" for j in args.targets], False)]
    years = [[round(meta[i]["year"]) for i in range(n_in)], [round(meta[j]["year"]) for j in args.targets]]
    n_cols = max(len(files) for _, files, _ in rows)
    sheet = Image.new("RGB", (L + n_cols * (T + gap), round(6 * z) + len(rows) * (T + cap)), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (label, files, captioned) in enumerate(rows):
        y = round(6 * z) + r * (T + cap)
        draw.text((6, y + cap + T // 2 - round(8 * z)), label, fill="black", font=font)
        for c, path in enumerate(files):
            x = L + c * (T + gap)
            sheet.paste(Image.open(path).convert("RGB").resize((T, T), Image.LANCZOS), (x, y + cap - round(2 * z)))
            if captioned:
                draw.text((x + 2, y), str(years[r][c]), fill=(160, 60, 0) if r == 0 else (0, 90, 160), font=font)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out, quality=90)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
