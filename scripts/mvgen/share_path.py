#!/usr/bin/env python
"""A share folder for one camera-path result (``render_path.py`` output, optionally with AnySplat fly-throughs).

Reads ``--path`` (``<date>/frame_XX.png``, ``<date>/ref_X.png``, ``cameras.json``) and writes to ``--out``:

* ``<name>_<A>_vs_<B>[_vs_<C>...].mp4`` / ``.gif``: the dates side by side, flush, frames forward then back;
* ``<name>_generated_<date>.mp4``: one date, frames forward then back;
* ``<name>_anysplat_flythrough_<A>_vs_<B>.mp4`` and ``..._<date>.mp4`` (from ``--anysplat``'s ``flythrough.mp4``,
  which ``scripts/recon/anysplat_path.py`` writes with the dates side by side, in the same order);
* ``inputs/``: the three input photos (the 512 px crop the model saw and the cached original) and
  ``inputs_labelled.jpg``, labelled with their capture dates (a day, a year, or a span of years for photos dated
  only to an interval);
* ``README.txt``: ``--title``, the settings from ``cameras.json``, ``--note`` lines, the files and the inputs.

Labels are white text with a thin dark outline, drawn on the images (no band); panels touch. Runs in
``external/recon_env/.venv`` (imageio with ffmpeg, pandas):

    external/recon_env/.venv/bin/python scripts/mvgen/share_path.py --path <final> --dates 1876 2015 \\
        --anysplat data/recon/<name>_anysplat --out <share>/<name> --name garnier --title "..."
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import imageio.v2 as iio
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"


def label(image: Image.Image, text: str, size: int = 26, corner: str = "nw") -> Image.Image:
    """``image`` with ``text`` in white, outlined in dark grey, at a corner."""
    image = image.copy()
    draw, font = ImageDraw.Draw(image), ImageFont.truetype(FONT, size)
    w = draw.textlength(text, font=font)
    x = 10 if corner.endswith("w") else image.width - w - 10
    y = 8 if corner.startswith("n") else image.height - size - 14
    draw.text((x, y), text, fill="white", font=font, stroke_width=max(2, size // 12), stroke_fill=(30, 30, 30))
    return image


def date_text(lo: float, hi: float, mid: float) -> str:
    """A capture date as shown: the day for photos dated to a day, the year for a year, else the span of years."""
    if hi - lo <= 2 / 365:
        whole = int(mid)
        start = datetime.date(whole, 1, 1)
        days = (datetime.date(whole + 1, 1, 1) - start).days
        return (start + datetime.timedelta(days=int((mid - whole) * days))).isoformat()
    if int(lo) == int(hi - 1e-6):
        return str(int(lo))
    return f"{int(lo)}-{int(np.ceil(hi)) - 1}"


def back_and_forth(n: int) -> list[int]:
    return list(range(n)) + list(range(n - 2, 0, -1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", type=Path, required=True, help="render_path output with one folder per date")
    p.add_argument("--dates", nargs="+", required=True, help="two or more date folders, in display order")
    p.add_argument("--labels", nargs="+", help="what to write on them (default: the folder names)")
    p.add_argument("--anysplat", type=Path, help="anysplat_path.py output for the same dates and order")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--name", required=True, help="file name prefix")
    p.add_argument("--title", required=True, help="first line of the README")
    p.add_argument("--note", action="append", default=[], help="more README lines")
    p.add_argument("--fps", type=int, default=9)
    args = p.parse_args()
    labels = args.labels or args.dates
    if len(args.dates) < 2 or len(labels) != len(args.dates):
        raise SystemExit("--dates: two or more; --labels: one per date")
    args.out.mkdir(parents=True, exist_ok=True)
    cams = json.loads((args.path / "cameras.json").read_text())
    frames = {d: sorted((args.path / d).glob("frame_*.png")) for d in args.dates}
    n = min(len(v) for v in frames.values())
    if n == 0:
        raise SystemExit(f"no frames in {args.path}/<date>/")
    a = args.dates[0]
    tag = "_vs_".join(args.dates)
    pair, singles = [], {d: [] for d in args.dates}
    for j in back_and_forth(n):
        tiles = [label(Image.open(frames[d][j]).convert("RGB"), t) for d, t in zip(args.dates, labels)]
        for d, t in zip(args.dates, tiles):
            singles[d].append(np.asarray(t))
        pair.append(np.concatenate([np.asarray(t) for t in tiles], 1))
    iio.mimwrite(args.out / f"{args.name}_{tag}.mp4", pair, fps=args.fps, quality=9, macro_block_size=16)
    iio.mimwrite(args.out / f"{args.name}_{tag}.gif",
                 [np.asarray(Image.fromarray(f).resize((f.shape[1] * 320 // f.shape[0], 320), Image.LANCZOS)) for f in pair],
                 duration=1 / args.fps, loop=0)
    for d in args.dates:
        iio.mimwrite(args.out / f"{args.name}_generated_{d}.mp4", singles[d], fps=args.fps, quality=9, macro_block_size=16)
    files = [f"{args.name}_{tag}.mp4/.gif: the dates side by side ({n} generated frames, forward then back)",
             f"{args.name}_generated_<date>.mp4: one date"]
    if args.anysplat:
        video = iio.mimread(args.anysplat / "flythrough.mp4", memtest=False)
        part = video[0].shape[1] // len(args.dates)
        both, parts = [], {d: [] for d in args.dates}
        for f in video:
            tiles = [label(Image.fromarray(f[:, k * part:(k + 1) * part]), t, size=20) for k, t in enumerate(labels)]
            for d, t in zip(args.dates, tiles):
                parts[d].append(np.asarray(t))
            both.append(np.concatenate([np.asarray(t) for t in tiles], 1))
        iio.mimwrite(args.out / f"{args.name}_anysplat_flythrough_{tag}.mp4", both, fps=24, quality=8, macro_block_size=16)
        for d in args.dates:
            iio.mimwrite(args.out / f"{args.name}_anysplat_flythrough_{d}.mp4", parts[d], fps=24, quality=8,
                         macro_block_size=16)
        summary = json.loads((args.anysplat / "summary.json").read_text())
        files.append(f"{args.name}_anysplat_flythrough_*.mp4: AnySplat 3D Gaussians from the generated frames of each date "
                     "(feed-forward, no optimisation), rendered along a new camera path; input frames re-rendered at "
                     + ", ".join(f"{summary[d]['input_view_psnr_mean']:.1f} dB ({t})" for d, t in zip(args.dates, labels)))
    # the inputs, with their dates
    views = pd.read_parquet(Path(cams["dataset"]) / "views.parquet",
                            columns=["file_key", "image_path", "date_lo", "date_hi", "date_mid"])
    inputs = args.out / "inputs"
    inputs.mkdir(exist_ok=True)
    tiles, lines = [], []
    for j, c in enumerate(c for c in cams["cameras"] if c["kind"] == "reference"):
        row = views[views.file_key == c["file_key"]].iloc[0]
        when = date_text(row.date_lo, row.date_hi, row.date_mid)
        crop = Image.open(args.path / a / f"ref_{j}.png").convert("RGB")
        crop.save(inputs / f"input{j + 1}_{when}_model_input_512.png")
        Image.open(row.image_path).convert("RGB").save(inputs / f"input{j + 1}_{when}_original.jpg", quality=95)
        tiles.append(np.asarray(label(crop, when)))
        lines.append(f"input {j + 1}: {when} (date interval {row.date_lo:.2f} to {row.date_hi:.2f})  {c['file_key']}")
    Image.fromarray(np.concatenate(tiles, 1)).save(inputs / "inputs_labelled.jpg", quality=92)
    settings = (f"checkpoint step {cams.get('step')}; guidance {cams.get('guidance', '?')}, unconditional dates "
                f"{cams.get('uncond_dates', '?')}; seed {cams.get('seed')}; target priors "
                f"{'dropped' if cams.get('target_priors_dropped') else 'kept'}")
    (args.out / "README.txt").write_text("\n".join(
        [args.title, settings, *args.note, "", "Files:", *files,
         "inputs/: the three real photos given to the model (512 px crop it saw, cached original, labelled sheet)",
         "", *lines]) + "\n")
    print(f"wrote {args.out}: {sorted(q.name for q in args.out.iterdir())}")


if __name__ == "__main__":
    main()
