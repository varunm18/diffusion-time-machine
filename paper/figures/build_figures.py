#!/usr/bin/env python
"""The paper's method and data figures, drawn in TikZ from the image assets of ``make_assets.py``.

    .venv/bin/python paper/figures/make_assets.py      # once: thumbnails from our data and results
    .venv/bin/python paper/figures/build_figures.py    # writes pdf/<name>.pdf and previews/<name>.png

``method``: one figure for the whole model. Three reference photos with their dates, depth and cameras give the 3D
priors (warped pixels, Plücker rays) of MVGenMaster's frozen multi-view U-Net; every view also gets an embedding of
its date (Fourier features, MLP) and its look code (MLP), added to the timestep embedding that each ResBlock reads.
Trained: the two MLPs and LoRA. The same inputs and cameras at two dates give the apse before and after the fire.

``data``: how MegaScenes becomes training samples: dated photos of a place across eras, the census and selection
of places, what is computed per photo (depth, classes, look code, co-visibility) and one training sample.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tikz import BLK, LBL, SML, TTL, Fig, compile_figure

HERE = Path(__file__).resolve().parent
A = HERE / "assets"


def a(name: str) -> str:
    return str(A / name)


def white_label(f: Fig, x: float, y: float, s: str, size: float = 5.6, anchor: str = "south west") -> None:
    """White text on an image with a thin dark outline (eight shifted dark copies underneath; no background band)."""
    font = rf"\fontsize{{{size}}}{{{size * 1.2:.2f}}}\selectfont\bfseries"
    e = 0.0045
    for dx, dy in ((e, 0), (-e, 0), (0, e), (0, -e), (e, e), (e, -e), (-e, e), (-e, -e)):
        f.add(rf"\node[inner sep=0,anchor={anchor},font={font},text=black,opacity=0.55] at ({x + dx:.4f},{y + dy:.4f}) {{{s}}};")
    f.add(rf"\node[inner sep=0,anchor={anchor},font={font},text=white] at ({x:.4f},{y:.4f}) {{{s}}};")


def method() -> Fig:
    f = Fig()
    top = 2.98
    # ---------------------------------------------------------------- inputs: references with dates, target cameras
    f.panel(0.02, 1.22, 1.42, top, "Inputs")
    for j, (x, year) in enumerate(zip((0.10, 0.51, 0.92), ("2010", "2017", "2016"))):
        f.img(a(f"ref{j}.jpg"), x, 2.38, 0.39, 0.39, border="ref", lw=0.8)
        white_label(f, x + 0.025, 2.395, year)
    f.text(0.72, 2.32, r"References $I_k$ with dates $d_k$", size=LBL, anchor="north")
    focus = np.array([0.72, 2.30])
    xs = np.linspace(0.17, 1.27, 9)
    pts = [(x, 1.56 + 0.20 * (1 - ((x - 0.72) / 0.62) ** 2)) for x in xs]
    f.poly([(x, y) for x, y in pts], draw="gen", lw=0.5, closed=False)
    for k, (x, y) in enumerate(pts):
        d = focus - np.array([x, y])
        f.camera(x, y, s=0.06, angle=float(np.degrees(np.arctan2(d[1], d[0]))), color="ref" if k % 4 == 0 else "gen",
                 lw=0.6)
    f.text(0.72, 1.42, r"Target cameras $\pi_j$", size=LBL, anchor="north")

    # ---------------------------------------------------------------- 3D priors and latents
    y1, y2, y3 = 2.57, 2.05, 1.55
    f.line([(1.42, y1), (2.50, y1)])
    f.text(1.98, y1 + 0.045, r"$I_k$", size=LBL, anchor="south")
    f.line([(1.42, y2), (1.52, y2)])
    f.stack([a("depth_ref0.jpg")] * 3, 1.52, y2 - 0.17, 0.30, 0.30, border="ref", dx=0.025, dy=0.02, lw=0.6)
    f.text(1.70, y2 - 0.21, r"Depth $D_k$", size=LBL, anchor="north")
    f.line([(1.92, y2), (2.04, y2)])
    f.stack([a("warp_f17.jpg"), a("warp_f17_r1.jpg"), a("warp_f17_r2.jpg")], 2.06, y2 - 0.17, 0.30, 0.30,
            border="gen", dx=0.025, dy=0.02, lw=0.6)
    f.text(2.24, y2 - 0.21, r"Warped $\tilde I_j$", size=LBL, anchor="north")
    f.line([(2.44, y2), (2.50, y2)])
    f.line([(1.42, y3), (2.04, y3)])
    f.stack([a("rays_f17.jpg")] * 3, 2.06, y3 - 0.17, 0.30, 0.30, border="gen", dx=0.025, dy=0.02, lw=0.6)
    f.text(2.24, y3 - 0.21, r"Pl\"ucker rays $r_j$", size=LBL, anchor="north")
    for y in (y1, y2):
        f.trap(2.50, y - 0.15, 2.74, y + 0.15, "Enc.", orient="right")
        f.line([(2.74, y), (2.80, y)])
    f.line([(2.44, y3), (2.595, y3)])
    f.add(rf"\filldraw[fill=white,draw=arrow,line width=0.5pt] (2.63,{y3:.4f}) circle (0.034);")
    f.line([(2.63, y3 + 0.022), (2.63, y3 - 0.022)], lw=0.5)
    f.text(2.63, y3 - 0.05, r"$\times 8$", size=SML, anchor="north")
    f.line([(2.665, y3), (2.80, y3)])
    f.grid(2.80, y1 - 0.06, 0.12, 3, "ref", seed=1, stack=3, dx=0.014)
    f.grid(2.80, y2 - 0.06, 0.12, 3, "gen", seed=2, stack=3, dx=0.014)
    f.grid(2.80, y3 - 0.06, 0.12, 3, "camf", seed=3, stack=3, dx=0.014)
    f.text(2.87, y1 - 0.09, r"$z_k$", size=LBL, anchor="north")
    for y in (y1, y2, y3):
        f.line([(2.97, y), (3.04, y)])
    f.block(3.04, 1.34, 3.17, 2.70, "Concat", rotate=True, size=BLK)
    f.noise(3.03, 2.78, 0.10, n=4, seed=4, stack=3, dx=0.014)
    f.text(3.00, 2.84, r"noisy $z_t$", size=LBL, anchor="east")
    f.line([(3.105, 2.77), (3.105, 2.70)])

    # ---------------------------------------------------------------- multi-view U-Net (frozen) with LoRA
    f.panel(3.27, 1.22, 5.30, top, None)
    f.text(5.24, top - 0.05, r"Multi-view diffusion U-Net $v_\theta$", size=TTL, anchor="north east", bold=True)
    f.text(5.24, top - 0.20, r"SD\,2.1 / MVGenMaster", size=SML, anchor="north east", color="muted")
    yb = 1.81
    f.line([(3.17, 2.02), (3.34, 2.02)])
    f.rect(3.34, 1.46, 3.48, 2.58, fill="white", draw="bdash", lw=0.5, rc=2)
    for k in range(8):
        f.rect(3.36, 2.445 - k * 0.135, 3.46, 2.545 - k * 0.135, fill="ref" if k < 3 else "gen", rc=1.2)
    f.text(3.41, 1.41, "8 views", size=SML, anchor="north", color="muted")
    f.line([(3.48, yb), (3.62, yb)])
    for k in (2, 1):
        f.rect(3.62 + 0.035 * k, 1.34 + 0.035 * k, 5.12 + 0.035 * k, 2.62 + 0.035 * k, fill="pfill", draw="pborder",
               lw=0.6, rc=4)
    f.rect(3.62, 1.34, 5.12, 2.62, fill="pfill", draw="pborder", lw=0.6, rc=4)
    f.text(3.70, 2.57, r"U-Net block $\times L$", size=LBL, anchor="north west")
    f.snow(5.06, 2.56)
    bars = [(3.82, "ResBlock"), (4.32, r"Multi-view self-attn."), (4.82, "FFN")]
    for x, s_ in bars:
        f.rect(x - 0.10, 1.44, x + 0.10, 2.18, fill="white", rc=2.5)
        f.text(x, yb, s_, size=BLK, rotate=90)
        f.line([(x, 2.27), (x, 2.18)], lw=0.45, color="flame")
    for (x0, _), (x1, _) in zip(bars, bars[1:]):
        f.line([(x0 + 0.10, yb), (x1 - 0.10, yb)])
    f.rect(3.72, 2.27, 4.92, 2.43, fill="white", rc=2.5)
    f.text(4.32, 2.35, r"LoRA, $r{=}32$", size=BLK)
    f.flame(4.85, 2.30, 0.05)
    f.line([(3.62, yb), (3.72, yb)])

    # ---------------------------------------------------------------- decoder and the two dates
    f.line([(4.92, yb), (5.40, yb)])
    f.text(5.35, yb + 0.05, r"$\hat z_0$", size=LBL, anchor="south east")
    f.trap(5.40, yb - 0.16, 5.64, yb + 0.16, "Dec.", orient="left")
    T = 0.425
    rows = (("2016", yb + 0.0125), ("2021", yb - 0.0125 - T))
    f.line([(5.64, yb), (5.68, yb)], head=False)
    f.line([(5.68, rows[0][1] + T / 2), (5.68, rows[1][1] + T / 2)], head=False)
    for year, y in rows:
        f.line([(5.68, y + T / 2), (5.73, y + T / 2)])
        for c, k in enumerate(("03", "10", "17")):
            f.img(a(f"out_{year}_{k}.jpg"), 5.73 + c * T, y, T, T)
        f.rect(5.73, y, 5.73 + 3 * T, y + T, draw="gen", lw=0.8)
        white_label(f, 5.755, y + 0.02, rf"$\tau$ = {year}")
    f.text(5.73 + 1.5 * T, rows[0][1] + T + 0.04, r"Target views at date $\tau$", size=LBL, anchor="south")
    f.text(5.73 + 1.5 * T, rows[1][1] - 0.04, "same inputs and cameras", size=SML, anchor="north", color="muted")

    # ---------------------------------------------------------------- per-view date and look embedding (trained)
    f.panel(0.02, 0.04, 5.30, 1.12, None, fill="condfill", draw="date!45")
    f.text(0.08, 1.07, "Per-view date and look embedding (ours)", size=TTL, anchor="north west", bold=True)
    yd, yl = 0.70, 0.30
    x0, x1, lo, hi = 0.14, 1.34, 1850, 2050
    X = lambda yr: x0 + (yr - lo) / (hi - lo) * (x1 - x0)
    f.line([(x0, yd - 0.05), (x1, yd - 0.05)], head=False, lw=0.5, color="muted")
    for yr in range(lo, hi + 1, 50):
        f.line([(X(yr), yd - 0.07), (X(yr), yd - 0.03)], head=False, lw=0.4, color="muted")
        f.text(X(yr), yd - 0.09, str(yr), size=5.0, anchor="north", color="muted")
    for yr in (2010.3, 2016.9, 2017.4):
        f.add(rf"\fill[ref] ({X(yr):.4f},{yd - 0.05:.4f}) circle (0.018);")
    for yr in (2016, 2021):
        f.poly([(X(yr) - 0.02, yd + 0.035), (X(yr) + 0.02, yd + 0.035), (X(yr), yd - 0.005)], fill="gen")
    f.text(x0, yd + 0.04, r"date $d_k$ of every view", size=LBL, anchor="south west")
    f.line([(1.40, yd), (1.56, yd)])
    f.rect(1.56, yd - 0.12, 1.96, yd + 0.12, fill="white", draw="date!50", lw=0.4, rc=2)
    f.wave(1.60, yd - 0.10, 0.32, 0.20, cycles=(1, 2, 4), color="date", lw=0.55)
    f.text(1.76, yd - 0.15, r"Fourier $\gamma(d)$", size=LBL, anchor="north")
    f.line([(1.96, yd), (2.12, yd)])
    f.block(2.12, yd - 0.11, 2.52, yd + 0.11, "MLP", fill="datefill", draw="date", trained=True)
    f.img(a("ref0.jpg"), 0.14, yl - 0.13, 0.26, 0.26, border="ref", lw=0.6)
    f.line([(0.40, yl), (0.46, yl)])
    f.img(a("seg_ref0.png"), 0.46, yl - 0.13, 0.26, 0.26)
    f.text(0.59, yl - 0.16, "classes", size=SML, anchor="north", color="muted")
    f.line([(0.72, yl), (0.80, yl)])
    look = json.loads((A / "look_ref0.json").read_text())
    sw = [look[k] for k in ("global", "sky", "building", "vegetation", "ground", "water") if look[k] is not None]
    f.swatches(0.81, yl - 0.04, sw, s=0.08, gap=0.014)
    f.text(0.81 + 2 * 0.094 - 0.007, yl - 0.08, r"look code $\ell_k$", size=LBL, anchor="north")
    xe = 0.81 + len(sw) * 0.094
    f.line([(xe, yl), (2.12, yl)])
    f.text((xe + 2.12) / 2, yl + 0.035, "colour, light, tone", size=SML, anchor="south", color="muted")
    f.block(2.12, yl - 0.11, 2.52, yl + 0.11, "MLP", fill="lookfill", draw="look", trained=True)
    xs_ = bars[0][0]
    f.line([(2.52, yd), (xs_ - 0.04, yd)])
    f.line([(2.52, yl), (xs_, yl), (xs_, yd - 0.04)])
    f.oplus(xs_, yd, r=0.04)
    f.block(4.20, yd - 0.09, 4.70, yd + 0.09, r"emb$(t)$", frozen=True, tdx=-0.03)
    f.line([(4.20, yd), (xs_ + 0.04, yd)])
    f.line([(xs_, yd + 0.04), (xs_, 1.44)])
    f.text(xs_ + 0.04, 0.97, r"$e_k$", size=LBL, anchor="west")
    f.text(4.20, 0.30, r"11.7\,M trained parameters,", size=SML, anchor="west", color="muted")
    f.text(4.20, 0.19, r"zero-init: starts as MVGenMaster", size=SML, anchor="west", color="muted")

    # ---------------------------------------------------------------- legend
    lx, ly = 5.45, 0.92
    f.rect(lx, ly, lx + 0.08, ly + 0.08, fill="ref", rc=1)
    f.text(lx + 0.13, ly + 0.04, "reference view", size=SML, anchor="west")
    f.rect(lx, ly - 0.17, lx + 0.08, ly - 0.09, fill="gen", rc=1)
    f.text(lx + 0.13, ly - 0.13, "target view", size=SML, anchor="west")
    f.snow(lx + 0.04, ly - 0.30, r=0.035)
    f.text(lx + 0.13, ly - 0.30, "frozen", size=SML, anchor="west")
    f.flame(lx + 0.04, ly - 0.51, 0.07)
    f.text(lx + 0.13, ly - 0.47, "trained", size=SML, anchor="west")
    return f


def data() -> Fig:
    f = Fig()
    top, bot = 2.02, 0.04
    # ---------------------------------------------------------------- 1. dated, posed photos of a place
    f.panel(0.02, bot, 1.78, top, "Dated photos of a place")
    T = 0.545
    for k, year in enumerate(json.loads((A / "era.json").read_text())["years"]):
        x, y = 0.10 + (k % 3) * T, 1.27 - (k // 3) * T
        f.img(a(f"era_{k}.jpg"), x, y, T, T)
        white_label(f, x + 0.025, y + 0.02, str(year))
    f.text(0.10, 0.66, r"MegaScenes: Commons photos, COLMAP poses", size=SML, anchor="north west", color="muted")
    f.text(0.10, 0.52, r"date from metadata and title:", size=LBL, anchor="north west")
    f.text(0.10, 0.38, r"``1890s'' $\rightarrow$ [1890, 1899]", size=LBL, anchor="north west")
    f.text(0.10, 0.22, r"Notre-Dame: 1,115 photos, 1859--2023", size=SML, anchor="north west", color="muted")
    f.line([(1.78, 1.05), (1.86, 1.05)])

    # ---------------------------------------------------------------- 2. which places
    f.panel(1.86, bot, 3.16, top, "Places")
    cx = 2.51
    levels = [(1.62, 1.16, None), (1.17, 1.06, None), (0.72, 0.80, None)]
    for (y, w, _), (y2, w2, _) in zip(levels, levels[1:]):
        f.poly([(cx - w / 2, y - 0.07), (cx + w / 2, y - 0.07), (cx + w2 / 2, y2 + 0.07), (cx - w2 / 2, y2 + 0.07)],
               fill="nzt")
    f.rect(cx - 0.58, 1.55, cx + 0.58, 1.69, fill="bfill", rc=1.5)
    f.text(cx, 1.62, "802 scenes", size=BLK)
    f.text(cx, 1.72, "MegaScenes, photos per era", size=SML, anchor="south", color="muted")
    segs, x = [(49, "date", "core"), (52, "flamein", "extension"), (30, "ref", "modern")], cx - 0.53
    for n, col, name in segs:
        w = 1.06 * n / 131
        f.rect(x, 1.10, x + w, 1.24, fill=col)
        f.text(x + w / 2, 1.17, str(n), size=SML, color="white", bold=True)
        f.text(x + w / 2, 1.06, name, size=5.0, anchor="north", color="muted")
        x += w
    f.text(cx, 1.27, "131 places", size=SML, anchor="south")
    split = cx - 0.40 + 0.80 * 118 / 129
    f.rect(cx - 0.40, 0.65, split, 0.79, fill="gen")
    f.rect(split + 0.01, 0.65, cx + 0.40, 0.79, fill="muted")
    f.text((cx - 0.40 + split) / 2, 0.72, "118", size=SML, color="white", bold=True)
    f.text(cx, 0.61, "train / held out (11)", size=5.0, anchor="north", color="muted")
    f.text(cx, 0.44, r"35.8k dated, posed photos", size=LBL, anchor="north")
    f.text(cx, 0.30, r"2.6k of them before 1970", size=LBL, anchor="north")
    f.line([(3.16, 1.05), (3.24, 1.05)])

    # ---------------------------------------------------------------- 3. what every photo gets
    f.panel(3.24, bot, 5.12, top, "Per photo")
    f.img(a("ref0.jpg"), 3.32, 0.950, 0.48, 0.48)
    f.line([(3.80, 1.270), (3.86, 1.270), (3.86, 1.550), (3.93, 1.550)], rc=2)
    f.line([(3.80, 1.110), (3.86, 1.110), (3.86, 0.840), (3.93, 0.840)], rc=2)
    f.img(a("depth_ref0.jpg"), 3.93, 1.370, 0.37, 0.37)
    f.text(4.115, 1.340, "depth", size=LBL, anchor="north")
    f.img(a("seg_ref0.png"), 3.93, 0.655, 0.37, 0.37)
    f.text(4.115, 0.625, "classes", size=LBL, anchor="north")
    f.line([(4.30, 0.840), (4.40, 0.840)])
    look = json.loads((A / "look_ref0.json").read_text())
    sw = [look[k] for k in ("global", "sky", "building", "vegetation") if look[k] is not None]
    f.swatches(4.41, 0.800, sw, s=0.08, gap=0.014)
    f.text(4.58, 0.760, r"look code $\ell$", size=LBL, anchor="north")
    f.img(a("covis_nd.png"), 4.52, 1.290, 0.48, 0.48)
    f.text(4.76, 1.260, "co-visibility", size=LBL, anchor="north")
    f.text(3.32, 0.40, r"depth: Depth-Pro, scaled to COLMAP points", size=SML, anchor="west", color="muted")
    f.text(3.32, 0.28, r"look: colour of each class, tone (24 numbers)", size=SML, anchor="west", color="muted")
    f.text(3.32, 0.16, r"co-visibility: COLMAP points two photos share", size=SML, anchor="west", color="muted")
    f.line([(5.12, 1.05), (5.20, 1.05)])

    # ---------------------------------------------------------------- 4. one training sample
    f.panel(5.20, bot, 6.98, top, "Training sample")
    S = 0.52
    years = json.loads((A / "sample.json").read_text())["years"]
    for k in range(3):
        x = 5.28 + k * S
        f.img(a(f"sample_{k}.jpg"), x, 1.20, S, S)
        white_label(f, x + 0.02, 1.215, str(years[k]))
    f.rect(5.28, 1.20, 5.28 + 3 * S, 1.20 + S, draw="ref", lw=0.8)
    f.text(5.28, 1.16, r"3 references: co-visible, with depth", size=SML, anchor="north west")
    S2 = 1.56 / 5
    for k in range(5):
        x = 5.28 + k * S2
        f.img(a(f"sample_{k + 3}.jpg"), x, 0.62, S2, S2)
        white_label(f, x + 0.015, 0.632, str(years[k + 3]), size=5.0)
    f.rect(5.28, 0.62, 5.28 + 5 * S2, 0.62 + S2, draw="gen", lw=0.8)
    f.text(5.28, 0.58, r"5 targets: an anchor, 4 co-visible", size=SML, anchor="north west")
    f.text(5.28, 0.36, r"references from another period", size=SML, anchor="north west", color="muted")
    f.text(5.28, 0.24, r"half of the time (here: before the fire)", size=SML, anchor="north west", color="muted")
    return f


def main() -> None:
    for name, build in (("method", method), ("data", data)):
        png = compile_figure(name, build(), HERE)
        print(png)


if __name__ == "__main__":
    main()
