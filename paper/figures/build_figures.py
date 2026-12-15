#!/usr/bin/env python
"""The paper's method and data figures, drawn in TikZ from the image assets of ``make_assets.py``.

    .venv/bin/python paper/figures/make_assets.py      # once: thumbnails from our data and results
    .venv/bin/python paper/figures/build_figures.py    # writes pdf/<name>.pdf and previews/<name>.png

``method``: one figure for the whole model. Three reference photos with their dates, depth and cameras give the 3D
priors (warped pixels, Plücker rays) of MVGenMaster's frozen multi-view U-Net; every view also gets an embedding of
its date (Fourier features, MLP) and its look code (MLP), added to the timestep embedding that each ResBlock reads.
Trained: the two MLPs and LoRA. The same inputs and cameras at two dates give the apse before and after the fire.

``teaser``: the first-page figure. Three camera paths, each from three real photographs (with their dates) and
generated at two target dates with the same cameras and noise: Notre-Dame before and after the 2019 fire, the Avenue
de l'Opéra (not in training) at 2015 and 1900, and the Opéra Garnier (not in training) from historical prints at 1876
and 2015.

``bench_examples``: six unseen benchmark targets (columns) as the real photo, the released MVGenMaster, ours and NSC
render them (rows), with each column's place, target date and input dates.

``data``: how MegaScenes becomes training samples: dated photos of a place across eras, the census and selection
of places, what is computed per photo (depth, classes, look code, co-visibility) and one training sample.

``results_table``: the benchmark against MVGenMaster and NSC (``data/benchmark/nsc/scores_right.json``: 57 held-out
targets, 12 sets in 7 places, each target scored on its right half), grouped by whether the method is given the
target photo's appearance; the best of each group in bold. ``comparison_table``: MVGenMaster, NSC and ours.
"""
from __future__ import annotations

import json
from pathlib import Path


from tikz import BLK, LBL, SML, TTL, Fig, compile_figure

HERE = Path(__file__).resolve().parent
A = HERE / "assets"
SCORES = HERE.parents[1] / "data" / "benchmark" / "nsc" / "scores_{region}.json"


def a(name: str) -> str:
    return str(A / name)


def white_label(f: Fig, x: float, y: float, s: str, size: float = 5.6, anchor: str = "south west") -> None:
    """White text on an image with a thin dark outline (eight shifted dark copies underneath; no background band)."""
    font = rf"\fontsize{{{size}}}{{{size * 1.2:.2f}}}\selectfont\bfseries"
    e = 0.0045
    for dx, dy in ((e, 0), (-e, 0), (0, e), (0, -e), (e, e), (e, -e), (-e, e), (-e, -e)):
        f.add(rf"\node[inner sep=0,anchor={anchor},font={font},text=black,opacity=0.55] at ({x + dx:.4f},{y + dy:.4f}) {{{s}}};")
    f.add(rf"\node[inner sep=0,anchor={anchor},font={font},text=white] at ({x:.4f},{y:.4f}) {{{s}}};")


def rainbow_chip(f: Fig, x: float, y: float, s: float) -> None:
    """A square of six hues: the tone 'color' (a color photo), as one chip of the appearance code."""
    hues = ("E8443A", "F2A93B", "6CC04A", "3BB3C3", "3D6FD1", "A653C9")
    for k, h in enumerate(hues):
        f.add(rf"\definecolor{{hue{k}}}{{HTML}}{{{h}}}")
        f.rect(x + k * s / 6, y, x + (k + 1) * s / 6, y + s, fill=f"hue{k}")


# The teaser's rows: the inputs' date labels, the two target dates with a note on what changes, and the frames
# (make_assets.TEASER_FRAMES). The rows are named in the figure's caption.
TEASER_ROWS = [
    ("nd", ["2010", "2017", "2016"], [("2016", "spire and lead roof"), ("2021", "burned roof, scaffolding")], (3, 17)),
    ("avenue", ["2016"] * 3, [("2015", "traffic, color"), ("1900", "no traffic, monochrome")], (2, 10)),
    ("garnier", ["1870s", "c.1900", "1870s"], [("1876", "sepia print"), ("2015", "color, green dome, crowd")],
     (4, 16)),
]


def date_badge(f: Fig, x: float, y: float, s: str, size: float = 6.2) -> None:
    """A dark, semi-transparent label with a target date, its top-left corner at (x, y)."""
    font = rf"\fontsize{{{size}}}{{{size * 1.2:.2f}}}\selectfont\bfseries"
    f.add(rf"\node[anchor=north west,fill=black,fill opacity=0.6,text opacity=1,text=white,rounded corners=1pt,"
          rf"inner xsep=2.2pt,inner ysep=1.3pt,font={font}] at ({x:.4f},{y:.4f}) {{{s}}};")


def teaser() -> Fig:
    """4.86 in wide, included at its natural size, so its type sizes are the printed ones. Every image has a thin
    black border; the target dates are dark labels."""
    f = Fig()
    tile, gap, pair_gap = 1.00, 0.02, 0.10          # output tiles, the gap inside a date's pair, between the dates
    thumb, tgap = 0.32, 0.02                         # input thumbnails, three to a column as tall as a tile
    x_in, x_out = 0.0, 0.64                          # left edges of the inputs column and the outputs
    border = dict(border="black", lw=0.3)
    row_h = tile + 0.17
    top = 3 * row_h + 0.15
    x_end = x_out + 4 * tile + 2 * gap + pair_gap
    f.text(x_in + thumb / 2, top - 0.02, "Inputs", size=6.2, anchor="north", bold=True)
    f.text((x_out + x_end) / 2, top - 0.02, "Output views at target dates", size=6.2, anchor="north", bold=True)
    for r, (key, inputs, outputs, frames) in enumerate(TEASER_ROWS):
        y1 = top - 0.15 - r * row_h                  # the row's top
        y0 = y1 - tile                                # the tiles' bottom
        for k, label in enumerate(inputs):            # the three inputs with their dates
            yk = y1 - (k + 1) * thumb - k * tgap
            f.img(a(f"teaser/{key}_in{k}.jpg"), x_in, yk, thumb, thumb, **border)
            white_label(f, x_in + 0.015, yk + 0.012, label, size=4.6)
        f.line([(x_in + thumb + 0.05, y0 + tile / 2), (x_out - 0.06, y0 + tile / 2)], lw=0.6)
        for d, (date, note) in enumerate(outputs):    # two target dates, two views each
            xd = x_out + d * (2 * tile + gap + pair_gap)
            for k, frame in enumerate(frames):
                f.img(a(f"teaser/{key}_{date}_{frame:02d}.jpg"), xd + k * (tile + gap), y0, tile, tile, **border)
            date_badge(f, xd + 0.03, y1 - 0.03, date)
            f.text(xd + tile + gap / 2, y0 - 0.025, note, size=5.4, anchor="north", color="ink")
    return f


BENCH_PLACES = ("Notre-Dame", "Opéra Garnier", "Sydney", "Vilnius", "Great Sphinx", "Forth Bridge")
BENCH_ROWS = (("gt", "Ground truth", "ink"), ("released", "MVGenMaster", "muted"), ("ours", "Ours", "gen"),
              ("nsc", "NSC", "muted"))


def bench_examples() -> Fig:
    """5.5 in wide. Columns: the sets of ``make_assets.BENCH_SETS``; rows: ``BENCH_ROWS``."""
    f = Fig()
    sets = json.loads((A / "bench" / "bench.json").read_text())
    x0, tile, gap = 0.66, 0.785, 0.02
    top = 4 * (tile + gap) + 0.36
    for k, (info, place) in enumerate(zip(sets, BENCH_PLACES)):
        x = x0 + k * (tile + gap)
        inputs = ", ".join(str(int(y)) for y in sorted(info["inputs"]))
        f.text(x + tile / 2, top - 0.01, rf"{place}, {int(info['target'])}", size=5.6, anchor="north", bold=True)
        f.text(x + tile / 2, top - 0.125, rf"inputs {inputs}", size=5.0, anchor="north", color="muted")
        for r, (method, _, colour) in enumerate(BENCH_ROWS):
            y = top - 0.26 - (r + 1) * tile - r * gap
            border = {"gt": None, "ours": "gen"}.get(method)
            f.img(a(f"bench/{method}_{k}.jpg"), x, y, tile, tile, border=border, lw=0.8)
    for r, (_, label, colour) in enumerate(BENCH_ROWS):
        y = top - 0.26 - (r + 0.5) * tile - r * gap
        f.text(x0 - 0.05, y, label, size=6.0, anchor="east", color=colour, bold=(label == "Ours"))
    return f


def method() -> Fig:
    """H x W = 512 x 512 pixels, h x w = 64 x 64 latent cells; 8 views (3 references, 5 targets) in training.
    Indices: k the references (input views), j the targets, i any of the 8 views (the date and look are per view).
    Style after WorldTour's figure: dimensions written inline (name ∈ R^{...}) on the main variables only."""
    f = Fig()
    top = 3.40
    xr = 6.24                                           # the U-Net panel's right edge
    f.panel(3.02, 1.22, xr, top, None)                  # drawn first: the arrows entering it stay visible
    # ---------------------------------------------------------------- inputs: the references; the target views' cameras
    xi = 1.22                                           # right edge of the two input panels
    f.panel(0.02, 2.20, xi, top, "Input views")
    for j, (x, year) in enumerate(zip((0.09, 0.45, 0.81), ("2010", "2017", "2016"))):
        f.img(a(f"ref{j}.jpg"), x, 2.86, 0.33, 0.33, border="ref", lw=0.8)
        white_label(f, x + 0.02, 2.873, year, size=5.2)
    f.text(0.62, 2.80, r"References $I_k \in \mathbb{R}^{H\times W\times 3}$", size=LBL, anchor="north")
    f.text(0.62, 2.665, r"with dates $d_k$, cameras $\pi_k$", size=LBL, anchor="north")
    f.panel(0.02, 1.22, xi, 2.10, "Target views")
    f.orbit(0.62, 1.72, 0.45, 0.15, [202, 226, 250, 270, 290, 314, 338], s=0.068, color="gen")
    f.text(0.62, 1.39, r"Cameras $\pi_j \in \mathrm{SE}(3)$, date $\tau$", size=LBL, anchor="north")

    # ---------------------------------------------------------------- references' latents
    ya, ydp, yw, yr = 2.95, 2.62, 2.25, 1.60
    th, ysum = 0.26, 2.40
    f.line([(xi, ya), (2.30, ya)])
    f.trap(2.30, ya - 0.15, 2.54, ya + 0.15, "Enc.", orient="right")
    f.line([(2.54, ya), (2.60, ya)])
    f.grid(2.60, ya - 0.06, 0.12, 3, "ref", seed=1, stack=3, dx=0.014)
    f.text(2.67, ya - 0.09, r"$z_k$", size=LBL, anchor="north")
    # ---------------------------------------------------------------- 3D priors: forward warp of the references
    f.line([(xi, ydp), (1.32, ydp)])
    f.block(1.32, ydp - 0.10, 1.74, ydp + 0.10, "Depth-Pro", frozen=True, size=5.4, tdx=-0.03)
    f.line([(1.74, ydp), (1.84, ydp)])
    f.stack([a("depth_ref0.jpg")] * 3, 1.84, ydp - th / 2 - 0.02, th, th, border="ref", dx=0.022, dy=0.018, lw=0.6)
    f.text(2.17, ydp - 0.01, r"Depth $D_k$", size=LBL, anchor="west")
    xw0, xw1 = 1.66, 2.30                               # the forward warp: RGB, depth and cameras
    f.line([(1.99, ydp - th / 2 - 0.02), (1.99, yw + 0.09)])
    f.line([(xi, yw), (xw0, yw)])
    f.text((xi + xw0) / 2, yw + 0.025, r"$I_k,\ \pi_k$", size=LBL, anchor="south")
    f.line([(xi, 1.95), (1.92, 1.95), (1.92, yw - 0.09)], rc=2)
    f.text(1.95, 2.03, r"$\pi_j$", size=LBL, anchor="west")
    f.block(xw0, yw - 0.09, xw1, yw + 0.09, "Forward warp", size=BLK)
    f.line([(xw1, yw), (2.42, yw)])
    f.stack([a("warp_f17.jpg"), a("warp_f17_r1.jpg"), a("warp_f17_r2.jpg")], 2.42, yw - th / 2 - 0.02, th, th,
            border="gen", dx=0.022, dy=0.018, lw=0.6)
    f.text(2.57, yw + th / 2 + 0.045, r"$\tilde I_j \in \mathbb{R}^{H\times W\times 4}$", size=LBL, anchor="south")
    f.line([(xi, yr), (2.42, yr)])
    f.stack([a("rays_f17.jpg")] * 3, 2.42, yr - th / 2 - 0.02, th, th, border="gen", dx=0.022, dy=0.018, lw=0.6)
    f.text(2.56, yr - th / 2 - 0.045, r"Pl\"ucker rays $r_j \in \mathbb{R}^{H\times W\times 6}$", size=LBL, anchor="north")
    xm, ym = 2.775, (yw + yr) / 2
    f.line([(2.725, yw), (xm, yw), (xm, ym + 0.04)], rc=2)      # warped pixels, rays and the reference mask are
    f.line([(2.725, yr), (xm, yr), (xm, ym - 0.04)], rc=2)      # concatenated along channels
    f.concat(xm, ym, r=0.04)

    # ---------------------------------------------------------------- multi-view U-Net (frozen) with LoRA
    f.text(xr - 0.06, top - 0.04, r"Multi-view diffusion U-Net $v_\theta$", size=TTL, anchor="north east", bold=True)
    yb, ynz, yloop = 1.92, 3.10, 3.22
    xlat, xsum, dx = 3.22, 3.62, 0.44               # the latents' column, the sum, the shift of the U-Net blocks
    # the latents (references encoded, targets noisy) through the U-Net's first convolution
    f.line([(2.76, ya), (xlat, ya)], head=False)
    f.noise(xlat - 0.05, ynz - 0.05, 0.10, n=4, seed=4, stack=2, dx=0.012)
    f.text(xlat + 0.12, ynz, r"Noisy latent $z_t \in \mathbb{R}^{h\times w\times 4}$", size=LBL, anchor="west")
    f.line([(xlat, ynz - 0.055), (xlat, 2.70)])
    f.block(xlat - 0.16, 2.56, xlat + 0.16, 2.70, "Conv.", frozen=True, size=5.4, tdx=-0.03)
    f.line([(xlat, 2.56), (xlat, ysum), (xsum - 0.04, ysum)], rc=2)
    # the priors through MVGenMaster's strided CNN (x8 down), joined by the 3D position encoding at its last layer
    xc0, xc1 = 3.10, 3.42
    f.line([(xm + 0.04, ym), (xc0, ym)])
    f.trap(xc0, ym - 0.16, xc1, ym + 0.16, "", orient="right", fill="bfill")
    f.text(xc0 + 0.105, ym + 0.025, "CNN", size=5.4)
    f.text(xc0 + 0.105, ym - 0.06, r"$\times 8$", size=5.0)
    xg = 3.17                                       # the 3D position encoding of the warped points, at h x w
    f.grid(xg, 1.37, 0.10, 3, "camf", seed=3, stack=2, dx=0.012)
    f.line([(xg + 0.055, 1.49), (xg + 0.055, ym - 0.16 + 0.16 * 0.32 * (xg + 0.055 - xc0) / (xc1 - xc0) + 0.005)])
    f.text(xg + 0.15, 1.47, "3D position", size=LBL, anchor="west")
    f.text(xg + 0.15, 1.37, "encoding", size=LBL, anchor="west")
    f.line([(xc1, ym), (xsum, ym), (xsum, ysum - 0.04)], rc=2)
    f.oplus(xsum, ysum, r=0.04)
    f.line([(xsum + 0.04, ysum), (3.34 + dx, ysum)])
    f.rect(3.34 + dx, 1.50, 3.48 + dx, 2.62, fill="white", draw="bdash", lw=0.5, rc=2)
    for k in range(8):
        f.rect(3.36 + dx, 2.485 - k * 0.135, 3.46 + dx, 2.585 - k * 0.135, fill="ref" if k < 3 else "gen", rc=1.2)
    bbot, btop, bx0, bx1 = 1.34, 2.82, 3.62 + dx, 5.12 + dx
    for k in (2, 1):
        f.rect(bx0 + 0.035 * k, bbot + 0.035 * k, bx1 + 0.035 * k, btop + 0.035 * k, fill="pfill", draw="pborder",
               lw=0.6, rc=4)
    f.rect(bx0, bbot, bx1, btop, fill="pfill", draw="pborder", lw=0.6, rc=4)
    f.text(bx0 + 0.08, btop - 0.05, r"U-Net block $\times L$", size=LBL, anchor="north west")
    f.corner(bx1, btop, "frozen")
    bars = [(3.82 + dx, "ResBlock"), (4.32 + dx, r"Multi-view self-attn."), (4.82 + dx, "FFN")]
    for x, s_ in bars:
        f.rect(x - 0.10, 1.44, x + 0.10, 2.40, fill="white", rc=2.5)
        f.text(x, yb, s_, size=BLK, rotate=90)
        f.line([(x, 2.48), (x, 2.40)], lw=0.45, color="flame")
    for (x0, _), (x1, _) in zip(bars, bars[1:]):
        f.line([(x0 + 0.10, yb), (x1 - 0.10, yb)])
    f.rect(3.72 + dx, 2.48, 4.92 + dx, 2.66, fill="white", rc=2.5)
    f.text(4.30 + dx, 2.57, r"LoRA, rank 32", size=BLK)
    f.corner(4.92 + dx, 2.66, "trained")
    f.line([(3.48 + dx, yb), (3.72 + dx, yb)])          # the views into the block (one arrow, drawn over it)
    # denoised latent, fed back as the next noisy latent; the clean latent leaves the model
    xz = 5.50 + dx
    f.line([(bx1 + 0.07, yb), (xz - 0.07, yb)])         # out of the U-Net block
    f.noise(xz - 0.05, yb - 0.05, 0.10, n=4, seed=6, stack=2, dx=0.012)
    f.text(xz + 0.005, yb - 0.09, "Denoised", size=LBL, anchor="north")
    f.text(xz + 0.005, yb - 0.19, r"latent $z_{t-1}$", size=LBL, anchor="north")
    f.line([(xz, yb + 0.085), (xz, yloop), (xlat, yloop), (xlat, ynz + 0.075)], rc=3)

    # ---------------------------------------------------------------- decoder and the two dates
    xdec = xr + 0.40
    f.line([(xr, yb), (xdec, yb)])                      # the clean latent leaves the whole model
    f.text((xr + xdec) / 2 + 0.02, yb + 0.17, "Clean", size=LBL, anchor="south")
    f.text((xr + xdec) / 2 + 0.02, yb + 0.04, r"latent $z_0$", size=LBL, anchor="south")
    f.trap(xdec, yb - 0.16, xdec + 0.24, yb + 0.16, "Dec.", orient="left")
    T, xo = 0.40, xdec + 0.33
    yo = yb - T / 2                                     # one date: the target views at tau = 2021
    f.line([(xdec + 0.24, yb), (xo, yb)])
    for c, k in enumerate(("03", "10", "17")):
        f.img(a(f"out_2021_{k}.jpg"), xo + c * T, yo, T, T)
    f.rect(xo, yo, xo + 3 * T, yo + T, draw="gen", lw=0.8)
    white_label(f, xo + 0.025, yo + 0.02, r"$\tau$ = 2021")
    rows = (("2021", yo),)
    f.text(xo + 1.5 * T, rows[0][1] + T + 0.15, r"Target views $\hat I_j \in \mathbb{R}^{H\times W\times 3}$",
           size=LBL, anchor="south")
    f.text(xo + 1.5 * T, rows[0][1] + T + 0.04, r"at date $\tau$", size=LBL, anchor="south")

    # ---------------------------------------------------------------- per-view date and look embedding (trained)
    f.panel(0.02, -0.10, xr, 1.12, None)
    f.text(0.08, 1.07, "Per-view date and appearance embedding", size=TTL, anchor="north west", bold=True)
    yd, yl = 0.76, 0.10
    xm0, xm1 = 2.85, 3.25
    # the date of every view i: the references' capture dates d_k, the target date tau for each target
    x = 0.10
    for k, lab in enumerate(["2010", "2017", "2016"] + [r"$\tau$"] * 5):
        w = 0.205 if k < 3 else 0.115
        f.rect(x, yd - 0.055, x + w, yd + 0.055, fill="ref" if k < 3 else "gen", rc=1.5)
        f.text(x + w / 2, yd, lab, size=5.0, color="white", bold=k < 3)
        x += w + 0.012
    f.text(0.10, yd + 0.085, r"Date of each view $d_i \in \mathbb{R}$", size=LBL, anchor="south west")
    xf0, xf1 = 1.68, 2.08
    f.line([(x - 0.012, yd), (xf0, yd)])
    f.rect(xf0, yd - 0.11, xf1, yd + 0.11, fill="white", draw="bdash", lw=0.4, rc=2)
    f.wave(xf0 + 0.04, yd - 0.09, 0.32, 0.18, cycles=(1, 2, 4), color="look", lw=0.55)
    f.text((xf0 + xf1) / 2, yd - 0.14, r"Fourier $\gamma(t_i) \in \mathbb{R}^{17}$", size=LBL, anchor="north")
    f.text((xf0 + xf1) / 2, yd - 0.265, r"$t_i = (d_i - 1900)/100$", size=LBL, anchor="north")
    f.line([(xf1, yd), (xm0, yd)])
    f.block(xm0, yd - 0.11, xm1, yd + 0.11, "MLP", fill="lookfill", draw="look", trained=True)
    # the look: the photo's classes (SegFormer); each slot holds a class's mean color, shown as the class's region
    # painted in it; then the whole image's color and the tone, a one-hot (gray, sepia, color)
    f.img(a("ref0.jpg"), 0.10, yl - 0.12, 0.24, 0.24, border="ref", lw=0.6)
    f.line([(0.34, yl), (0.50, yl)])
    f.block(0.50, yl - 0.10, 0.94, yl + 0.10, "SegFormer", frozen=True, size=5.4, tdx=-0.035)
    look = json.loads((A / "look_ref0.json").read_text())
    tile, pitch, xb0 = 0.21, 0.245, 1.12
    xl = xb0 + 0.04
    f.line([(0.94, yl), (xb0, yl)])
    shown = ["global"] + [k for k in ("sky", "building", "vegetation", "ground", "water") if look[k] is not None]
    for k, name in enumerate(shown):
        f.img(a(f"look_layer_{name}.png"), xl + k * pitch, yl - tile / 2, tile, tile, border="pborder", lw=0.5)
    xt = xl + len(shown) * pitch
    for m in range(3):                                  # the classes this photo does not show
        f.add(rf"\fill[ink] ({xt + 0.0005 + m * 0.017:.4f},{yl:.4f}) circle (0.0055);")
    xt += 0.07
    hh, gap = (tile - 0.02) / 3, 0.01
    tones = (("grey", "8A8A8A"), ("toned", "A0764A"), ("colour", None))
    for k, (key, hexcolor) in enumerate(tones):
        y0 = yl + tile / 2 - (k + 1) * hh - k * gap
        opacity = 1.0 if look["tone"] == key else 0.18
        f.add(rf"\begin{{scope}}[opacity={opacity}]")
        if hexcolor:
            f.add(rf"\definecolor{{tone{k}}}{{HTML}}{{{hexcolor}}}")
            f.rect(xt, y0, xt + tile, y0 + hh, fill=f"tone{k}")
        else:
            hues = ("E8443A", "F2A93B", "6CC04A", "3BB3C3", "3D6FD1", "A653C9")
            for m, h in enumerate(hues):
                f.add(rf"\definecolor{{hue{m}}}{{HTML}}{{{h}}}")
                f.rect(xt + m * tile / 6, y0, xt + (m + 1) * tile / 6, y0 + hh, fill=f"hue{m}")
        f.add(r"\end{scope}")
    xb1 = xt + tile + 0.04
    f.rect(xb0, yl - tile / 2 - 0.03, xb1, yl + tile / 2 + 0.03, draw="look", lw=0.6, rc=2)
    f.text(xb0, yl + tile / 2 + 0.06, r"Appearance code $a_i \in \mathbb{R}^{24}$", size=LBL, anchor="south west")
    f.line([(xb1, yl), (xm0, yl)])
    f.block(xm0, yl - 0.11, xm1, yl + 0.11, "MLP", fill="lookfill", draw="look", trained=True)
    # sum with the timestep embedding, read by every ResBlock
    xs_ = bars[0][0]
    f.line([(xm1, yd), (xs_ - 0.04, yd)])
    f.line([(xm1, yl), (xs_, yl), (xs_, yd - 0.04)])
    f.oplus(xs_, yd, r=0.04)
    f.block(xs_ + 0.38, yd - 0.09, xs_ + 0.88, yd + 0.09, r"emb$(t)$", frozen=True, tdx=-0.03)
    f.line([(xs_ + 0.38, yd), (xs_ + 0.04, yd)])
    f.line([(xs_, yd + 0.04), (xs_, 1.44)])
    f.text(xs_ + 0.04, 0.99, r"$e_i \in \mathbb{R}^{1280}$", size=LBL, anchor="west")

    # ---------------------------------------------------------------- legend
    lx, ly = xr + 0.25, 0.98
    f.rect(lx, ly, lx + 0.08, ly + 0.08, fill="ref", rc=1)
    f.text(lx + 0.13, ly + 0.04, "Reference view", size=LBL, anchor="west")
    f.rect(lx, ly - 0.17, lx + 0.08, ly - 0.09, fill="gen", rc=1)
    f.text(lx + 0.13, ly - 0.13, "Target view", size=LBL, anchor="west")
    f.snow(lx + 0.04, ly - 0.30, r=0.035)
    f.text(lx + 0.13, ly - 0.30, "Frozen", size=LBL, anchor="west")
    f.flame(lx + 0.04, ly - 0.51, 0.07)
    f.text(lx + 0.13, ly - 0.47, "Trained", size=LBL, anchor="west")
    f.oplus(lx + 0.04, ly - 0.66, r=0.04)
    f.text(lx + 0.13, ly - 0.66, "Addition", size=LBL, anchor="west")
    f.concat(lx + 0.04, ly - 0.83, r=0.04)
    f.text(lx + 0.13, ly - 0.83, "Concatenation", size=LBL, anchor="west")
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
    f.text(0.10, 0.66, r"MegaScenes Commons photos with COLMAP poses", size=SML, anchor="north west")
    f.text(0.10, 0.52, r"date from metadata and title", size=LBL, anchor="north west")
    f.text(0.10, 0.38, r"``1890s'' $\rightarrow$ [1890, 1899]", size=LBL, anchor="north west")
    f.text(0.10, 0.22, r"Notre-Dame has 1,115 photos from 1859--2023", size=SML, anchor="north west")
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
    f.text(cx, 1.72, "MegaScenes, photos per era", size=SML, anchor="south")
    segs, x = [(49, "date", "core"), (52, "flamein", "extension"), (30, "ref", "modern")], cx - 0.53
    for n, col, name in segs:
        w = 1.06 * n / 131
        f.rect(x, 1.10, x + w, 1.24, fill=col)
        f.text(x + w / 2, 1.17, str(n), size=SML, color="white", bold=True)
        f.text(x + w / 2, 1.06, name, size=5.0, anchor="north")
        x += w
    f.text(cx, 1.27, "131 places", size=SML, anchor="south")
    split = cx - 0.40 + 0.80 * 118 / 129
    f.rect(cx - 0.40, 0.65, split, 0.79, fill="gen")
    f.rect(split + 0.01, 0.65, cx + 0.40, 0.79, fill="muted")
    f.text((cx - 0.40 + split) / 2, 0.72, "118", size=SML, color="white", bold=True)
    f.text(cx, 0.61, "train / held out (11)", size=5.0, anchor="north")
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
    f.line([(4.30, 0.840), (4.36, 0.840)])
    look = json.loads((A / "look_ref0.json").read_text())
    tile, pitch, xl = 0.085, 0.095, 4.37
    shown = ["global"] + [k for k in ("sky", "building", "vegetation", "ground", "water") if look[k] is not None]
    for k, name in enumerate(shown):
        f.img(a(f"look_layer_{name}.png"), xl + k * pitch, 0.840 - tile / 2, tile, tile, border="pborder", lw=0.4)
    xt = xl + len(shown) * pitch
    f.text(xt + 0.02, 0.840, r"$\cdots$", size=SML)
    rainbow_chip(f, xt + 0.06, 0.840 - tile / 2, tile)
    f.text(xl, 0.840 - tile / 2 - 0.03, r"appearance code $a$", size=LBL, anchor="north west")
    f.img(a("covis_nd.png"), 4.52, 1.290, 0.48, 0.48)
    f.text(4.76, 1.260, "co-visibility", size=LBL, anchor="north")
    f.text(3.32, 0.40, r"Depth-Pro depth, scaled to COLMAP points", size=SML, anchor="west")
    f.text(3.32, 0.28, r"appearance code of class colors and tone (24 numbers)", size=SML, anchor="west")
    f.text(3.32, 0.16, r"co-visibility from shared COLMAP points", size=SML, anchor="west")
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
    f.text(5.28, 1.16, r"3 co-visible input views with depth", size=SML, anchor="north west")
    S2 = 1.56 / 5
    for k in range(5):
        x = 5.28 + k * S2
        f.img(a(f"sample_{k + 3}.jpg"), x, 0.62, S2, S2)
        white_label(f, x + 0.015, 0.632, str(years[k + 3]), size=5.0)
    f.rect(5.28, 0.62, 5.28 + 5 * S2, 0.62 + S2, draw="gen", lw=0.8)
    f.text(5.28, 0.58, r"5 targets, an anchor and 4 co-visible views", size=SML, anchor="north west")
    f.text(5.28, 0.36, r"inputs from another period", size=SML, anchor="north west")
    f.text(5.28, 0.24, r"half of the time (here before the fire)", size=SML, anchor="north west")
    return f


class Table:
    """A LaTeX tabular compiled like a figure (``compile_figure`` only needs ``body()``)."""

    def __init__(self, tex: str):
        self.tex = tex

    def body(self) -> str:
        return self.tex


def score_table(groups: list[tuple[str | None, list[tuple[str, str]]]], first: str = "Method", bold: bool = True,
                region: str = "right") -> Table:
    """A booktabs table of the benchmark's right-half scores: ``groups`` of (title or None, [(method key, label)]).

    Each group gets a rule (and its title, if any); with ``bold``, the best value of each column within a group is in
    bold.
    """
    scores = json.loads(Path(str(SCORES).format(region=region)).read_text())
    metrics = [("psnr", "{:.2f}", max), ("ssim", "{:.3f}", max), ("lpips", "{:.3f}", min)]
    lines = [r"\renewcommand{\arraystretch}{1.18}\setlength{\tabcolsep}{7pt}",
             r"\begin{tabular}{lccc}", r"\toprule",
             first + r" & PSNR $\uparrow$ & SSIM $\uparrow$ & LPIPS $\downarrow$ \\"]
    for title, rows in groups:
        lines.append(r"\midrule")
        if title:
            lines.append(r"\multicolumn{4}{l}{\textbf{" + title + r"}} \\")
        best = {m: pick(scores[k]["all"][m][0] for k, _ in rows) for m, _, pick in metrics}
        for key, label in rows:
            cells = []
            for m, fmt, _ in metrics:
                v = scores[key]["all"][m][0]
                cells.append(r"\textbf{" + fmt.format(v) + "}" if bold and v == best[m] else fmt.format(v))
            lines.append((r"\quad " if title else "") + label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return Table("\n".join(lines) + "\n")


def results_table() -> Table:
    """Both kinds of methods, grouped by whether they get the target's appearance."""
    return score_table([("Without the target's appearance", [("released", "Released MVGenMaster"),
                                                             ("ours", "Ours (inputs' appearance)")]),
                        ("With the target's appearance", [("nsc", "NSC (per-target embedding)"),
                                                          ("ours_own_look", "Ours (target's appearance)")])])


def comparison_table() -> Table:
    """The main comparison: ours (the target's appearance) against NSC and the released MVGenMaster."""
    return score_table([(None, [("released", "MVGenMaster"), ("nsc", "NSC"), ("ours_own_look", "Ours")])])


def main() -> None:
    for name, build in (("teaser", teaser), ("bench_examples", bench_examples), ("method", method), ("data", data)):
        png = compile_figure(name, build(), HERE)
        print(png)
    for name, build in (("results_table", results_table), ("comparison_table", comparison_table)):
        print(compile_figure(name, build(), HERE, dpi=600))


if __name__ == "__main__":
    main()
