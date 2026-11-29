"""TikZ drawing helpers for the paper figures (style after the Liger method figure: light rounded panels, real image
thumbnails with coloured borders, yellow VAE trapezoids, a snowflake on frozen parts and a flame on trained parts,
Okabe-Ito colours, URW Classico at 6-7 pt). Coordinates are print inches; font sizes and line widths are points.
``compile_figure`` writes ``<name>.tex``, runs xelatex and renders a PNG preview."""
from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

FONT_DIR = "/vulcanscratch/ltahboub/Liger/paper/figures/arch_v2/assets/fonts/classico/"
COLOURS = dict(
    ink="222222", muted="6B6B6B", arrow="3A3A3A", pfill="F5F6F7", pborder="DFE2E6", bfill="E4E6E9", bdash="8E949B",
    vaef="F6E6B0", ref="0072B2", gen="009E73", date="D55E00", look="AA3377", datefill="FBEDE3", lookfill="F5E6EF",
    flame="F26B21", flamein="FBB124", snow="5AA7DE", white="FFFFFF", nzt="E1E6EC", nzs="AEBBC9", camf="8E949B",
    old="A8641F", condfill="FDF6F1",
)
HEAD = r"""\documentclass[10pt]{article}
\usepackage{fontspec}
\setmainfont{URWClassico-Regular.otf}[Path=""" + FONT_DIR + r""",BoldFont=URWClassico-Bold.otf,Scale=0.95]
\usepackage{graphicx}
\usepackage{xcolor}
\usepackage{tikz}
\usepackage{amsmath,amssymb,bm}
\usepackage{booktabs}
\usetikzlibrary{arrows.meta,calc}
\pagestyle{empty}
\setlength{\textwidth}{8in}\setlength{\textheight}{20in}
\setlength{\parindent}{0pt}\setlength{\topskip}{0pt}
\setlength{\hoffset}{0pt}\setlength{\voffset}{0pt}\setlength{\oddsidemargin}{0pt}
\setlength{\topmargin}{0pt}\setlength{\headheight}{0pt}\setlength{\headsep}{0pt}
\hoffset=-1in \voffset=-1in
"""
AR = "-{Triangle[length=2.9pt,width=2.9pt]}"
LBL, SML, BLK, TTL = 6.0, 5.4, 6.2, 7.0


class Fig:
    def __init__(self):
        self.L = [r"\begin{tikzpicture}[x=1in,y=1in]"]

    def add(self, s: str) -> None:
        self.L.append(s)

    def text(self, x, y, s, size=LBL, anchor="center", color="ink", bold=False, align=None, rotate=None):
        f = rf"\fontsize{{{size}}}{{{round(size * 1.2, 2)}}}\selectfont" + (r"\bfseries" if bold else "")
        o = ["inner sep=0", f"anchor={anchor}", f"text={color}", f"font={f}"]
        if align:
            o.append(f"align={align}")
        if rotate:
            o.append(f"rotate={rotate}")
        self.add(rf"\node[{','.join(o)}] at ({x:.4f},{y:.4f}) {{{s}}};")

    def img(self, path, x, y, w, h, border=None, lw=0.7):
        self.add(rf"\node[inner sep=0,anchor=south west] at ({x:.4f},{y:.4f}) "
                 rf"{{\includegraphics[width={w:.4f}in,height={h:.4f}in]{{{path}}}}};")
        if border:
            self.add(rf"\draw[{border},line width={lw}pt] ({x:.4f},{y:.4f}) rectangle ({x + w:.4f},{y + h:.4f});")

    def stack(self, paths, x, y, w, h, border, dx=0.03, dy=0.024, lw=0.7):
        for k in reversed(range(len(paths))):
            self.img(paths[k], x + k * dx, y + k * dy, w, h, border=border, lw=lw)

    def panel(self, x0, y0, x1, y1, title=None, corner="nw", fill="pfill", draw="pborder", dash=None):
        d = f",dash pattern=on {dash[0]}pt off {dash[1]}pt" if dash else ""
        self.add(rf"\filldraw[fill={fill},draw={draw},line width=0.6pt,rounded corners=5pt{d}] "
                 rf"({x0:.4f},{y0:.4f}) rectangle ({x1:.4f},{y1:.4f});")
        if title:
            if corner == "nw":
                self.text(x0 + 0.06, y1 - 0.05, title, size=TTL, anchor="north west", bold=True)
            else:
                self.text(x1 - 0.06, y1 - 0.05, title, size=TTL, anchor="north east", bold=True)

    def block(self, x0, y0, x1, y1, s, frozen=False, trained=False, fill="bfill", size=BLK, rotate=False, draw=None,
              tdx=0.0):
        if draw:
            self.add(rf"\filldraw[fill={fill},draw={draw},line width=0.6pt,rounded corners=2.5pt] "
                     rf"({x0:.4f},{y0:.4f}) rectangle ({x1:.4f},{y1:.4f});")
        else:
            self.add(rf"\fill[{fill},rounded corners=2.5pt] ({x0:.4f},{y0:.4f}) rectangle ({x1:.4f},{y1:.4f});")
        self.text((x0 + x1) / 2 + tdx, (y0 + y1) / 2, s, size=size, align="center", rotate=90 if rotate else None)
        if frozen or trained:
            self.corner(x1, y1, "frozen" if frozen else "trained")

    def corner(self, x1, y1, kind):
        """The frozen (snowflake) or trained (flame) glyph, always in the top-right corner of a block whose top-right
        corner is (x1, y1), inset by the same margin."""
        if kind == "frozen":
            self.snow(x1 - 0.048, y1 - 0.048, r=0.024)
        else:
            self.flame(x1 - 0.048, y1 - 0.092, 0.048)

    def disc(self, x, y, s=r"$\downarrow$", d=0.11, fill="bfill", color="ink", size=6.6):
        """An operation drawn as a small filled disc with its symbol (the down-sampling arrow), as in WorldTour."""
        self.add(rf"\node[circle,fill={fill},text={color},inner sep=0pt,minimum size={d:.3f}in,"
                 rf"font=\fontsize{{{size}}}{{{size}}}\selectfont] at ({x:.4f},{y:.4f}) {{{s}}};")

    def trap(self, x0, y0, x1, y1, label, orient="right", narrow=0.16, fill="vaef"):
        s = narrow * (y1 - y0)
        pts = [(x0, y0), (x1, y0 + s), (x1, y1 - s), (x0, y1)] if orient == "right" else \
            [(x0, y0 + s), (x1, y0), (x1, y1), (x0, y1 - s)]
        self.poly(pts, fill=fill)
        if label:
            self.text(x0 + 0.42 * (x1 - x0), (y0 + y1) / 2 - 0.012, label, size=SML)
        # the top edge slopes; the glyph sits below it at the right end, with the blocks' margin
        self.corner(x1 - 0.004, (y1 - s if orient == "right" else y1) - 0.012, "frozen")

    def poly(self, pts, fill=None, draw=None, lw=0.5, closed=True):
        path = " -- ".join(f"({x:.4f},{y:.4f})" for x, y in pts) + (" -- cycle" if closed else "")
        if fill and draw:
            self.add(rf"\filldraw[fill={fill},draw={draw},line width={lw}pt,line join=round] {path};")
        elif draw:
            self.add(rf"\draw[{draw},line width={lw}pt,line join=round] {path};")
        else:
            self.add(rf"\fill[{fill}] {path};")

    def line(self, pts, color="arrow", lw=0.6, head=True, rc=None, dash=None):
        o = ([AR] if head else []) + [f"line width={lw}pt", color, "line join=round"]
        if rc:
            o.append(f"rounded corners={rc}pt")
        if dash:
            o.append(f"dash pattern=on {dash[0]}pt off {dash[1]}pt")
        self.add(rf"\draw[{','.join(o)}] " + " -- ".join(f"({x:.4f},{y:.4f})" for x, y in pts) + ";")

    def rect(self, x0, y0, x1, y1, fill=None, draw=None, lw=0.5, rc=None):
        o = ([f"fill={fill}"] if fill else []) + ([f"draw={draw}", f"line width={lw}pt"] if draw else [])
        if rc:
            o.append(f"rounded corners={rc}pt")
        cmd = r"\filldraw" if fill and draw else (r"\draw" if draw else r"\fill")
        self.add(rf"{cmd}[{','.join(o)}] ({x0:.4f},{y0:.4f}) rectangle ({x1:.4f},{y1:.4f});")

    def oplus(self, x, y, r=0.03, color="arrow", lw=0.55):
        self.add(rf"\filldraw[fill=white,draw={color},line width={lw}pt] ({x:.4f},{y:.4f}) circle ({r:.4f});")
        k = 0.62 * r
        self.add(rf"\draw[{color},line width={lw}pt] ({x - k:.4f},{y:.4f}) -- ({x + k:.4f},{y:.4f});")
        self.add(rf"\draw[{color},line width={lw}pt] ({x:.4f},{y - k:.4f}) -- ({x:.4f},{y + k:.4f});")

    def concat(self, x, y, r=0.03, color="arrow", lw=0.55):
        """A concatenation node: a circle with a short double bar (channel concatenation)."""
        self.add(rf"\filldraw[fill=white,draw={color},line width={lw}pt] ({x:.4f},{y:.4f}) circle ({r:.4f});")
        k = 0.55 * r
        for dx in (-0.22 * r, 0.22 * r):
            self.add(rf"\draw[{color},line width={lw}pt] ({x + dx:.4f},{y - k:.4f}) -- ({x + dx:.4f},{y + k:.4f});")

    def snow(self, x, y, r=0.024, color="snow", lw=0.45):
        for k in range(3):
            a = math.radians(90 + 60 * k)
            dx, dy = r * math.cos(a), r * math.sin(a)
            self.add(rf"\draw[{color},line width={lw}pt,line cap=round] ({x - dx:.4f},{y - dy:.4f}) -- ({x + dx:.4f},{y + dy:.4f});")
            for sgn in (1, -1):
                for end in (1, -1):
                    ex, ey = x + end * 0.62 * dx, y + end * 0.62 * dy
                    b = a + (math.pi if end < 0 else 0) + sgn * math.radians(40)
                    self.add(rf"\draw[{color},line width={lw * 0.8:.2f}pt,line cap=round] ({ex:.4f},{ey:.4f}) -- "
                             rf"({ex + 0.36 * r * math.cos(b):.4f},{ey + 0.36 * r * math.sin(b):.4f});")

    def flame(self, x, y, s):
        P = [(0.0, 0.0), (-0.42, 0.18), (-0.47, 0.52), (-0.25, 0.85), (-0.08, 1.25), (0.10, 0.95), (0.25, 1.08),
             (0.40, 0.70), (0.44, 0.30), (0.25, 0.04)]
        self.poly([(x + a * s, y + b * s) for a, b in P], fill="flame")
        Q = [(0.0, 0.08), (-0.18, 0.24), (-0.16, 0.50), (0.0, 0.72), (0.12, 0.52), (0.18, 0.24)]
        self.poly([(x + a * s, y + b * s) for a, b in Q], fill="flamein")

    def grid(self, x, y, size, n, color, seed=0, jitter=0.35, stack=3, dx=0.016):
        """A latent drawn as a small stack of n x n cell grids in one colour, shaded at random (the front one at x, y)."""
        rng = np.random.default_rng(seed)
        c = size / n
        for k in reversed(range(stack)):
            ox, oy = x + k * dx, y + k * dx
            for i in range(n):
                for j in range(n):
                    t = int(55 + 45 * rng.random() * jitter / 0.35)
                    self.add(rf"\filldraw[fill={color}!{t},draw=white,line width=0.25pt] ({ox + i * c:.4f},{oy + j * c:.4f}) "
                             rf"rectangle ({ox + (i + 1) * c:.4f},{oy + (j + 1) * c:.4f});")

    def noise(self, x, y, size, n=6, seed=1, stack=3, dx=0.016):
        rng = np.random.default_rng(seed)
        c = size / n
        for k in reversed(range(stack)):
            ox, oy = x + k * dx, y + k * dx
            for i in range(n):
                for j in range(n):
                    self.add(rf"\filldraw[fill=black!{int(15 + 55 * rng.random())},draw=white,line width=0.2pt] "
                             rf"({ox + i * c:.4f},{oy + j * c:.4f}) rectangle ({ox + (i + 1) * c:.4f},{oy + (j + 1) * c:.4f});")

    def camera(self, x, y, s=0.06, angle=0.0, color="camf", lw=0.45):
        """A camera glyph (a pyramid seen from the side) with its apex at (x, y), looking along ``angle`` degrees."""
        a = math.radians(angle)
        f = np.array([math.cos(a), math.sin(a)])
        n = np.array([-f[1], f[0]])
        base = np.array([x, y]) + 1.3 * s * f
        p1, p2 = base + 0.55 * s * n, base - 0.55 * s * n
        self.poly([(x, y), tuple(p1), tuple(p2)], fill="white", draw=color, lw=lw)

    def orbit(self, xc, yc, rx, ry, angles, s=0.048, color="gen", path="camf"):
        """Cameras on the front of an orbit (an ellipse, angles in degrees, 180-360 in front), each a small 3D frustum
        aimed at the orbit's centre, the orbit drawn thin behind them (front solid, back dashed). After WorldTour."""
        def arc(a0, a1):
            return [(xc + rx * math.cos(math.radians(a)), yc + ry * math.sin(math.radians(a)))
                    for a in np.linspace(a0, a1, 48)]
        self.poly(arc(180, 360), draw=path, lw=0.5, closed=False)
        self.add(rf"\draw[{path},line width=0.45pt,dash pattern=on 1pt off 1.2pt] "
                 + " -- ".join(f"({x:.4f},{y:.4f})" for x, y in arc(0, 180)) + ";")
        se = ry / rx
        ce = math.sqrt(1 - se * se)

        def scr(v):
            return (xc + rx * v[0], yc + rx * (v[1] * ce - v[2] * se))

        def depth(v):                                       # toward the viewer
            return v[2] * ce + v[1] * se

        k = s / rx
        for ang in angles:
            a = math.radians(ang)
            C = np.array([math.cos(a), 0.0, -math.sin(a)])
            fwd = -C                                        # aimed at the centre
            up = np.array([0.0, 1.0, 0.0])
            r = np.cross(fwd, up)
            F = C + 1.3 * k * fwd
            corners = [F + sa * 0.52 * k * r + sb * 0.39 * k * up for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            apex, quad = scr(C), [scr(v) for v in corners]
            edges = [rf"\draw[{color},line width=0.32pt] ({apex[0]:.4f},{apex[1]:.4f}) -- ({x:.4f},{y:.4f});"
                     for x, y in quad]
            if depth(C) > depth(F):                         # apex nearer: the image plane behind its edges
                self.poly(quad, fill="white", draw=color, lw=0.45)
                self.L += edges
            else:
                self.L += edges
                self.poly(quad, fill="white", draw=color, lw=0.45)

    def swatches(self, x, y, colours, s=0.07, gap=0.012):
        for k, c in enumerate(colours):
            if c is None:
                self.rect(x + k * (s + gap), y, x + k * (s + gap) + s, y + s, fill="white", draw="bdash", lw=0.3)
                self.line([(x + k * (s + gap), y), (x + k * (s + gap) + s, y + s)], color="bdash", lw=0.3, head=False)
            else:
                r, g, b = (int(255 * v) for v in c)
                self.add(rf"\definecolor{{sw{k}x{int(x * 1000)}}}{{RGB}}{{{r},{g},{b}}}")
                self.rect(x + k * (s + gap), y, x + k * (s + gap) + s, y + s, fill=f"sw{k}x{int(x * 1000)}", draw="white",
                          lw=0.3)

    def wave(self, x0, y0, w, h, cycles=(1, 2, 4), color="date", lw=0.5):
        """Fourier features as a few sinusoids of growing frequency, stacked."""
        for k, c in enumerate(cycles):
            yc = y0 + h * (len(cycles) - k - 0.5) / len(cycles)
            pts = [(x0 + t * w, yc + 0.35 * h / len(cycles) * math.sin(2 * math.pi * c * t)) for t in np.linspace(0, 1, 60)]
            self.poly(pts, draw=color, lw=lw, closed=False)

    def body(self) -> str:
        return "\n".join(self.L + [r"\end{tikzpicture}"]) + "\n"


def compile_figure(name: str, fig: Fig, out: Path, dpi: int = 300) -> Path:
    gen = out / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    cols = "\n".join(rf"\definecolor{{{k}}}{{HTML}}{{{v}}}" for k, v in COLOURS.items())
    (gen / f"{name}_body.tex").write_text(fig.body())
    doc = (HEAD + cols + "\n" + r"\newsavebox\figbox" + "\n" + r"\begin{document}" + "\n"
           + rf"\sbox\figbox{{\input{{{gen / (name + '_body.tex')}}}}}%" + "\n"
           + r"\pdfpagewidth=\wd\figbox \pdfpageheight=\dimexpr\ht\figbox+\dp\figbox\relax" + "\n"
           + r"\noindent\usebox\figbox" + "\n" + r"\end{document}" + "\n")
    (gen / f"{name}.tex").write_text(doc)
    r = subprocess.run(["xelatex", "-interaction=nonstopmode", f"{name}.tex"], cwd=gen, capture_output=True, text=True)
    if r.returncode != 0 or not (gen / f"{name}.pdf").exists():
        print(r.stdout[-3000:])
        raise SystemExit("xelatex failed")
    (out / "pdf").mkdir(exist_ok=True)
    (out / "previews").mkdir(exist_ok=True)
    shutil.copy(gen / f"{name}.pdf", out / "pdf" / f"{name}.pdf")
    subprocess.run(["pdftoppm", "-png", "-r", str(dpi), "-singlefile", str(out / "pdf" / f"{name}.pdf"),
                    str(out / "previews" / name)], check=True)
    return out / "previews" / f"{name}.png"
