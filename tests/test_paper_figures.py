"""Unit tests of the paper-figure code in ``paper/figures``: ``tikz.py`` (TikZ drawing helpers),
``build_figures.py`` (labels and the score tables) and ``make_assets.py`` (image crops and point splats).

Covered, one behaviour per test: each ``Fig`` primitive emits the TikZ it should (nodes, images and borders, panels
with titles, blocks with their frozen/trained glyph, polygons and lines in each mode, swatches, waves) and ``body``
closes the picture; ``compile_figure`` writes the document and refuses a failed xelatex run (xelatex itself is
replaced); the score table bolds the best value per column and group, in the right direction per metric; the
square crop and the nearest-point-wins splat. Runs in the core environment, without LaTeX:

    .venv/bin/python -m pytest tests/test_paper_figures.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

FIGURES = Path(__file__).resolve().parents[1] / "paper" / "figures"
sys.path.insert(0, str(FIGURES))           # build_figures imports tikz as a top-level module, as when run from there
import tikz  # noqa: E402
import build_figures  # noqa: E402

make_assets = pytest.importorskip("make_assets", reason="needs timemachine.mvgen (torch)")


# ----------------------------------------------------------------------------- tikz.Fig
def test_a_new_figure_opens_a_tikzpicture_in_inches_and_body_closes_it():
    body = tikz.Fig().body()
    assert body.startswith(r"\begin{tikzpicture}[x=1in,y=1in]") and body.endswith("\\end{tikzpicture}\n")


def test_text_is_a_node_with_its_font_size_anchor_and_colour():
    fig = tikz.Fig()
    fig.text(1.0, 2.5, "Date", size=6.0, anchor="north west", color="date", bold=True, rotate=90)
    node = fig.L[-1]
    assert node.startswith(r"\node[inner sep=0,anchor=north west,text=date,")
    assert r"\fontsize{6.0}{7.2}\selectfont\bfseries" in node and "rotate=90" in node
    assert node.endswith("at (1.0000,2.5000) {Date};")


def test_an_image_with_a_border_draws_the_rectangle_around_it():
    fig = tikz.Fig()
    fig.img("a.jpg", 0.0, 0.0, 1.0, 0.5, border="ref")
    assert r"\includegraphics[width=1.0000in,height=0.5000in]{a.jpg}" in fig.L[1]
    assert fig.L[2] == r"\draw[ref,line width=0.7pt] (0.0000,0.0000) rectangle (1.0000,0.5000);"


def test_an_image_without_a_border_is_one_node():
    fig = tikz.Fig()
    fig.img("a.jpg", 0, 0, 1, 1)
    assert len(fig.L) == 2


def test_a_stack_draws_the_first_image_last_so_it_is_on_top():
    fig = tikz.Fig()
    fig.stack(["first.jpg", "second.jpg"], 0, 0, 1, 1, border="gen")
    images = [line for line in fig.L if "includegraphics" in line]
    assert "second.jpg" in images[0] and "first.jpg" in images[1]


@pytest.mark.parametrize("corner, anchor", [("nw", "north west"), ("ne", "north east")])
def test_a_panel_title_sits_in_the_chosen_corner(corner, anchor):
    fig = tikz.Fig()
    fig.panel(0, 0, 2, 1, title="Inputs", corner=corner)
    assert fig.L[1].startswith(r"\filldraw[fill=pfill,draw=pborder")
    assert f"anchor={anchor}" in fig.L[2] and fig.L[2].endswith("{Inputs};")


def test_a_dashed_panel_gets_its_dash_pattern():
    fig = tikz.Fig()
    fig.panel(0, 0, 1, 1, dash=(2, 1))
    assert "dash pattern=on 2pt off 1pt" in fig.L[1]


@pytest.mark.parametrize("kind, marker", [("frozen", r"\draw[snow"), ("trained", "flame")])
def test_a_frozen_or_trained_block_carries_its_glyph(kind, marker):
    fig = tikz.Fig()
    fig.block(0, 0, 1, 0.5, "U-Net", **{kind: True})
    later = "\n".join(fig.L[3:])
    assert marker in later


def test_a_plain_block_is_a_fill_and_a_centred_label():
    fig = tikz.Fig()
    fig.block(0, 0, 1, 0.5, "MLP")
    assert fig.L[1].startswith(r"\fill[bfill,rounded corners=2.5pt]")
    assert fig.L[2].endswith("at (0.5000,0.2500) {MLP};") and len(fig.L) == 3


@pytest.mark.parametrize("fill, draw, command", [("red", "blue", r"\filldraw"), (None, "blue", r"\draw"),
                                                 ("red", None, r"\fill")])
def test_a_polygon_is_filled_drawn_or_both(fill, draw, command):
    fig = tikz.Fig()
    fig.poly([(0, 0), (1, 0), (0, 1)], fill=fill, draw=draw)
    assert fig.L[-1].startswith(command + "[") and fig.L[-1].endswith("-- cycle;")


def test_an_open_polygon_is_not_closed():
    fig = tikz.Fig()
    fig.poly([(0, 0), (1, 1)], draw="ink", closed=False)
    assert "cycle" not in fig.L[-1]


def test_a_line_has_an_arrow_head_unless_asked_otherwise():
    fig = tikz.Fig()
    fig.line([(0, 0), (1, 0)])
    fig.line([(0, 0), (1, 0)], head=False, rc=2, dash=(1, 1))
    assert tikz.AR in fig.L[1]
    assert tikz.AR not in fig.L[2] and "rounded corners=2pt" in fig.L[2] and "dash pattern=on 1pt off 1pt" in fig.L[2]


def test_swatches_define_one_colour_per_chip_and_mark_a_missing_one():
    fig = tikz.Fig()
    fig.swatches(0.5, 0.0, [(1.0, 0.0, 0.0), None])
    assert r"\definecolor{sw0x500}{RGB}{255,0,0}" in fig.L
    assert any(line.startswith(r"\draw[") and "bdash" in line for line in fig.L)   # the missing chip's diagonal


def test_a_wave_draws_one_open_curve_per_frequency():
    fig = tikz.Fig()
    fig.wave(0, 0, 1, 0.3, cycles=(1, 2, 4))
    curves = fig.L[1:]
    assert len(curves) == 3 and all("cycle" not in c for c in curves)


def test_compile_figure_writes_the_document_and_stops_when_xelatex_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(tikz.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1, stdout="error"))
    fig = tikz.Fig()
    fig.text(0, 0, "x")
    with pytest.raises(SystemExit, match="xelatex failed"):
        tikz.compile_figure("demo", fig, tmp_path)
    assert (tmp_path / "generated" / "demo_body.tex").read_text() == fig.body()
    doc = (tmp_path / "generated" / "demo.tex").read_text()
    assert r"\definecolor{ref}{HTML}{0072B2}" in doc and r"\begin{document}" in doc


# ----------------------------------------------------------------------------- build_figures
def test_a_white_label_is_eight_dark_copies_under_the_white_text():
    fig = tikz.Fig()
    build_figures.white_label(fig, 0.1, 0.2, "1900")
    assert sum("text=black" in line for line in fig.L) == 8
    assert "text=white" in fig.L[-1] and fig.L[-1].endswith("{1900};")


@pytest.fixture
def scores(tmp_path, monkeypatch):
    def entry(psnr, ssim, lpips):
        return {"all": {"psnr": [psnr, 0.1], "ssim": [ssim, 0.01], "lpips": [lpips, 0.01]}}

    data = {"released": entry(10.75, 0.373, 0.564), "nsc": entry(13.44, 0.356, 0.670),
            "ours_own_look": entry(14.17, 0.441, 0.436), "ours": entry(11.43, 0.402, 0.541)}
    (tmp_path / "scores_right.json").write_text(json.dumps(data))
    monkeypatch.setattr(build_figures, "SCORES", tmp_path / "scores_{region}.json")
    return data


def test_the_score_table_bolds_the_best_value_of_each_column(scores):
    tex = build_figures.comparison_table().body()
    ours = next(line for line in tex.splitlines() if line.startswith("Ours"))
    assert ours == r"Ours & \textbf{14.17} & \textbf{0.441} & \textbf{0.436} \\"
    nsc = next(line for line in tex.splitlines() if line.startswith("NSC"))
    assert r"\textbf" not in nsc


def test_lower_lpips_is_better_and_bolding_is_per_group(scores):
    tex = build_figures.results_table().body()
    released = next(line for line in tex.splitlines() if "Released" in line)
    assert released.startswith(r"\quad Released MVGenMaster & 10.75")
    ours_inputs = next(line for line in tex.splitlines() if "inputs' appearance" in line)
    assert ours_inputs.count(r"\textbf") == 3                          # best of its own group
    assert tex.count(r"\multicolumn{4}{l}") == 2 and tex.strip().endswith(r"\end{tabular}")


def test_a_table_without_bold_has_none(scores):
    table = build_figures.score_table([(None, [("released", "A"), ("nsc", "B")])], bold=False)
    assert r"\textbf" not in table.body()


# ----------------------------------------------------------------------------- make_assets
def test_square_crops_the_centre_and_resizes(tmp_path):
    image = np.zeros((40, 80, 3), dtype=np.uint8)
    image[:, 20:60] = 255                                  # the centre square is white
    Image.fromarray(image).save(tmp_path / "wide.png")
    out = np.asarray(make_assets.square(tmp_path / "wide.png", size=16))
    assert out.shape == (16, 16, 3) and out.min() > 200


def test_the_splat_projects_points_and_keeps_the_nearest():
    K = np.array([[10.0, 0, 5], [0, 10.0, 5], [0, 0, 1]])
    w2c = np.eye(4)
    points = [np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [5.0, 0.0, 1.0]])]
    colours = [np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [9, 9, 9]])]
    out = np.asarray(make_assets._splat(points, colours, K, w2c, 10, 10))
    assert out[5, 5].tolist() == [0, 255, 0]                # the nearer of two points on the same pixel
    assert (out.reshape(-1, 3) == [0, 0, 255]).all(axis=1).sum() == 0       # behind the camera: dropped
    assert (out.reshape(-1, 3) == [9, 9, 9]).all(axis=1).sum() == 0         # outside the frame: dropped


# ----------------------------------------------------------------------------- the teaser and the benchmark examples
def test_a_date_badge_is_a_dark_semi_transparent_label_with_the_date():
    fig = tikz.Fig()
    build_figures.date_badge(fig, 0.1, 0.9, "1900")
    assert fig.L[-1].startswith(r"\node[anchor=north west,fill=black,fill opacity=0.6") and fig.L[-1].endswith("{1900};")


def test_the_teaser_shows_three_inputs_and_four_frames_per_row_with_a_badge_per_date():
    body = build_figures.teaser().body()
    for key, inputs, outputs, frames in build_figures.TEASER_ROWS:
        assert sum(f"teaser/{key}_in{k}.jpg" in body for k in range(3)) == 3
        for date, _ in outputs:
            assert all(f"teaser/{key}_{date}_{frame:02d}.jpg" in body for frame in frames)
            assert body.count(f"{{{date}}};") >= 1
    assert body.count("includegraphics") == 3 * (3 + 4)
    assert body.count(r"\draw[black,line width=0.3pt]") == 3 * (3 + 4)        # a thin black border on every image


def test_the_teaser_rows_name_the_frames_make_assets_writes():
    assert {key: frames for key, *_, frames in build_figures.TEASER_ROWS} == make_assets.TEASER_FRAMES


def test_the_benchmark_examples_show_every_method_for_every_set():
    body = build_figures.bench_examples().body()
    assert body.count("includegraphics") == len(make_assets.BENCH_METHODS) * len(make_assets.BENCH_SETS)
    assert all(f"{{{label}}};" in body for _, label, _ in build_figures.BENCH_ROWS)
    assert len(build_figures.BENCH_PLACES) == len(make_assets.BENCH_SETS)


@pytest.fixture
def frames(tmp_path, monkeypatch):
    """Camera-path folders with ref_0..2.png and frame_00..20.png, one per teaser date."""
    teaser = {}
    for row in make_assets.TEASER:
        teaser[row] = {}
        for date in make_assets.TEASER[row]:
            folder = tmp_path / "paths" / row / date
            folder.mkdir(parents=True)
            for name in [f"ref_{k}" for k in range(3)] + [f"frame_{k:02d}" for k in range(21)]:
                Image.new("RGB", (32, 32), (10, 20, 30)).save(folder / f"{name}.png")
            teaser[row][date] = folder
    monkeypatch.setattr(make_assets, "TEASER", teaser)
    return tmp_path


def test_teaser_assets_writes_each_rows_inputs_and_chosen_frames_as_squares(frames):
    written = make_assets.teaser_assets(frames / "out", size=16)
    names = {p.name for p in written}
    for row, dates in make_assets.TEASER.items():
        assert {f"{row}_in{k}.jpg" for k in range(3)} <= names
        for date in dates:
            assert {f"{row}_{date}_{f:02d}.jpg" for f in make_assets.TEASER_FRAMES[row]} <= names
    assert len(written) == len(make_assets.TEASER) * (3 + 2 * 2)
    assert all(Image.open(p).size == (16, 16) for p in written)


def test_benchmark_assets_writes_every_method_and_the_sets_dates(tmp_path, monkeypatch):
    import json
    bench = tmp_path / "bench"
    for name in make_assets.BENCH_SETS:
        for pattern in make_assets.BENCH_METHODS.values():
            path = bench / pattern.format(set=name)
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 40)).save(path)
        (bench / "cameras").mkdir(exist_ok=True)
        (bench / "cameras" / f"{name}.json").write_text(json.dumps({"n_ref": 3, "dates": [1900, 1901, 1902, 2015.5]}))
    monkeypatch.setattr(make_assets, "BENCH", bench)
    written = make_assets.benchmark_assets(tmp_path / "out", size=20)
    assert len(written) == len(make_assets.BENCH_SETS) * len(make_assets.BENCH_METHODS)
    dates = json.loads((tmp_path / "out" / "bench.json").read_text())
    assert dates[0] == {"set": make_assets.BENCH_SETS[0], "inputs": [1900, 1901, 1902], "target": 2015.5}
