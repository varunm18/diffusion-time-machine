"""Unit tests of ``scripts/seva/plot_training.py``, the curves of a SEVA fine-tuning run from its ``log.jsonl``.

Covered, one behaviour per test: reading the log (one record per line, blank lines skipped, a missing log refused);
which records feed which panel (training records vs probe records, other probes ignored); the panel count (loss,
date gap, one per render probe, sorted); the raw and rolling-mean loss over ``--smooth`` records and the log scale;
the conditional-step loss only when it was logged; the date-gap curves in percent, only for the logged columns,
with the zero line; per render probe the saturation per render year, "unknown" for the undated renders; a run
with only training records or only probe records; the figure written as ``curves.png`` in the run folder.

The figure is drawn with matplotlib's Agg backend and read back from the axes' lines (``plt.subplots`` is wrapped
to keep the figure). Runs in the core environment::

    .venv/bin/python -m pytest tests/scripts/test_seva_plot_training.py
"""
import json
import sys

import numpy as np
import pytest

from tests.helpers import load_script

plot_training = load_script("seva/plot_training")
plt = plot_training.plt

# A panel with nothing to plot still calls ``legend()``; matplotlib warns about the empty legend.
pytestmark = pytest.mark.filterwarnings("ignore:No artists with labels:UserWarning")


def write_log(run_dir, records, blank_lines: bool = False):
    run_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r) for r in records]
    if blank_lines:
        lines = [x for line in lines for x in (line, "   ")]
    (run_dir / "log.jsonl").write_text("\n".join(lines) + "\n")
    return run_dir


def train(step, loss, loss_cond=None):
    return {"step": step, "epoch": 0, "loss": loss, "loss_cond": loss_cond, "eps_mse": loss}


def gap(step, **values):
    return {"step": step, "probe": "date_gap", **values}


def render(name, step, per_year):
    return {"step": step, "probe": f"render:{name}",
            "per_year": [{"year": y, "saturation": s, "psnr_vs_real": 10.0} for y, s in per_year]}


@pytest.fixture
def figures(monkeypatch):
    """Every ``(fig, axes)`` ``plt.subplots`` made during the test; closed afterwards."""
    made = []
    real = plt.subplots

    def subplots(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(plt, "subplots", subplots)
    yield made
    plt.close("all")


def run_main(monkeypatch, run_dir, *args):
    monkeypatch.setattr(sys, "argv", ["plot_training.py", str(run_dir), *args])
    plot_training.main()


def labelled(ax) -> dict:
    """The axes' labelled lines (matplotlib names unlabelled ones ``_child<n>``) by label."""
    return {line.get_label(): line for line in ax.lines if not line.get_label().startswith("_")}


# ----------------------------------------------------------------------------- reading the log
def test_the_log_is_read_one_record_per_line_in_order(tmp_path):
    records = [train(25, 0.5), gap(25, rel_gap_swapped=0.01), train(50, 0.4)]
    assert plot_training.load_log(write_log(tmp_path / "run", records)) == records


def test_blank_lines_in_the_log_are_skipped(tmp_path):
    records = [train(25, 0.5), train(50, 0.4)]
    assert plot_training.load_log(write_log(tmp_path / "run", records, blank_lines=True)) == records


def test_a_run_folder_without_a_log_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="log.jsonl"):
        plot_training.load_log(tmp_path)


# ----------------------------------------------------------------------------- panels
def test_there_is_a_loss_panel_a_gap_panel_and_one_panel_per_render_probe_sorted_by_name(tmp_path, monkeypatch,
                                                                                         figures):
    records = [train(25, 0.5), gap(25, rel_gap_swapped=0.0), render("fire", 25, [(1880.0, 0.1)]),
               render("dawn", 25, [(1880.0, 0.2)])]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    assert len(axes) == 4
    assert [ax.get_title() for ax in axes] == ["training loss", "loss(wrong date) / loss(true date) - 1  [%]",
                                               "dawn: saturation of renders", "fire: saturation of renders"]


def test_a_run_with_only_training_records_still_has_the_loss_and_gap_panels(tmp_path, monkeypatch, figures):
    run_main(monkeypatch, write_log(tmp_path / "run", [train(25, 0.5), train(50, 0.4)]))
    (fig, axes), = figures
    assert len(axes) == 2
    assert labelled(axes[1]) == {}                                  # only the unlabelled zero line
    assert [list(line.get_ydata()) for line in axes[1].lines] == [[0, 0]]


def test_a_run_with_only_probe_records_leaves_the_loss_panel_empty(tmp_path, monkeypatch, figures):
    run_main(monkeypatch, write_log(tmp_path / "run", [gap(500, rel_gap_swapped=0.02)]))
    (fig, axes), = figures
    assert len(axes[0].lines) == 0 and axes[0].get_title() == "training loss"
    assert list(labelled(axes[1])) == ["swapped"]


# ----------------------------------------------------------------------------- the loss panel
def test_the_loss_is_drawn_raw_and_as_a_rolling_mean_over_the_smoothing_window(tmp_path, monkeypatch, figures):
    records = [train(25 * (i + 1), loss) for i, loss in enumerate([1.0, 2.0, 3.0, 5.0])]
    run_main(monkeypatch, write_log(tmp_path / "run", records), "--smooth", "2")
    (fig, axes), = figures
    raw, smooth = axes[0].lines[:2]
    assert list(raw.get_xdata()) == [25, 50, 75, 100]
    assert list(raw.get_ydata()) == [1.0, 2.0, 3.0, 5.0]
    assert list(smooth.get_ydata()) == [1.0, 1.5, 2.5, 4.0]          # the first point averages what there is
    assert smooth.get_label() == "loss" and axes[0].get_yscale() == "log"


def test_the_default_smoothing_window_is_twenty_records(tmp_path, monkeypatch, figures):
    records = [train(i, float(i)) for i in range(1, 31)]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    smooth = labelled(axes[0])["loss"].get_ydata()
    assert smooth[19] == pytest.approx(np.mean(range(1, 21)))
    assert smooth[29] == pytest.approx(np.mean(range(11, 31)))


def test_the_conditional_step_loss_is_drawn_only_when_it_was_logged(tmp_path, monkeypatch, figures):
    run_main(monkeypatch, write_log(tmp_path / "a", [train(25, 0.5), train(50, 0.4)]))
    run_main(monkeypatch, write_log(tmp_path / "b", [train(25, 0.5, 0.6), train(50, 0.4, None)]), "--smooth", "1")
    (_, without), (_, with_cond) = figures
    assert list(labelled(without[0])) == ["loss"]
    cond = labelled(with_cond[0])["loss (conditional steps)"]
    assert cond.get_ydata()[0] == pytest.approx(0.6) and np.isnan(cond.get_ydata()[1])


def test_probe_and_event_records_are_not_plotted_as_training_steps(tmp_path, monkeypatch, figures):
    records = [train(25, 0.5), {"step": 30, "probe": "weights", "timestep_rms": 0.3},
               {"step": 30, "probe": "heldout", "heldout_change": 0.1}, train(50, 0.4)]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    assert list(labelled(axes[0])["loss"].get_xdata()) == [25, 50]
    assert len(axes) == 2                                           # weights / heldout probes get no panel


# ----------------------------------------------------------------------------- the date-gap panel
def test_gap_curves_are_drawn_in_percent_against_the_probe_steps(tmp_path, monkeypatch, figures):
    records = [gap(500, rel_gap_swapped=0.05, rel_gap_unknown=-0.01), gap(1000, rel_gap_swapped=0.1,
                                                                          rel_gap_unknown=0.02)]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    lines = labelled(axes[1])
    assert list(lines["swapped"].get_xdata()) == [500, 1000]
    assert list(lines["swapped"].get_ydata()) == pytest.approx([5.0, 10.0])
    assert list(lines["unknown"].get_ydata()) == pytest.approx([-1.0, 2.0])


def test_only_the_gap_columns_the_probe_logged_get_a_curve_in_a_fixed_order(tmp_path, monkeypatch, figures):
    records = [gap(500, rel_gap_swapped_low_noise=0.1, rel_gap_swapped_old_targets=0.2, loss_true=0.3,
                   x0_mse_high_noise=0.4)]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    assert list(labelled(axes[1])) == ["swapped_old_targets", "swapped_low_noise"]


# ----------------------------------------------------------------------------- the render panels
def test_render_panels_draw_the_saturation_per_render_year_over_the_steps(tmp_path, monkeypatch, figures):
    records = [render("fire", 2500, [(1880.0, 0.1), (2015.0, 0.4)]),
               render("fire", 5000, [(1880.0, 0.15), (2015.0, 0.35)])]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    lines = labelled(axes[2])
    assert list(lines) == ["1880", "2015"]
    assert list(lines["1880"].get_xdata()) == [2500, 5000]
    assert list(lines["1880"].get_ydata()) == pytest.approx([0.1, 0.15])
    assert list(lines["2015"].get_ydata()) == pytest.approx([0.4, 0.35])


def test_renders_without_a_year_are_labelled_unknown(tmp_path, monkeypatch, figures):
    records = [render("fire", 2500, [(None, 0.3), (1880.0, 0.1)]), render("fire", 5000, [(None, 0.25), (1880.0, 0.2)])]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    lines = labelled(axes[2])
    assert set(lines) == {"unknown", "1880"}
    assert list(lines["unknown"].get_ydata()) == pytest.approx([0.3, 0.25])


def test_each_render_panel_shows_only_its_own_probe(tmp_path, monkeypatch, figures):
    records = [render("dawn", 2500, [(1900.0, 0.9)]), render("fire", 2500, [(1880.0, 0.1)])]
    run_main(monkeypatch, write_log(tmp_path / "run", records))
    (fig, axes), = figures
    assert list(labelled(axes[2])) == ["1900"] and list(labelled(axes[3])) == ["1880"]


# ----------------------------------------------------------------------------- output
def test_the_figure_is_saved_as_curves_png_in_the_run_folder_and_its_path_printed(tmp_path, monkeypatch, figures,
                                                                                  capsys):
    run_dir = write_log(tmp_path / "run", [train(25, 0.5), gap(25, rel_gap_swapped=0.0)])
    run_main(monkeypatch, run_dir)
    assert (run_dir / "curves.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert capsys.readouterr().out.strip() == str(run_dir / "curves.png")


def test_the_figure_is_five_inches_wide_per_panel(tmp_path, monkeypatch, figures):
    run_main(monkeypatch, write_log(tmp_path / "run", [train(25, 0.5), render("fire", 25, [(1880.0, 0.1)])]))
    (fig, axes), = figures
    assert list(fig.get_size_inches()) == [15.0, 4.0]
