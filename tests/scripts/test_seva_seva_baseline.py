"""Unit tests of ``scripts/seva/seva_baseline.py``: unmodified SEVA on a scene, plus the date-module identity check.

Covered, one behaviour per test:

* ``psnr``: known values (20 dB for an error of 0.1 in [0, 1] units), the 100 dB cap for identical images,
  symmetry; ``to_pil``: [-1, 1] mapped to [0, 255] and clipped, resized;
* ``contact_sheet``: its size; real views on top, SEVA's targets below, nothing under the inputs; the labels
  (``IN``/``GT`` and the year, a year range for intervals longer than a year, green for inputs, red for targets)
  and each target's PSNR;
* ``identity_check``: on the real ``DatedSGMWrapper`` around a tiny SEVA stand-in, zero difference between the
  plain and the dated pass with a fresh date module, a difference once its last layer is perturbed, the layer
  restored afterwards, the frame count passed through;
* ``neighbor_rows``: a modern anchor and its nearest modern cameras (position in units of the scene's spread,
  plus direction), old views never chosen, a scene whose cameras share one position;
* ``main``: the dataset drawn as in training (3 inputs, 5 targets, half old targets, 576 pixels), SEVA loaded
  dated at ``--version``, the identity check on the first sample, every sample generated with its seed and
  ``--steps``, ``--mode neighbors``, the per-target PSNR table, the contact sheets, the report with the mean
  PSNR per target group, the default output folder.

The GPU parts are replaced: ``Tensor.cuda`` by the identity, ``torch.randn`` / ``torch.full`` lose their
``device="cuda"`` (identity check only), and in ``main`` the dataset, model loader, identity check and
``generate_targets`` are recorders. Runs in the core environment (SEVA installed; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_seva_baseline.py
"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageDraw
from torch import nn

pytest.importorskip("seva.model", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from tests.scripts.seva_stand_ins import TinySeva  # noqa: E402
from timemachine.data.sampling import SamplingConfig  # noqa: E402
from timemachine.seva.model.dated_seva import DatedSGMWrapper  # noqa: E402

script = load_script("seva/seva_baseline")

# Autocast on "cuda" without a GPU disables itself with a warning (worded differently across torch versions).
pytestmark = [pytest.mark.filterwarnings("ignore:CUDA is not available:UserWarning"),
              pytest.mark.filterwarnings("ignore:User provided device_type of 'cuda':UserWarning")]


def flat(value: float, side: int = 4) -> torch.Tensor:
    return torch.full((3, side, side), value)


def make_sample(dates, n_inputs=3, side=4) -> dict:
    """A dataset sample: view i a flat image of value -0.5 + 0.1 i, dated by the (lo, hi) pairs given."""
    n = len(dates)
    is_input = torch.zeros(n, dtype=torch.bool)
    is_input[:n_inputs] = True
    return {"images": torch.stack([flat(-0.5 + 0.1 * i, side) for i in range(n)]),
            "date": torch.tensor(dates, dtype=torch.float32),
            "date_mid": torch.tensor([(lo + hi) / 2 for lo, hi in dates], dtype=torch.float32),
            "is_input": is_input, "K": torch.eye(3).repeat(n, 1, 1), "c2w": torch.eye(4).repeat(n, 1, 1),
            "file_keys": [f"{i}.jpg" for i in range(n)]}


# ----------------------------------------------------------------------------- psnr and to_pil
def test_an_error_of_a_tenth_of_the_range_is_20_db():
    assert script.psnr(flat(0.2), flat(0.0)) == pytest.approx(20.0)


def test_identical_images_are_capped_at_100_db():
    assert script.psnr(flat(0.3), flat(0.3)) == pytest.approx(100.0)


def test_psnr_is_symmetric_and_a_python_float():
    a, b = torch.rand(3, 4, 4) * 2 - 1, torch.rand(3, 4, 4) * 2 - 1
    assert script.psnr(a, b) == script.psnr(b, a) and isinstance(script.psnr(a, b), float)


def test_to_pil_maps_minus_one_to_black_and_one_to_white_and_clips():
    x = torch.tensor([-1.0, 0.0, 1.0, 3.0]).view(1, 1, 4).expand(3, 1, 4)
    assert np.asarray(script.to_pil(x, size=4).resize((4, 1)))[0, :, 0].tolist() == [0, 127, 255, 255]


def test_to_pil_resizes_to_224_pixels_by_default():
    image = script.to_pil(flat(0.0, side=8))
    assert image.size == (224, 224) and image.mode == "RGB"


# ----------------------------------------------------------------------------- contact_sheet
DATES = [(1890, 1891), (1900, 1910), (2012, 2013), (1880, 1881), (2012.5, 2013.5)]
SIZE = 32


@pytest.fixture
def texts(monkeypatch) -> list:
    """Every ``draw.text(xy, text, fill=...)`` call (still drawn for real)."""
    calls = []

    class RecordingDraw:
        def __init__(self, image):
            self.draw = ImageDraw.Draw(image)

        def text(self, xy, text, **kwargs):
            calls.append((xy, text, kwargs.get("fill")))
            return self.draw.text(xy, text, **kwargs)

    monkeypatch.setattr(script, "ImageDraw", SimpleNamespace(Draw=RecordingDraw))
    return calls


def sheet_for(dates=DATES, scores=(0, 0, 0, 20.04, 31.96)) -> Image.Image:
    sample = make_sample(dates)
    generated = torch.stack([flat(0.9) for _ in dates])
    return script.contact_sheet(sample, generated, list(scores), size=SIZE)


def test_the_sheet_has_one_column_per_view_and_two_image_rows():
    assert sheet_for().size == (5 * SIZE, 2 * SIZE + 40)


def test_real_views_are_on_top_and_seva_targets_below_with_nothing_under_the_inputs():
    sheet = np.asarray(sheet_for())
    top, bottom = 20 + SIZE // 2, SIZE + 40 + SIZE // 2
    assert [int(sheet[top, i * SIZE + SIZE // 2, 0]) for i in range(5)] == [
        int((-0.5 + 0.1 * i + 1) * 127.5) for i in range(5)]
    assert [int(sheet[bottom, i * SIZE + SIZE // 2, 0]) for i in range(5)] == [255, 255, 255, 242, 242]


def test_inputs_are_labelled_in_green_and_targets_in_red_with_their_year(texts):
    sheet_for()
    labels = [(text, fill) for (x, y), text, fill in texts if y == 4]
    assert labels == [("IN 1890", (0, 140, 0)), ("IN 1900-1909", (0, 140, 0)), ("IN 2012", (0, 140, 0)),
                      ("GT 1880", (200, 0, 0)), ("GT 2012", (200, 0, 0))]


def test_an_interval_up_to_a_year_long_is_labelled_by_its_first_year(texts):
    sheet_for(dates=[(1950, 1951), (1950, 1951.005), (1950, 1951.02), (1950, 1960), (1950, 1951)])
    assert [text for (x, y), text, _ in texts if y == 4] == ["IN 1950", "IN 1950", "IN 1950-1951", "GT 1950-1959",
                                                             "GT 1950"]


def test_each_target_is_captioned_with_its_psnr(texts):
    sheet_for()
    assert [(x, text) for (x, y), text, _ in texts if y == SIZE + 24] == [(3 * SIZE + 4, "SEVA  20.0 dB"),
                                                                         (4 * SIZE + 4, "SEVA  32.0 dB")]


# ----------------------------------------------------------------------------- identity_check
@pytest.fixture
def on_cpu(monkeypatch):
    """``identity_check`` builds its inputs on "cuda": build them on the CPU instead."""
    randn, full = torch.randn, torch.full
    monkeypatch.setattr(torch, "randn", lambda *size, device=None, **kw: randn(*size, **kw))
    monkeypatch.setattr(torch, "full", lambda *args, device=None, **kw: full(*args, **kw))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)


def dated_tiny_seva() -> SimpleNamespace:
    torch.manual_seed(0)
    return SimpleNamespace(model=DatedSGMWrapper(TinySeva()))


def test_a_fresh_date_module_leaves_seva_exactly_unchanged(on_cpu):
    result = script.identity_check(dated_tiny_seva(), make_sample(DATES))
    assert result["max_abs_diff_zero_init"] == 0.0


def test_a_perturbed_date_module_changes_the_output(on_cpu):
    result = script.identity_check(dated_tiny_seva(), make_sample(DATES))
    assert result["max_abs_diff_after_perturbing"] > 0.0


def test_the_date_embeddings_last_layer_is_restored_after_the_check(on_cpu):
    components = dated_tiny_seva()
    last = components.model.date_module.date_embedding.mlp[-1]
    assert not last.weight.any()
    script.identity_check(components, make_sample(DATES))
    assert not last.weight.any()


def test_every_pass_sees_all_views_as_one_set_of_frames(on_cpu):
    components = dated_tiny_seva()
    script.identity_check(components, make_sample(DATES))
    calls = components.model.module.calls
    assert [c["num_frames"] for c in calls] == [5, 5, 5]
    assert calls[0]["shape"] == (5, 4 + 7, 72, 72)                  # latents + SEVA's 7 concat channels


def test_the_check_reports_exactly_the_two_differences(on_cpu):
    assert set(script.identity_check(dated_tiny_seva(), make_sample(DATES))) == {
        "max_abs_diff_zero_init", "max_abs_diff_after_perturbing"}


# ----------------------------------------------------------------------------- neighbor_rows
def scene(positions, dates, directions=None) -> SimpleNamespace:
    """What ``neighbor_rows`` reads: camera-to-world matrices (positions, viewing directions) and dates."""
    c2ws = np.tile(np.eye(4), (len(positions), 1, 1))
    c2ws[:, :3, 3] = positions
    if directions is not None:
        c2ws[:, :3, 2] = directions
    return SimpleNamespace(c2ws=c2ws, dates=np.asarray(dates, dtype=float))


class FixedRng:
    """``rng.integers(n)`` returns a chosen anchor."""

    def __init__(self, anchor):
        self.anchor = anchor

    def integers(self, n):
        assert self.anchor < n
        return self.anchor


def test_the_anchor_and_its_nearest_modern_cameras_are_chosen_nearest_first():
    ds = scene([[x, 0.0, 0.0] for x in (0, 1, 2, 3, 10, 11)], [2010] * 6)
    assert list(script.neighbor_rows(ds, FixedRng(1), n_views=3)) in ([1, 0, 2], [1, 2, 0])
    assert list(script.neighbor_rows(ds, FixedRng(4), n_views=2)) == [4, 5]


def test_old_views_are_never_chosen_even_when_closest():
    ds = scene([[0, 0, 0], [0.1, 0, 0], [5, 0, 0], [6, 0, 0]], [2010, 1890, 2010, 2001])
    assert sorted(script.neighbor_rows(ds, FixedRng(0), n_views=3)) == [0, 2, 3]


def test_the_anchor_is_drawn_among_the_modern_views():
    ds = scene([[x, 0.0, 0.0] for x in range(6)], [1890, 2010, 1890, 2015, 1890, 2020])
    rows = script.neighbor_rows(ds, FixedRng(2), n_views=1)
    assert list(rows) == [5]                                           # the third modern view


def test_the_viewing_direction_counts_as_well_as_the_position():
    ds = scene([[0, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [1, 0, 0], [2, 0, 0]], [2010] * 5,
               directions=[[0, 0, 1], [0, 0, -1], [0, 0, 1], [0, 0, 1], [0, 0, 1]])
    assert list(script.neighbor_rows(ds, FixedRng(0), n_views=2)) == [0, 2]


def test_cameras_at_one_position_are_ordered_by_direction_without_dividing_by_zero():
    ds = scene([[1.0, 1.0, 1.0]] * 3, [2010] * 3, directions=[[0, 0, 1], [0, 1, 0], [0, 0.1, 1]])
    assert list(script.neighbor_rows(ds, FixedRng(0), n_views=3)) == [0, 2, 1]


def test_fewer_modern_views_than_asked_for_returns_them_all():
    ds = scene([[x, 0.0, 0.0] for x in range(4)], [2010, 1890, 2012, 1900])
    assert sorted(script.neighbor_rows(ds, FixedRng(0))) == [0, 2]


def test_eight_views_are_chosen_by_default():
    ds = scene([[x, 0.0, 0.0] for x in range(12)], [2010] * 12)
    assert len(script.neighbor_rows(ds, np.random.default_rng(0))) == 8


# ----------------------------------------------------------------------------- main
SAMPLE_DATES = {0: [(2012, 2013)] * 3 + [(1890, 1891)] * 5,         # sample 0: old targets
                1: [(1890, 1891)] * 3 + [(2015, 2016)] * 5}         # sample 1: modern targets
OFFSETS = {0: 0.2, 1: 0.02}                                         # by seed - --seed: 20 dB and 40 dB


class FakeDataset:
    """Records how it is built; sample i dated as in ``SAMPLE_DATES``; ``make_sample`` records its rows."""

    def __init__(self, views, config, resolution, samples_per_epoch, seed):
        self.views, self.config, self.resolution = views, config, resolution
        self.samples_per_epoch, self.seed = samples_per_epoch, seed
        self.made = []

    def __len__(self):
        return self.samples_per_epoch

    def __getitem__(self, i):
        return make_sample(SAMPLE_DATES[i % 2])

    def make_sample(self, rows, n_inputs):
        self.made.append((list(rows), n_inputs))
        return make_sample(SAMPLE_DATES[(len(self.made) - 1) % 2])


@pytest.fixture
def rec(monkeypatch, tmp_path) -> SimpleNamespace:
    r = SimpleNamespace(datasets=[], loaded=[], checks=[], generated=[], neighbors=[],
                        dataset_dir=tmp_path / "25512_model0", out=tmp_path / "out")
    r.dataset_dir.mkdir()
    pd.DataFrame({"file_key": ["a.jpg"]}).to_parquet(r.dataset_dir / "views.parquet")
    r.components = SimpleNamespace(model="model")

    def dataset(*args, **kwargs):
        r.datasets.append(FakeDataset(*args, **kwargs))
        return r.datasets[-1]

    def load_components(version, dated):
        r.loaded.append((version, dated))
        return r.components

    def identity_check(components, sample):
        r.checks.append((components, sample["file_keys"]))
        return {"max_abs_diff_zero_init": 0.0, "max_abs_diff_after_perturbing": 0.5}

    def generate_targets(components, images, K, c2w, is_input, num_steps, seed):
        r.generated.append(dict(components=components, num_steps=num_steps, seed=seed, n_views=len(images)))
        return images + OFFSETS[(seed - r.seed) % 2]

    def neighbor_rows(dataset, rng):
        r.neighbors.append(int(rng.integers(1000)))
        return np.arange(8) + 10 * len(r.neighbors)

    monkeypatch.setattr(script, "DatedViewsDataset", dataset)
    monkeypatch.setattr(script, "load_components", load_components)
    monkeypatch.setattr(script, "identity_check", identity_check)
    monkeypatch.setattr(script, "generate_targets", generate_targets)
    monkeypatch.setattr(script, "neighbor_rows", neighbor_rows)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    r.seed = 0
    return r


def run_main(monkeypatch, rec, *args):
    argv = ["seva_baseline.py", "--dataset", str(rec.dataset_dir), "--out", str(rec.out), *map(str, args)]
    if "--seed" in args:
        rec.seed = int(args[args.index("--seed") + 1])
    monkeypatch.setattr(sys, "argv", argv)
    script.main()


def test_samples_are_drawn_as_in_training_at_576_pixels(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "2", "--seed", "5")
    ds, = rec.datasets
    assert ds.config == SamplingConfig(n_inputs=3, n_targets=5, old_target_fraction=0.5)
    assert (ds.resolution, ds.samples_per_epoch, ds.seed) == (576, 2, 5)
    assert list(ds.views["file_key"]) == ["a.jpg"]


def test_seva_is_loaded_dated_at_the_version_asked_for(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "1", "--version", "1.0")
    assert rec.loaded == [(1.0, True)]


def test_seva_1_1_is_the_default_version(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "1")
    assert rec.loaded == [(1.1, True)]


def test_the_identity_check_runs_once_on_the_first_sample(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "2")
    assert rec.checks == [(rec.components, [f"{i}.jpg" for i in range(8)])]


def test_every_sample_is_generated_with_its_own_seed_and_the_steps_asked_for(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "3", "--seed", "4", "--steps", "12")
    assert [(g["seed"], g["num_steps"], g["n_views"]) for g in rec.generated] == [(4, 12, 8), (5, 12, 8), (6, 12, 8)]


def test_by_default_50_steps_are_taken(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "1")
    assert rec.generated[0]["num_steps"] == 50


def test_neighbors_mode_builds_each_sample_from_a_modern_neighbourhood(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "2", "--mode", "neighbors", "--seed", "3")
    assert rec.datasets[0].made == [(list(range(10, 18)), 3), (list(range(20, 28)), 3)]
    expected = np.random.default_rng(3)
    assert rec.neighbors == [int(expected.integers(1000)), int(expected.integers(1000))]


def test_the_table_has_one_row_per_target_with_its_psnr_and_dates(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "2")
    table = pd.read_csv(rec.out / "psnr.csv")
    assert list(table.columns) == ["sample", "view", "file_key", "target_year", "old_target_sample", "input_years",
                                   "psnr"]
    assert list(zip(table["sample"], table["view"])) == [(s, v) for s in (0, 1) for v in range(3, 8)]
    assert list(table["psnr"]) == pytest.approx([20.0] * 5 + [40.0] * 5, abs=1e-3)
    assert list(table["old_target_sample"]) == [True] * 5 + [False] * 5
    assert table["target_year"].iloc[0] == 1890.5 and table["input_years"].iloc[0] == "[2012.5, 2012.5, 2012.5]"


def test_a_contact_sheet_is_saved_per_sample(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "2")
    for i in range(2):
        assert Image.open(rec.out / f"sample_{i}.jpg").size == (8 * 224, 2 * 224 + 40)


def test_the_report_has_the_identity_check_and_the_mean_psnr_overall_and_per_target_group(monkeypatch, rec):
    run_main(monkeypatch, rec, "--samples", "2")
    report = json.loads((rec.out / "report.json").read_text())
    assert report["identity_check"] == {"max_abs_diff_zero_init": 0.0, "max_abs_diff_after_perturbing": 0.5}
    assert report["psnr_mean"] == pytest.approx(30.0, abs=1e-3)
    assert report["psnr_by_target_group"] == pytest.approx({"old_targets": 20.0, "modern_targets": 40.0}, abs=1e-3)


def test_each_sample_is_summarised_with_its_target_years_and_psnr(monkeypatch, rec, capsys):
    run_main(monkeypatch, rec, "--samples", "2")
    lines = capsys.readouterr().out.splitlines()
    assert "sample 0: target years [1890, 1890, 1890, 1890, 1890], PSNR 20.00 dB" in lines
    assert "sample 1: target years [2015, 2015, 2015, 2015, 2015], PSNR 40.00 dB" in lines


def test_the_default_output_folder_is_named_after_the_dataset_and_mode(monkeypatch, rec, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["seva_baseline.py", "--dataset", str(rec.dataset_dir), "--samples", "1",
                                      "--mode", "neighbors"])
    script.main()
    assert (tmp_path / "data" / "experiments" / "seva_baseline" / "25512_model0_neighbors" / "report.json").is_file()


def test_an_unknown_mode_is_refused(monkeypatch, rec, capsys):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, rec, "--mode", "random_walk")
    assert "invalid choice" in capsys.readouterr().err
