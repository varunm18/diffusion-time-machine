"""Unit tests for ``timemachine.data.preview``: contact sheets of dataset samples.

Samples are tiny hand-built dicts in the dataset's format (``images`` in [-1, 1], ``date`` intervals,
``is_input`` flags); the dataset is a plain list. Covered:

* ``sample_contact_sheet``: sheet size, each view's pixels mapped from [-1, 1] to [0, 255] (and clipped) at
  its slot below the label strip, and the labels (``IN``/``TGT``, one year or a year range, green for
  inputs and red for targets), recorded by swapping in a fake ``ImageDraw``;
* ``save_sample_previews``: the first ``n`` samples saved as JPEGs in a created directory, paths returned.

Runs in the core environment (``.venv``: torch, PIL).
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from timemachine.data import preview
from timemachine.data.preview import sample_contact_sheet, save_sample_previews

LABEL = 22          # height of the label strip above the thumbnails


def make_sample(values: list[float], dates: list[tuple[float, float]], is_input: list[bool], size: int = 8) -> dict:
    """Views filled with one constant value each."""
    images = torch.stack([torch.full((3, size, size), v) for v in values])
    return {"images": images, "date": torch.tensor(dates, dtype=torch.float64), "is_input": torch.tensor(is_input)}


@pytest.fixture
def labels(monkeypatch):
    """Record the text and colour of every label drawn on a sheet."""
    drawn = []

    class RecordingDraw:
        def __init__(self, image):
            self.real = ImageDraw.Draw(image)

        def text(self, xy, text, fill):
            drawn.append((xy, text, fill))
            self.real.text(xy, text, fill=fill)

    monkeypatch.setattr(preview, "ImageDraw", SimpleNamespace(Draw=RecordingDraw))
    return drawn


def test_contact_sheet_is_one_thumbnail_per_view_below_a_label_strip():
    sheet = sample_contact_sheet(make_sample([0.0] * 3, [(1900, 1901)] * 3, [True, False, False]), thumb=32)
    assert sheet.mode == "RGB" and sheet.size == (3 * 32, 32 + LABEL)


@pytest.mark.parametrize("value, pixel", [(-1.0, 0), (1.0, 255), (0.0, 127), (-3.0, 0), (5.0, 255)],
                         ids=["black", "white", "mid grey", "clipped low", "clipped high"])
def test_contact_sheet_maps_minus_one_to_one_onto_0_to_255(value, pixel):
    sheet = np.asarray(sample_contact_sheet(make_sample([value], [(1900, 1901)], [True]), thumb=16))
    assert (sheet[LABEL:] == pixel).all()


def test_contact_sheet_puts_each_view_in_its_own_slot():
    sheet = np.asarray(sample_contact_sheet(make_sample([-1.0, 1.0], [(1900, 1901)] * 2, [True, False]), thumb=16))
    assert (sheet[LABEL:, :16] == 0).all() and (sheet[LABEL:, 16:] == 255).all()
    assert (sheet[LABEL - 1, :, :] == 255).all()                # the strip background is white


def test_contact_sheet_resizes_views_to_the_thumbnail_size():
    sample = make_sample([1.0], [(1900, 1901)], [True], size=4)
    assert sample_contact_sheet(sample, thumb=40).size == (40, 40 + LABEL)


@pytest.mark.parametrize("date, is_input, text", [
    ((1890.0, 1891.0), True, "IN 1890"),
    ((1900.0, 1910.0), False, "TGT 1900-1909"),
    ((2014.51, 2014.52), False, "TGT 2014"),                    # a single day
    ((1900.0, 1902.0), True, "IN 1900-1901"),
])
def test_contact_sheet_labels_say_input_or_target_and_the_year_or_year_range(labels, date, is_input, text):
    sample_contact_sheet(make_sample([0.0], [date], [is_input]))
    assert [t for _, t, _ in labels] == [text]


def test_contact_sheet_labels_are_green_for_inputs_and_red_for_targets_at_each_slot(labels):
    sample_contact_sheet(make_sample([0.0] * 2, [(1900, 1901)] * 2, [True, False]), thumb=50)
    assert [(xy, fill) for xy, _, fill in labels] == [((4, 4), (0, 140, 0)), ((54, 4), (200, 0, 0))]


def test_save_sample_previews_saves_the_first_n_samples_as_jpegs(tmp_path):
    dataset = [make_sample([v], [(1900, 1901)], [True]) for v in (-1.0, 0.0, 1.0)]
    out = tmp_path / "previews" / "nested"
    paths = save_sample_previews(dataset, out, n=2)
    assert paths == [out / "sample_0.jpg", out / "sample_1.jpg"]
    assert sorted(p.name for p in out.iterdir()) == ["sample_0.jpg", "sample_1.jpg"]
    with Image.open(paths[1]) as image:
        assert image.format == "JPEG" and image.size == (256, 256 + LABEL)


def test_save_sample_previews_overwrites_previews_in_an_existing_directory(tmp_path):
    (tmp_path / "sample_0.jpg").write_bytes(b"old")
    save_sample_previews([make_sample([1.0], [(1900, 1901)], [True])], tmp_path, n=1)
    with Image.open(tmp_path / "sample_0.jpg") as image:
        assert image.format == "JPEG"
