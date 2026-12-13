"""Tests for data_pipeline/inspect_reconstruction.py, the first look at a downloaded COLMAP model.

``read_model`` (tested in ``test_colmap_reader.py``) is replaced by a stand-in returning hand-made cameras and
images, and the index path points at a tiny ``images_index.parquet`` in ``tmp_path``; ``main`` is run with a given
command line and what it prints is read back. Covered: the counts of cameras and registered images, the camera
models, the smallest and largest width and whether cameras are shared; the first 5 image names; the index rows
of exactly the named scene; matching on the full path and on the file name with underscores read as spaces; the
unmatched names (first 5) shown only when there are some; the default model folder and scene (the Taj Mahal).
Runs in the core environment, no network::

    .venv/bin/python -m pytest tests/data_pipeline/test_inspect_reconstruction.py
"""
import sys
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import data_pipeline.inspect_reconstruction as inspect_reconstruction

INDEX_ROWS = [  # (cat, image, image_name): spaces, as in MegaScenes' index
    ("Taj_Mahal", "Taj Mahal/0/pictures/Taj Mahal at dawn.jpg", "Taj Mahal at dawn.jpg"),
    ("Taj_Mahal", "Taj Mahal/0/pictures/Gate 2004.jpg", "Gate 2004.jpg"),
    ("Taj_Mahal", "Taj Mahal/1/pictures/Moved folder.jpg", "Moved folder.jpg"),
    ("Taj_Mahal_Mosque", "Taj Mahal Mosque/0/pictures/Mosque.jpg", "Mosque.jpg"),
]


def camera(model="SIMPLE_RADIAL", width=1024):
    return SimpleNamespace(model=model, width=width)


def image(name):
    return SimpleNamespace(name=name)


@pytest.fixture
def index(tmp_path, monkeypatch):
    path = tmp_path / "images_index.parquet"
    pq.write_table(pa.table({"cat": [r[0] for r in INDEX_ROWS], "subcat": ["0"] * len(INDEX_ROWS),
                             "image": [r[1] for r in INDEX_ROWS], "image_name": [r[2] for r in INDEX_ROWS]}), path)
    monkeypatch.setattr(inspect_reconstruction, "INDEX", str(path))
    return path


def run(monkeypatch, capsys, cameras, images, *argv) -> SimpleNamespace:
    """Run ``main`` with ``read_model`` returning ``cameras`` / ``images``; returns the output and the folder read."""
    read = []

    def read_model(model_dir):
        read.append(model_dir)
        return cameras, images

    monkeypatch.setattr(inspect_reconstruction, "read_model", read_model)
    monkeypatch.setattr(sys, "argv", ["inspect_reconstruction.py", *argv])
    inspect_reconstruction.main()
    return SimpleNamespace(out=capsys.readouterr().out, read=read)


def line_after(out: str, prefix: str) -> str:
    return next(line for line in out.splitlines() if line.startswith(prefix))


MATCHING = {1: image("Taj_Mahal/0/pictures/Taj_Mahal_at_dawn.jpg"), 2: image("Taj_Mahal/0/pictures/Gate_2004.jpg")}


# ----------------------------------------------------------------------------- the model
def test_it_counts_cameras_and_registered_images(index, monkeypatch, capsys):
    out = run(monkeypatch, capsys, {1: camera(), 2: camera()}, MATCHING, "model", "Taj_Mahal").out
    assert out.splitlines()[0] == "cameras: 2   registered images: 2"


def test_it_counts_the_camera_models(index, monkeypatch, capsys):
    cameras = {1: camera("SIMPLE_RADIAL"), 2: camera("PINHOLE"), 3: camera("SIMPLE_RADIAL")}
    out = run(monkeypatch, capsys, cameras, MATCHING, "model", "Taj_Mahal").out
    assert line_after(out, "camera models:") == "camera models: {'SIMPLE_RADIAL': 2, 'PINHOLE': 1}"


def test_it_reports_the_smallest_and_largest_image_width(index, monkeypatch, capsys):
    cameras = {1: camera(width=800), 2: camera(width=12000), 3: camera(width=640)}
    out = run(monkeypatch, capsys, cameras, MATCHING, "model", "Taj_Mahal").out
    assert line_after(out, "image widths:") == "image widths: min 640, max 12000"


@pytest.mark.parametrize("n_cameras, shared", [(1, True), (2, False)])
def test_cameras_are_shared_when_there_are_more_images_than_cameras(index, monkeypatch, capsys, n_cameras, shared):
    cameras = {i: camera() for i in range(n_cameras)}
    out = run(monkeypatch, capsys, cameras, MATCHING, "model", "Taj_Mahal").out
    assert line_after(out, "cameras shared") == f"cameras shared by several images: {shared}"


def test_the_first_five_registered_image_names_are_shown_quoted(index, monkeypatch, capsys):
    images = {i: image(f"dir/photo_{i}.jpg") for i in range(7)}
    out = run(monkeypatch, capsys, {1: camera()}, images, "model", "Taj_Mahal").out
    shown = out.split("first 5 registered image names:\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert shown == [f"   'dir/photo_{i}.jpg'" for i in range(5)]


# ----------------------------------------------------------------------------- matching the index
def test_only_the_named_scenes_index_rows_are_loaded(index, monkeypatch, capsys):
    out = run(monkeypatch, capsys, {1: camera()}, MATCHING, "model", "Taj_Mahal").out
    assert line_after(out, "index rows for scene") == "index rows for scene 'Taj_Mahal': 3"


def test_names_match_the_index_with_underscores_read_as_spaces(index, monkeypatch, capsys):
    out = run(monkeypatch, capsys, {1: camera()}, MATCHING, "model", "Taj_Mahal").out
    assert line_after(out, "matches on full path") == "matches on full path (underscores = spaces): 2/2"
    assert line_after(out, "matches on filename only") == "matches on filename only:                    2/2"


def test_a_name_in_another_folder_still_matches_on_its_file_name(index, monkeypatch, capsys):
    images = {**MATCHING, 3: image("Taj_Mahal/0/pictures/Moved_folder.jpg")}
    out = run(monkeypatch, capsys, {1: camera()}, images, "model", "Taj_Mahal").out
    assert line_after(out, "matches on full path").endswith(" 2/3")
    assert line_after(out, "matches on filename only").endswith(" 3/3")


def test_without_unmatched_names_no_unmatched_list_is_printed(index, monkeypatch, capsys):
    out = run(monkeypatch, capsys, {1: camera()}, MATCHING, "model", "Taj_Mahal").out
    assert "unmatched" not in out


def test_the_first_five_unmatched_names_are_shown_to_diagnose(index, monkeypatch, capsys):
    unknown = {10 + i: image(f"Taj_Mahal/0/pictures/Unknown_{i}.jpg") for i in range(6)}
    out = run(monkeypatch, capsys, {1: camera()}, {**MATCHING, **unknown}, "model", "Taj_Mahal").out
    listed = out.split("6 unmatched; first 5 (to diagnose):\n", 1)[1].splitlines()
    assert listed == [f"   'Taj_Mahal/0/pictures/Unknown_{i}.jpg'" for i in range(5)]


def test_a_scene_missing_from_the_index_matches_nothing(index, monkeypatch, capsys):
    out = run(monkeypatch, capsys, {1: camera()}, MATCHING, "model", "Taj").out
    assert line_after(out, "index rows for scene") == "index rows for scene 'Taj': 0"
    assert line_after(out, "matches on filename only").endswith(" 0/2")


# ----------------------------------------------------------------------------- arguments
def test_the_model_folder_given_is_the_one_read(index, monkeypatch, capsys):
    assert run(monkeypatch, capsys, {1: camera()}, MATCHING, "data/raw/x/colmap/3", "Taj_Mahal").read == [
        "data/raw/x/colmap/3"]


def test_by_default_it_reads_the_taj_mahals_first_model(index, monkeypatch, capsys):
    result = run(monkeypatch, capsys, {1: camera()}, MATCHING)
    assert result.read == ["data/raw/taj/colmap/0"]
    assert line_after(result.out, "index rows for scene") == "index rows for scene 'Taj_Mahal': 3"
