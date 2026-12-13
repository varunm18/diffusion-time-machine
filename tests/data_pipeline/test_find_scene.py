"""Tests for data_pipeline/find_scene.py, looking a MegaScenes scene up by name.

The script has no functions: it runs top to bottom on ``data/raw/metadata/`` relative to the working directory,
with the query as its first argument. Each test writes a tiny ``categories.json`` and ``images_index.parquet``
under ``tmp_path``, runs the module there (``runpy``) and reads what it printed. Covered: the matching scene
names with their IDs (a case-insensitive "contains", sorted by name); the image count per matching scene from the
index (most images first) with the same case-insensitive match; the example image paths (at most 5); the Taj
Mahal as the default query; a query that matches nothing. Runs in the core environment, no network::

    .venv/bin/python -m pytest tests/data_pipeline/test_find_scene.py
"""
import json
import runpy
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODULE = "data_pipeline.find_scene"

CATEGORIES = {"Taj_Mahal": 113197, "Taj_Mahal_Mosque": 200001, "Notre-Dame_de_Paris": 25512, "Mahal_Palace": 7}
IMAGES = {"Taj_Mahal": 6, "Taj_Mahal_Mosque": 2, "Notre-Dame_de_Paris": 3, "Mahal_Palace": 1}


@pytest.fixture
def metadata(tmp_path, monkeypatch):
    meta = tmp_path / "data" / "raw" / "metadata"
    meta.mkdir(parents=True)
    (meta / "categories.json").write_text(json.dumps(CATEGORIES))
    rows = [(cat, f"{cat}/0/pictures/photo_{i}.jpg") for cat, n in IMAGES.items() for i in range(n)]
    pq.write_table(pa.table({"cat": [c for c, _ in rows], "subcat": ["0"] * len(rows), "image": [p for _, p in rows],
                             "image_name": [p.rsplit("/", 1)[1] for _, p in rows]}), meta / "images_index.parquet")
    monkeypatch.chdir(tmp_path)


def run(monkeypatch, capsys, *argv) -> str:
    monkeypatch.setattr(sys, "argv", ["find_scene.py", *argv])
    runpy.run_module(MODULE, run_name="__main__")
    return capsys.readouterr().out


def section(out: str, title: str) -> list[str]:
    """The lines after ``title`` up to the next blank line."""
    lines = out.split(title, 1)[1].splitlines()[1:]
    return lines[: lines.index("")] if "" in lines else lines


def test_matching_scene_names_are_listed_with_their_ids_sorted_by_name(metadata, monkeypatch, capsys):
    out = run(monkeypatch, capsys, "Mahal")
    assert out.splitlines()[0] == "3 scene names containing 'Mahal':"
    assert out.splitlines()[1:4] == [f"  {7:>8}  Mahal_Palace", f"  {113197:>8}  Taj_Mahal",
                                     f"  {200001:>8}  Taj_Mahal_Mosque"]


def test_the_name_search_ignores_case(metadata, monkeypatch, capsys):
    out = run(monkeypatch, capsys, "notre-dame")
    assert out.splitlines()[:2] == ["1 scene names containing 'notre-dame':", f"  {25512:>8}  Notre-Dame_de_Paris"]


def test_the_images_of_each_matching_scene_are_counted_most_first(metadata, monkeypatch, capsys):
    out = run(monkeypatch, capsys, "Taj_Mahal")
    counts = section(out, "images per scene in the index:")
    assert counts[0] == "cat"
    assert [line.split() for line in counts[1:3]] == [["Taj_Mahal", "6"], ["Taj_Mahal_Mosque", "2"]]


def test_the_image_count_uses_the_same_case_insensitive_match_as_the_names(metadata, monkeypatch, capsys):
    out = run(monkeypatch, capsys, "taj_mahal")
    counts = section(out, "images per scene in the index:")
    assert [line.split() for line in counts[1:3]] == [["Taj_Mahal", "6"], ["Taj_Mahal_Mosque", "2"]]


def test_at_most_five_example_image_paths_are_shown(metadata, monkeypatch, capsys):
    out = run(monkeypatch, capsys, "Taj_Mahal")
    paths = section(out, "sample image paths:")
    assert len(paths) == 5
    assert [line.split()[1] for line in paths] == [f"Taj_Mahal/0/pictures/photo_{i}.jpg" for i in range(5)]


def test_the_taj_mahal_is_the_default_query(metadata, monkeypatch, capsys):
    out = run(monkeypatch, capsys)
    assert out.splitlines()[0] == "2 scene names containing 'Taj_Mahal':"


def test_a_query_that_matches_nothing_lists_no_scene_and_no_image(metadata, monkeypatch, capsys):
    out = run(monkeypatch, capsys, "Atlantis")
    assert out.splitlines()[0] == "0 scene names containing 'Atlantis':"
    assert "Taj" not in out and "Notre" not in out


def test_missing_metadata_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="categories.json"):
        run(monkeypatch, capsys, "Taj")
