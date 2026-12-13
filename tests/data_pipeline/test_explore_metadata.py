"""Tests for data_pipeline/explore_metadata.py, the first look at MegaScenes' metadata files.

The script has no functions: it runs top to bottom on ``data/raw/metadata/`` relative to the working directory.
Each test writes a tiny ``images_index.parquet`` and ``categories.json`` under ``tmp_path``, runs the module there
(``runpy``) and reads what it printed. Covered: the row count and the schema from the parquet footer; only the
first 5 rows shown; how ``categories.json`` is described (type and size, first five entries) for the real
dict layout and for a list; a missing metadata file refused. Runs in the core environment, no network::

    .venv/bin/python -m pytest tests/data_pipeline/test_explore_metadata.py
"""
import json
import runpy

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODULE = "data_pipeline.explore_metadata"


def write_metadata(root, n_rows: int = 7, categories=None):
    meta = root / "data" / "raw" / "metadata"
    meta.mkdir(parents=True)
    pq.write_table(pa.table({"cat": [f"Scene_{i}" for i in range(n_rows)],
                             "subcat": ["0"] * n_rows,
                             "image": [f"Scene_{i}/photo_{i}.jpg" for i in range(n_rows)],
                             "image_name": [f"photo_{i}.jpg" for i in range(n_rows)]}),
                   meta / "images_index.parquet", row_group_size=3)
    if categories is None:
        categories = {f"Scene_{i}": 100 + i for i in range(6)}
    if categories is not False:                         # False: no categories.json
        (meta / "categories.json").write_text(json.dumps(categories))


def run(tmp_path, monkeypatch, capsys) -> str:
    monkeypatch.chdir(tmp_path)
    runpy.run_module(MODULE, run_name="__main__")
    return capsys.readouterr().out


def test_it_prints_the_index_row_count_from_the_parquet_footer(tmp_path, monkeypatch, capsys):
    write_metadata(tmp_path, n_rows=7)
    assert run(tmp_path, monkeypatch, capsys).splitlines()[0] == "rows: 7"


def test_it_prints_the_column_names_and_types(tmp_path, monkeypatch, capsys):
    write_metadata(tmp_path)
    out = run(tmp_path, monkeypatch, capsys)
    for column in ("cat: string", "subcat: string", "image: string", "image_name: string"):
        assert column in out


def test_only_the_first_five_rows_are_shown(tmp_path, monkeypatch, capsys):
    write_metadata(tmp_path, n_rows=7)
    out = run(tmp_path, monkeypatch, capsys)
    assert all(f"photo_{i}.jpg" in out for i in range(5))
    assert "photo_5.jpg" not in out and "photo_6.jpg" not in out


def test_a_category_dict_is_described_by_its_size_and_first_five_entries(tmp_path, monkeypatch, capsys):
    write_metadata(tmp_path, categories={f"Scene_{i}": 100 + i for i in range(6)})
    lines = run(tmp_path, monkeypatch, capsys).splitlines()
    assert lines[-2] == "<class 'dict'> 6"
    assert lines[-1] == str([(f"Scene_{i}", 100 + i) for i in range(5)])


def test_a_category_list_is_described_by_its_size_and_first_five_elements(tmp_path, monkeypatch, capsys):
    write_metadata(tmp_path, categories=["a", "b", "c", "d", "e", "f", "g"])
    lines = run(tmp_path, monkeypatch, capsys).splitlines()
    assert lines[-2:] == ["<class 'list'> 7", "['a', 'b', 'c', 'd', 'e']"]


def test_a_missing_index_is_refused(tmp_path, monkeypatch, capsys):
    with pytest.raises(FileNotFoundError):
        run(tmp_path, monkeypatch, capsys)


def test_a_missing_category_file_is_refused_after_the_index_is_shown(tmp_path, monkeypatch, capsys):
    write_metadata(tmp_path, categories=False)
    with pytest.raises(FileNotFoundError, match="categories.json"):
        run(tmp_path, monkeypatch, capsys)
    assert capsys.readouterr().out.startswith("rows: 7")
