"""Unit tests for ``timemachine.megascenes.index``: the global MegaScenes index files and the scene table.

All inputs are tiny hand-written Parquet / JSON files in ``tmp_path`` or in-memory frames. Covered (beyond the
basic cases in ``tests/test_megascenes.py``):

* ``file_key``: bare names, MegaScenes/COLMAP paths and Commons titles map to one key; only a leading
  ``File:`` is stripped; spaces become underscores; Unicode is NFC-normalized;
* ``load_image_index``: all columns or a subset (``image_name`` always read), plus a ``file_key`` column;
* ``load_categories``: scene name -> integer id;
* ``load_recon_metadata``: one row per (scene, model), scenes without models, malformed entries rejected;
* ``select_scenes``: by name, by numeric id, unknown names rejected, or the ``top`` largest reconstructions
  above ``min_model_images``;
* ``build_scene_table``: deduplicated counts, the largest model and the registered paths per scene, scenes
  without a reconstruction or without an id, column order, dtypes and sorting.

Runs in the core environment (``.venv``: pandas, pyarrow).
"""
import json
import unicodedata

import pandas as pd
import pytest

from timemachine.megascenes.index import (
    build_scene_table, file_key, load_categories, load_image_index, load_recon_metadata, select_scenes,
)


# ----------------------------------------------------------------------------- file_key
@pytest.mark.parametrize("name, key", [
    ("A_B.jpg", "A_B.jpg"),
    ("A B.jpg", "A_B.jpg"),
    ("File:A B.jpg", "A_B.jpg"),
    ("commons/Some subcat/0/pictures/A B.jpg", "A_B.jpg"),
    ("images/110/925/commons/S/0/pictures/A_B.jpg", "A_B.jpg"),
    ("Not File:a prefix.jpg", "Not_File:a_prefix.jpg"),
    ("File:File:x.jpg", "File:x.jpg"),
    ("  two  spaces .jpg", "__two__spaces_.jpg"),
])
def test_file_key_normalizes_names_paths_and_titles(name, key):
    assert file_key(name) == key


def test_file_key_composes_decomposed_accents():
    decomposed = unicodedata.normalize("NFD", "Notre-Dame_é.jpg")
    assert decomposed != "Notre-Dame_é.jpg" and file_key(decomposed) == "Notre-Dame_é.jpg"


# ----------------------------------------------------------------------------- load_image_index
@pytest.fixture
def index_parquet(tmp_path):
    path = tmp_path / "images_index.parquet"
    pd.DataFrame({
        "cat": ["Notre-Dame", "Notre-Dame", "Arc"],
        "subcat": ["Notre-Dame", "Old", "Arc"],
        "image": ["commons/Notre-Dame/0/pictures/A B.jpg", "commons/Old/0/pictures/A B.jpg", "commons/Arc/0/pictures/c.jpg"],
        "image_name": ["A B.jpg", "A B.jpg", "File:c.jpg"],
        "width": [10, 10, 20],
    }).to_parquet(path)
    return path


def test_load_image_index_adds_a_file_key_column_to_all_columns(index_parquet):
    df = load_image_index(index_parquet)
    assert list(df.columns) == ["cat", "subcat", "image", "image_name", "width", "file_key"]
    assert df["file_key"].tolist() == ["A_B.jpg", "A_B.jpg", "c.jpg"]


def test_load_image_index_reads_only_the_requested_columns_plus_the_image_name(index_parquet):
    df = load_image_index(index_parquet, columns=["cat", "image"])
    assert sorted(df.columns) == ["cat", "file_key", "image", "image_name"]


def test_load_image_index_with_an_unknown_column_fails(index_parquet):
    with pytest.raises(Exception, match="no_such_column"):
        load_image_index(index_parquet, columns=["no_such_column"])


# ----------------------------------------------------------------------------- load_categories
def test_load_categories_maps_scene_names_to_integer_ids(tmp_path):
    path = tmp_path / "categories.json"
    path.write_text(json.dumps({"Notre-Dame de Paris": "110925", "Café": 7}), encoding="utf-8")
    assert load_categories(path) == {"Notre-Dame de Paris": 110925, "Café": 7}


# ----------------------------------------------------------------------------- load_recon_metadata
def write_recon(tmp_path, raw: dict):
    path = tmp_path / "recon_metadata.json"
    path.write_text(json.dumps(raw))
    return path


def test_load_recon_metadata_gives_one_row_per_scene_and_model(tmp_path):
    recon = load_recon_metadata(write_recon(tmp_path, {"5": ["A", 2, 4, 100, 30, 900]}))
    assert recon.to_dict("records") == [
        {"scene_id": 5, "scene": "A", "model": 0, "n_images": 4, "n_points": 100},
        {"scene_id": 5, "scene": "A", "model": 1, "n_images": 30, "n_points": 900},
    ]


def test_load_recon_metadata_accepts_numbers_stored_as_strings(tmp_path):
    recon = load_recon_metadata(write_recon(tmp_path, {"5": ["A", "1", "4", "100"]}))
    assert recon.loc[0, ["n_images", "n_points"]].tolist() == [4, 100]


def test_load_recon_metadata_of_a_scene_without_models_has_no_rows(tmp_path):
    recon = load_recon_metadata(write_recon(tmp_path, {"5": ["A", 0]}))
    assert recon.empty and list(recon.columns) == ["scene_id", "scene", "model", "n_images", "n_points"]


@pytest.mark.parametrize("entry", [["A", 2, 4, 100], ["A", 1, 4, 100, 7]], ids=["too few sizes", "too many sizes"])
def test_load_recon_metadata_rejects_entries_whose_sizes_do_not_match_the_model_count(tmp_path, entry):
    with pytest.raises(ValueError, match="Malformed recon_metadata entry for scene 9"):
        load_recon_metadata(write_recon(tmp_path, {"9": entry}))


# ----------------------------------------------------------------------------- select_scenes
@pytest.fixture
def scenes():
    return pd.DataFrame({
        "scene_id": [1, 2, 3, 4],
        "scene": ["Arc", "Notre-Dame", "Dom", "Tiny"],
        "largest_model_images": [500, 2000, 900, 10],
    })


def test_select_scenes_by_name(scenes):
    assert select_scenes(scenes, names=["Dom", "Arc"])["scene_id"].tolist() == [1, 3]


def test_select_scenes_by_numeric_id_given_as_text(scenes):
    assert select_scenes(scenes, names=["2", "Tiny"])["scene"].tolist() == ["Notre-Dame", "Tiny"]


def test_select_scenes_with_names_ignores_top_and_the_size_threshold(scenes):
    picked = select_scenes(scenes, names=["Tiny"], top=1, min_model_images=100)
    assert picked["scene"].tolist() == ["Tiny"]


def test_select_scenes_rejects_unknown_names_and_ids(scenes):
    with pytest.raises(KeyError, match=r"Unknown scenes: \['99', 'Nowhere'\]"):
        select_scenes(scenes, names=["Arc", "Nowhere", "99"])


def test_select_scenes_takes_the_top_largest_reconstructions(scenes):
    assert select_scenes(scenes, top=2)["scene"].tolist() == ["Notre-Dame", "Dom"]


def test_select_scenes_drops_scenes_below_the_minimum_model_size(scenes):
    assert select_scenes(scenes, min_model_images=500)["scene"].tolist() == ["Notre-Dame", "Dom", "Arc"]


def test_select_scenes_without_top_keeps_every_scene_by_size(scenes):
    assert select_scenes(scenes)["scene"].tolist() == ["Notre-Dame", "Dom", "Arc", "Tiny"]


# ----------------------------------------------------------------------------- build_scene_table
@pytest.fixture
def scene_table():
    index = pd.DataFrame({
        "cat": ["A", "A", "A", "B", "B", "C", "D"],
        "subcat": ["A", "A_old", "A", "B", "B", "C", "D"],
        "file_key": ["x", "x", "y", "z", "w", "v", "u"],
    })
    recon = pd.DataFrame({
        "scene_id": [5, 5, 5, 9, 77],
        "scene": ["A", "A", "A", "B", "elsewhere"],
        "model": [0, 1, 2, 0, 0],
        "n_images": [4, 30, 12, 50, 999],
        "n_points": [0, 0, 0, 0, 0],
    })
    categories = {"A": 5, "B": 9, "C": 11}                      # D has no id
    return build_scene_table(index, categories, recon)


def test_build_scene_table_has_its_columns_in_a_fixed_order(scene_table):
    assert list(scene_table.columns) == ["scene_id", "scene", "n_paths", "n_files", "n_subcats", "n_models",
                                         "largest_model", "largest_model_images", "registered_paths"]


def test_build_scene_table_counts_paths_unique_files_and_subcategories(scene_table):
    a = scene_table.set_index("scene").loc["A"]
    assert (a["n_paths"], a["n_files"], a["n_subcats"]) == (3, 2, 2)


def test_build_scene_table_finds_the_largest_model_and_sums_registered_paths(scene_table):
    a = scene_table.set_index("scene").loc["A"]
    assert (a["n_models"], a["largest_model"], a["largest_model_images"], a["registered_paths"]) == (3, 1, 30, 46)


def test_build_scene_table_marks_unreconstructed_scenes_with_zero_models_and_no_largest_model(scene_table):
    c = scene_table.set_index("scene").loc["C"]
    assert c["n_models"] == 0 and c["registered_paths"] == 0 and pd.isna(c["largest_model"])


def test_build_scene_table_keeps_scenes_without_an_id_and_ignores_models_of_scenes_without_images(scene_table):
    assert pd.isna(scene_table.set_index("scene").loc["D", "scene_id"])
    assert 77 not in scene_table["scene_id"].dropna().tolist()


def test_build_scene_table_uses_nullable_integers_for_ids_and_plain_integers_for_counts(scene_table):
    assert str(scene_table["scene_id"].dtype) == "Int64" and str(scene_table["largest_model"].dtype) == "Int64"
    assert all(pd.api.types.is_integer_dtype(scene_table[c])
               for c in ("n_models", "largest_model_images", "registered_paths"))


def test_build_scene_table_is_sorted_by_unique_files_with_a_fresh_index(scene_table):
    assert scene_table["n_files"].tolist() == sorted(scene_table["n_files"], reverse=True)
    assert scene_table["scene"].iloc[0] == "A" and list(scene_table.index) == list(range(4))
