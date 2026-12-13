"""Unit tests for ``scripts/vet/select_shortlist.py`` (candidate test places: dated old photos, a modern
reconstruction, never trained on).

Covered:

* ``scene_ids``: scene ids from a dataset listing (``<id>_model<m>`` folder names), blank lines, and a line that
  names no dataset folder;
* ``file_key``: bucket paths become COLMAP-style file keys;
* ``main`` on a hand-built census (``DataPaths`` and the plan folder pointed at temporary folders): the per-scene
  counts (old photos, posed in any / the largest model, pre-1920, decades, modern posed), the ``--min-old`` and
  ``--min-modern`` gates, training places dropped, held-out places kept and flagged, the share of files shared
  with training places and ``--max-shared`` (held-out places exempt), skipped tables (non-numeric names,
  unreadable tables, no poses), the Wikidata join, the ``place`` label, the sort order and the output folder.

Pure pandas on temporary files; runs in the project environment (``.venv``).
"""
from __future__ import annotations

import sys
import unicodedata

import pandas as pd
import pytest

from timemachine.config import DataPaths
from tests.helpers import load_script

shortlist = load_script("vet/select_shortlist")

# --------------------------------------------------------------------------------------------------------------
# scene_ids, file_key
# --------------------------------------------------------------------------------------------------------------


def test_scene_ids_reads_the_id_of_every_listed_dataset_folder(tmp_path):
    listing = tmp_path / "scenes.txt"
    listing.write_text("data/datasets/25512_model0_v2\n  data/datasets/110925_model3  \n\n7_model0\n")
    assert shortlist.scene_ids(listing) == {25512, 110925, 7}


def test_scene_ids_of_an_empty_listing_is_empty(tmp_path):
    (tmp_path / "empty.txt").write_text("\n")
    assert shortlist.scene_ids(tmp_path / "empty.txt") == set()


def test_scene_ids_rejects_a_line_that_is_not_a_dataset_folder(tmp_path):
    (tmp_path / "bad.txt").write_text("data/datasets/notre_dame\n")
    with pytest.raises(AttributeError):
        shortlist.scene_ids(tmp_path / "bad.txt")


def test_file_key_keeps_the_last_path_part_in_nfc_with_underscores():
    name = unicodedata.normalize("NFD", "commons/Cat/0/pictures/Vue de Montréal.jpg")
    assert shortlist.file_key(name) == unicodedata.normalize("NFC", "Vue_de_Montréal.jpg")


# --------------------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------------------

GOOD, TRAINED, HELDOUT, SHARED, FEW_OLD, FEW_MODERN, NO_POSES = 1, 2, 3, 4, 5, 6, 7
NAMES = {GOOD: "Good_place", TRAINED: "Trained_place", HELDOUT: "Heldout_place", SHARED: "Shared_place",
         FEW_OLD: "Few_old", FEW_MODERN: "Few_modern", NO_POSES: "No_poses"}


def _dates(n_old, n_modern, prefix, old_years=(1900,), extra=()):
    """n_old old photos cycling through old_years, n_modern photos of 2010, plus extra rows."""
    rows = [(f"{prefix}_old{i}.jpg", y - 5, y, y - 2, 0.9, "photo")
            for i, y in enumerate(old_years[i % len(old_years)] for i in range(n_old))]
    rows += [(f"{prefix}_new{i}.jpg", 2010, 2010, 2010, 1.0, "photo") for i in range(n_modern)]
    rows += list(extra)
    return pd.DataFrame(rows, columns=["file_key", "date_lo", "date_hi", "date_mid", "date_confidence", "medium"])


@pytest.fixture
def census(tmp_path, monkeypatch):
    """A census of seven scenes plus the plan folder; returns a runner of ``main`` giving the CSV it wrote."""
    paths, plan = DataPaths(tmp_path / "data"), tmp_path / "plan"
    for sub in ("dates", "poses"):
        (paths.tables / sub).mkdir(parents=True)
    tables = {
        GOOD: _dates(3, 3, "g", old_years=(1900, 1915, 1955), extra=[
            ("g_painting.jpg", 1890, 1900, 1895, 0.9, "painting"),      # not a photograph
            ("g_late.jpg", 1955, 1970, 1962, 0.9, "photo"),            # dated after 1960
            ("g_unsure.jpg", 1900, 1910, 1905, 0.2, "photo"),          # not confident
            ("g_early.jpg", 2000, 2004, 2002, 1.0, "photo")]),         # posed, but before 2005
        TRAINED: _dates(5, 3, "t"),
        HELDOUT: _dates(2, 3, "h"),
        SHARED: _dates(2, 3, "s"),
        FEW_OLD: _dates(1, 3, "fo"),
        FEW_MODERN: _dates(4, 1, "fm"),
        NO_POSES: _dates(4, 0, "np"),
    }
    for sid, dates in tables.items():
        dates.to_parquet(paths.tables / "dates" / f"{sid}.parquet")
    pd.DataFrame({"file_key": ["x"]}).to_parquet(paths.tables / "dates" / "99.parquet")  # dating failed: no columns
    tables[GOOD].to_parquet(paths.tables / "dates" / f"{GOOD}_before_audit.parquet")   # a backup, not a scene

    poses = {
        # model 0 is the largest: g_new0..2 and g_early; model 1 holds g_old0 and g_old1
        GOOD: [(0, "g_new0.jpg"), (0, "g_new1.jpg"), (0, "g_new2.jpg"), (0, "g_early.jpg"), (0, "g_old1.jpg"),
               (1, "g_old0.jpg"), (1, "g_old1.jpg")],
        TRAINED: [(0, f"t_new{i}.jpg") for i in range(3)],
        HELDOUT: [(0, f"h_new{i}.jpg") for i in range(3)],
        SHARED: [(0, f"s_new{i}.jpg") for i in range(3)],
        FEW_OLD: [(0, f"fo_new{i}.jpg") for i in range(3)],
        FEW_MODERN: [(0, "fm_new0.jpg")],
    }
    for sid, rows in poses.items():
        pd.DataFrame(rows, columns=["model", "file_key"]).to_parquet(paths.tables / "poses" / f"{sid}.parquet")

    pd.DataFrame({"scene_id": list(NAMES) + [99], "scene": list(NAMES.values()) + ["Failed"],
                  "n_files": 100}).to_parquet(paths.scene_table)
    index = [(NAMES[sid], f"commons/{NAMES[sid]}/0/pictures/{k.replace('_', ' ')}")
             for sid, dates in tables.items() for k in dates.file_key]
    # SHARED and HELDOUT each have 2 of their 5 files also in the training place's category
    index += [(NAMES[TRAINED], f"commons/x/{k}") for k in ("s_new0.jpg", "s_new1.jpg", "h_new0.jpg", "h_new1.jpg")]
    paths.images_index.parent.mkdir(parents=True)
    pd.DataFrame(index, columns=["cat", "image"]).to_parquet(paths.images_index)

    (plan / "beyond" / "proxies").mkdir(parents=True)
    (plan / "change").mkdir()
    (plan / "scenes_train_ms1.txt").write_text(f"data/datasets/{TRAINED}_model0\n")
    (plan / "scenes_train_ms2.txt").write_text("\n")
    (plan / "scenes_heldout.txt").write_text(f"data/datasets/{HELDOUT}_model0_v2\n")
    pd.DataFrame({"scene": [NAMES[GOOD], NAMES[HELDOUT]], "qid": ["Q10", "Q30"], "classes": ["church", "bridge"]}
                 ).to_parquet(plan / "beyond" / "proxies" / "scene_qid_classes.parquet")
    pd.DataFrame({"qid": ["Q10"], "inception": [1163], "events": ["fire"]}).to_parquet(
        plan / "change" / "wikidata_change.parquet")

    monkeypatch.setattr(shortlist, "DataPaths", lambda: paths)
    monkeypatch.setattr(shortlist, "PLAN", plan)
    out = tmp_path / "vet" / "nested" / "shortlist.csv"

    def _run(*extra: str) -> pd.DataFrame:
        monkeypatch.setattr(sys, "argv", ["select_shortlist.py", "--out", str(out), "--min-old", "2",
                                          "--min-modern", "2", *extra])
        shortlist.main()
        return pd.read_csv(out).set_index("scene_id")

    return _run


def test_main_counts_old_photos_their_poses_decades_and_modern_posed_photos(census):
    row = census().loc[GOOD]
    assert row.old_photos == 3                       # g_old0..2: not the painting, late or unsure photo
    assert row.old_pre1920 == 2                      # dated by 1900 and 1915
    assert row.old_posed == 2 and row.old_posed_big == 1
    assert row.decades == 3
    assert row.modern_posed_big == 3                 # not g_early (before 2005)


def test_main_keeps_only_scenes_with_enough_old_and_modern_photos(census):
    t = census()
    assert FEW_OLD not in t.index and FEW_MODERN not in t.index
    t = census("--min-old", "1", "--min-modern", "1")
    assert {FEW_OLD, FEW_MODERN} <= set(t.index)


def test_main_drops_places_in_the_training_lists(census):
    assert TRAINED not in census().index


def test_main_keeps_and_flags_held_out_places_even_when_they_share_many_files(census):
    t = census()
    assert t.loc[HELDOUT, "heldout"]
    assert t.loc[HELDOUT, "shared_with_training"] == pytest.approx(0.4)
    assert not t.loc[GOOD, "heldout"]


def test_main_measures_the_share_of_files_shared_with_training_places(census):
    t = census("--max-shared", "0.5")
    assert t.loc[SHARED, "shared_with_training"] == pytest.approx(0.4)
    assert t.loc[GOOD, "shared_with_training"] == 0


def test_main_drops_places_sharing_more_than_max_shared_of_their_files(census):
    assert SHARED not in census("--max-shared", "0.2").index


def test_main_counts_nothing_as_posed_for_a_scene_without_a_poses_table(census):
    row = census("--min-modern", "0").loc[NO_POSES]
    assert (row.old_photos, row.old_posed, row.old_posed_big, row.modern_posed_big) == (4, 0, 0, 0)


def test_main_skips_tables_that_are_not_scenes_or_cannot_be_read(census):
    t = census("--min-old", "0", "--min-modern", "0")
    assert 99 not in t.index
    assert len(t) == len(set(t.index))               # the backup table of GOOD added no second row


def test_main_joins_the_wikidata_change_history_by_qid(census):
    t = census()
    assert (t.loc[GOOD, "qid"], t.loc[GOOD, "inception"], t.loc[GOOD, "events"]) == ("Q10", 1163, "fire")
    assert t.loc[HELDOUT, "classes"] == "bridge" and pd.isna(t.loc[HELDOUT, "events"])


def test_main_labels_each_place_with_spaces_for_the_judge(census):
    assert census().loc[GOOD, "place"] == "Good place"


def test_main_sorts_places_by_their_number_of_old_photos(census):
    t = census("--max-shared", "1")
    assert t.old_photos.tolist() == sorted(t.old_photos, reverse=True)
    assert t.index[0] == GOOD


def test_main_creates_the_output_folder(census, tmp_path):
    census()
    assert (tmp_path / "vet" / "nested" / "shortlist.csv").is_file()
