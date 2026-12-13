"""Unit tests for ``scripts/vet/build_pairs.py`` (old/modern photo pairs for the change judge).

Covered:

* ``file_key``: bucket paths become COLMAP-style file keys (last path part, NFC, spaces to underscores);
* ``pick_old``: round-robin over decades (oldest first), posed then confident photos first within a decade, the
  size limit, and an empty pool;
* ``main`` on a tiny synthetic census (two scenes plus one without tables), with the MegaScenes bucket, the
  DINOv2 model and its processor replaced by fakes: which photos count as old and modern, the stats row of each
  scene, which old photos are judged (best match, ``--min-similarity``, ``--n-old``, ``--n-old-pool``), the modern
  photo each one is paired with, the modern-vs-modern control pairs (5+ years apart, none when no such pair
  exists), ``--n-modern`` spacing, ``--side`` shrinking, failed downloads, the image cache, and the
  ``pairs.jsonl`` / ``scene_stats.csv`` formats.

The fake DINOv2 feature of an image is its mean colour minus 0.5, so the similarities follow from the colours
painted into the fake bucket's images. No network, GPU or model weights: the DINOv2 snapshot folder the script
lists at import time is replaced by a placeholder path. Runs in the project environment (``.venv``).
"""
from __future__ import annotations

import io
import json
import sys
import unicodedata
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import timemachine.megascenes.s3 as s3
from timemachine.config import DataPaths
from tests.helpers import load_script


def _load_without_weights() -> ModuleType:
    """Load the script with the DINOv2 snapshot folder listed as a placeholder (no weights path needed) and
    without leaking its generic User-Agent into other tests."""
    real_iterdir, user_agent = Path.iterdir, s3.USER_AGENT

    def iterdir(self: Path):
        return iter([self / "placeholder"]) if self.name == "snapshots" else real_iterdir(self)

    with mock.patch.object(Path, "iterdir", iterdir):
        module = load_script("vet/build_pairs")
    module.LOADED_USER_AGENT = s3.USER_AGENT
    s3.USER_AGENT = user_agent
    return module


build_pairs = _load_without_weights()

# --------------------------------------------------------------------------------------------------------------
# file_key and pick_old
# --------------------------------------------------------------------------------------------------------------


def test_loading_the_script_switches_the_bucket_client_to_a_generic_user_agent():
    assert build_pairs.LOADED_USER_AGENT == "research-data-client/0.1"


def test_file_key_keeps_only_the_last_path_part_with_underscores_for_spaces():
    assert build_pairs.file_key("commons/Some place/0/pictures/Old view 1.jpg") == "Old_view_1.jpg"


def test_file_key_normalizes_decomposed_unicode_to_nfc():
    decomposed = unicodedata.normalize("NFD", "commons/x/Cathédrale.jpg")
    assert build_pairs.file_key(decomposed) == unicodedata.normalize("NFC", "Cathédrale.jpg")


def _old(rows):
    return pd.DataFrame(rows, columns=["file_key", "date_mid", "posed", "date_confidence"])


def test_pick_old_takes_one_photo_per_decade_in_turn_starting_with_the_oldest_decade():
    old = _old([("a1", 1901, False, 0.9), ("a2", 1903, False, 0.8), ("b1", 1925, False, 0.9),
                ("c1", 1950, False, 0.9), ("c2", 1951, False, 0.7)])
    assert build_pairs.pick_old(old, 5).file_key.tolist() == ["a1", "b1", "c1", "a2", "c2"]


def test_pick_old_prefers_posed_photos_and_then_confident_ones_within_a_decade():
    old = _old([("unposed_sure", 1910, False, 1.0), ("posed_unsure", 1911, True, 0.5),
                ("posed_sure", 1912, True, 0.9)])
    assert build_pairs.pick_old(old, 3).file_key.tolist() == ["posed_sure", "posed_unsure", "unposed_sure"]


def test_pick_old_stops_at_n_photos_even_in_the_middle_of_a_round():
    old = _old([("a1", 1901, False, 0.9), ("b1", 1925, False, 0.9), ("c1", 1950, False, 0.9)])
    assert build_pairs.pick_old(old, 2).file_key.tolist() == ["a1", "b1"]


def test_pick_old_returns_every_photo_when_fewer_than_n_exist():
    old = _old([("a1", 1901, False, 0.9), ("a2", 1902, False, 0.8)])
    assert sorted(build_pairs.pick_old(old, 10).file_key) == ["a1", "a2"]


def test_pick_old_of_an_empty_pool_is_empty():
    assert len(build_pairs.pick_old(_old([]), 5)) == 0


# --------------------------------------------------------------------------------------------------------------
# main, on a synthetic census
# --------------------------------------------------------------------------------------------------------------

SID, SCENE = 101, "Place_A"            # the scene with old and modern photos
SID_FLAT = 102                         # modern photos all within five years: no control pair
SID_NO_OLD = 103                       # no old photo at all
SID_MISSING = 104                      # no census tables

RED, GREEN, BLUE_GREEN = (255, 0, 0), (0, 255, 0), (0, 128, 255)
CYAN_GREEN, YELLOW = (0, 255, 128), (255, 255, 0)

# file_key -> (colour, medium, date_lo, date_hi, date_mid, date_confidence)
PHOTOS = {
    SID: {
        "o1.jpg": (RED, "photo", 1895, 1905, 1900, 0.9),          # matches m1 (similarity ~1)
        "o2.jpg": (CYAN_GREEN, "photo", 1945, 1955, 1950, 0.8),   # matches m2 (~0.82), m3 (~0.5)
        "o3.jpg": (YELLOW, "photo", 1925, 1935, 1930, 0.7),       # matches nothing (best ~0.33)
        "painting.jpg": (RED, "painting", 1890, 1900, 1895, 0.9),  # not a photograph
        "late.jpg": (RED, "photo", 1955, 1965, 1960, 0.9),        # dated after 1960 at the latest
        "unsure.jpg": (RED, "photo", 1900, 1910, 1905, 0.3),      # date not confident
        "elsewhere.jpg": (RED, "photo", 1900, 1910, 1905, 0.9),   # not in this scene's index category
        "m1.jpg": (RED, "photo", 2010, 2010, 2010, 1.0),
        "m2.jpg": (GREEN, "photo", 2012, 2012, 2012, 1.0),
        "m3.jpg": (BLUE_GREEN, "photo", 2020, 2020, 2020, 1.0),
        "small_model.jpg": (RED, "photo", 2015, 2015, 2015, 1.0),  # posed only in the smaller model
        "early.jpg": (RED, "photo", 2003, 2003, 2003, 1.0),       # posed, but before 2005
    },
    SID_FLAT: {
        "f_old.jpg": (RED, "photo", 1900, 1900, 1900, 0.9),
        "f1.jpg": (RED, "photo", 2010, 2010, 2010, 1.0),
        "f2.jpg": (GREEN, "photo", 2013, 2013, 2013, 1.0),
    },
    SID_NO_OLD: {
        "n1.jpg": (RED, "photo", 2010, 2010, 2010, 1.0),
    },
}
POSES = {
    SID: [(0, "m1.jpg"), (0, "m2.jpg"), (0, "m3.jpg"), (0, "early.jpg"), (1, "small_model.jpg"), (1, "o1.jpg")],
    SID_FLAT: [(0, "f1.jpg"), (0, "f2.jpg")],
    SID_NO_OLD: [(0, "n1.jpg")],
}
SCENE_NAMES = {SID: SCENE, SID_FLAT: "Flat_place", SID_NO_OLD: "New_place", SID_MISSING: "Missing_place"}


def _jpeg(colour, size=(64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


class FakeBucket:
    """Serves a solid-colour JPEG per image key; records the keys asked for; fails for chosen file keys."""

    def __init__(self, colours: dict[str, tuple], fail: set[str]):
        self.colours, self.fail, self.keys = colours, fail, []

    def get(self, key: str) -> bytes:
        self.keys.append(key)
        name = key.rsplit("/", 1)[-1]
        if name in self.fail:
            raise OSError("download failed")
        return _jpeg(self.colours[name])


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeProcessor:
    """Images -> their mean colour minus 0.5, as ``pixel_values``."""

    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def __call__(self, images, return_tensors):
        means = np.stack([np.asarray(im, dtype=np.float32).mean(axis=(0, 1)) / 255 - 0.5 for im in images])
        return FakeBatch(pixel_values=torch.from_numpy(means))


class FakeDino:
    """A 'model' whose CLS token is its input."""
    device = "cpu"

    @classmethod
    def from_pretrained(cls, path):
        return cls()

    def eval(self):
        return self

    def to(self, device):
        return self

    def __call__(self, pixel_values):
        return SimpleNamespace(last_hidden_state=pixel_values[:, None, :])


def _feature(colour) -> np.ndarray:
    f = np.asarray(colour, dtype=float) / 255 - 0.5
    return f / np.linalg.norm(f)


def _write_census(root: Path) -> None:
    paths = DataPaths(root)
    for sub in ("dates", "poses"):
        (paths.tables / sub).mkdir(parents=True)
    index = []
    for sid, photos in PHOTOS.items():
        rows = [(k, medium, lo, hi, mid, conf) for k, (_, medium, lo, hi, mid, conf) in photos.items()]
        pd.DataFrame(rows, columns=["file_key", "medium", "date_lo", "date_hi", "date_mid", "date_confidence"]
                     ).to_parquet(paths.tables / "dates" / f"{sid}.parquet")
        pd.DataFrame(POSES[sid], columns=["model", "file_key"]).to_parquet(paths.tables / "poses" / f"{sid}.parquet")
        for k in photos:
            category = "Other_place" if k == "elsewhere.jpg" else SCENE_NAMES[sid]
            index.append((category, f"commons/{category}/0/pictures/{k.replace('_', ' ')}"))
    paths.images_index.parent.mkdir(parents=True)
    pd.DataFrame(index, columns=["cat", "image"]).to_parquet(paths.images_index)


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run ``main`` on the synthetic census; returns (pairs, stats, bucket, out folder)."""
    root, out = tmp_path / "data", tmp_path / "out"
    _write_census(root)
    scenes = tmp_path / "shortlist.csv"
    pd.DataFrame({"scene_id": list(SCENE_NAMES), "scene": list(SCENE_NAMES.values()),
                  "place": [n.replace("_", " ") for n in SCENE_NAMES.values()]}).to_csv(scenes, index=False)
    colours = {k: v[0] for photos in PHOTOS.values() for k, v in photos.items()}
    transformers = ModuleType("transformers")
    transformers.AutoImageProcessor, transformers.AutoModel = FakeProcessor, FakeDino
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(build_pairs, "DataPaths", lambda: DataPaths(root))

    def _run(*extra: str, fail: frozenset = frozenset()):
        bucket = FakeBucket(colours, set(fail))
        monkeypatch.setattr(build_pairs.s3, "MegaScenesBucket", lambda: bucket)
        monkeypatch.setattr(sys, "argv", ["build_pairs.py", "--scenes", str(scenes), "--out", str(out),
                                          "--n-controls", "2", *extra])
        build_pairs.main()
        pairs = [json.loads(line) for line in (out / "pairs.jsonl").read_text().splitlines()]
        stats = pd.read_csv(out / "scene_stats.csv").set_index("scene_id")
        return pairs, stats, bucket, out

    return _run


def _real(pairs, sid=SID):
    return {p["old_key"]: p for p in pairs if not p["control"] and p["scene_id"] == sid}


def _controls(pairs, sid=SID):
    return [(p["old_key"], p["new_key"]) for p in pairs if p["control"] and p["scene_id"] == sid]


def test_main_skips_a_scene_without_census_tables(run):
    _, stats, _, _ = run()
    assert SID_MISSING not in stats.index


def test_main_counts_only_confident_photographs_dated_by_1960_as_old(run):
    _, stats, _, _ = run()
    assert stats.loc[SID, "old_photos"] == 3                  # o1, o2, o3
    assert stats.loc[SID, "old_posed"] == 1                   # o1 is posed (in the smaller model)
    assert stats.loc[SID, "old_pre1920"] == 1                 # o1


def test_main_counts_as_modern_only_photos_from_2005_posed_in_the_largest_model(run):
    _, stats, _, _ = run()
    assert stats.loc[SID, "modern_posed"] == 3                # m1, m2, m3
    assert stats.loc[SID, "largest_model"] == 4               # m1, m2, m3, early


def test_main_records_how_many_old_photos_match_a_modern_one(run):
    _, stats, _, _ = run()
    row = stats.loc[SID]
    assert (row.old_pool, row.old_matched_06, row.old_matched_05) == (3, 2, 2)
    assert row.best_match == pytest.approx(1.0, abs=0.01)


def test_main_keeps_a_scene_without_old_photos_in_the_stats_but_makes_no_pairs_for_it(run):
    pairs, stats, _, _ = run()
    assert stats.loc[SID_NO_OLD, "old_photos"] == 0
    assert not [p for p in pairs if p["scene_id"] == SID_NO_OLD]


def test_main_pairs_each_judged_old_photo_with_its_most_similar_modern_photo(run):
    pairs, _, _, _ = run()
    real = _real(pairs)
    assert {k: p["new_key"] for k, p in real.items()} == {"o1.jpg": "m1.jpg", "o2.jpg": "m2.jpg"}


def test_main_does_not_judge_old_photos_below_the_minimum_similarity(run):
    pairs, _, _, _ = run("--min-similarity", "0.9")
    assert set(_real(pairs)) == {"o1.jpg"}


def test_main_judges_at_most_n_old_photos_per_scene_the_best_matching_first(run):
    pairs, _, _, _ = run("--n-old", "1")
    assert set(_real(pairs)) == {"o1.jpg"}


def test_main_matches_only_the_old_photo_pool_spread_over_decades(run):
    pairs, stats, _, _ = run("--n-old-pool", "2")              # decades 1900 and 1930: o1 and o3, not o2
    assert stats.loc[SID, "old_pool"] == 2
    assert set(_real(pairs)) == {"o1.jpg"}


def test_main_writes_the_judge_fields_of_an_old_modern_pair(run):
    pairs, _, _, out = run()
    pair = _real(pairs)["o2.jpg"]
    expected_similarity = round(float(_feature(CYAN_GREEN) @ _feature(GREEN)), 3)
    assert pair["id"] == f"{SID}|o2.jpg"
    assert (pair["scene"], pair["place"], pair["a_year"], pair["b_year"]) == (SCENE, "Place A", 1950, 2012)
    assert pair["similarity"] == pytest.approx(expected_similarity, abs=0.02)
    assert pair["old_posed"] is False and pair["control"] is False
    assert Path(pair["a"]).is_absolute() and Path(pair["a"]).parent == (out / "images" / str(SID)).resolve()
    assert Path(pair["a"]).name.endswith("_old.jpg") and Path(pair["b"]).name.endswith("_new.jpg")


def test_main_flags_whether_the_old_photo_is_posed(run):
    pairs, _, _, _ = run()
    assert _real(pairs)["o1.jpg"]["old_posed"] is True


def test_main_adds_control_pairs_of_modern_photos_taken_five_or_more_years_apart(run):
    pairs, _, _, _ = run()
    # controls start at m1 (only m3 is 5+ years away) and m3 (m2 looks more like it than m1), earlier first
    assert sorted(_controls(pairs)) == [("m1.jpg", "m3.jpg"), ("m2.jpg", "m3.jpg")]
    control = next(p for p in pairs if p["control"] and p["old_key"] == "m1.jpg")
    assert control["id"] == f"{SID}|ctrl|m1.jpg"
    assert (control["a_year"], control["b_year"]) == (2010, 2020)
    assert "old_posed" not in control


def test_main_makes_no_control_pair_when_no_modern_photos_are_five_years_apart(run):
    pairs, _, _, _ = run()
    assert _controls(pairs, SID_FLAT) == []
    assert set(_real(pairs, SID_FLAT)) == {"f_old.jpg"}


def test_main_spreads_n_modern_photos_evenly_over_the_model(run):
    pairs, _, _, out = run("--n-modern", "2")                  # the first and last modern photo: m1 and m3
    assert sorted(p.name for p in (out / "images" / str(SID)).glob("*_new.jpg")) == ["000_new.jpg", "001_new.jpg"]
    assert _real(pairs)["o2.jpg"]["new_key"] == "m3.jpg"


def test_main_shrinks_fetched_images_to_the_requested_side(run):
    _, _, _, out = run("--side", "32")
    sizes = {Image.open(f).size for f in (out / "images" / str(SID)).glob("*.jpg")}
    assert sizes == {(32, 24)}


def test_main_leaves_out_photos_whose_download_fails(run):
    pairs, stats, _, _ = run(fail=frozenset({"o2.jpg"}))
    assert stats.loc[SID, "old_pool"] == 2
    assert "o2.jpg" not in _real(pairs)


def test_main_makes_no_pairs_for_a_scene_whose_old_photos_all_fail_to_download(run):
    pairs, stats, _, _ = run(fail=frozenset({"o1.jpg", "o2.jpg", "o3.jpg"}))
    assert not [p for p in pairs if p["scene_id"] == SID]
    assert stats.loc[SID, "old_photos"] == 3 and np.isnan(stats.loc[SID, "old_pool"])


def test_main_reuses_images_already_in_the_output_folder(run):
    run()
    _, _, bucket, _ = run()
    assert bucket.keys == []


def test_main_fetches_images_by_their_bucket_key(run):
    _, _, bucket, _ = run()
    assert f"images/{s3.scene_prefix(SID)}/commons/{SCENE}/0/pictures/m1.jpg" in bucket.keys


def test_main_writes_one_json_object_per_line_and_one_stats_row_per_scene_with_tables(run):
    pairs, stats, _, out = run()
    lines = (out / "pairs.jsonl").read_text().splitlines()
    assert len(lines) == len(pairs) == 2 + 2 + 1               # Place_A: 2 judged + 2 controls; Flat_place: 1
    assert sorted(stats.index) == [SID, SID_FLAT, SID_NO_OLD]
