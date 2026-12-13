"""Unit tests for ``scripts/vet/rank_places.py`` (ranking vetted places by visible historical change).

``main`` is the whole script; each test runs it on a small hand-built candidates folder (``judged.jsonl``,
``scene_stats.csv``, ``shortlist.csv``) and checks one rule of ``ranking.csv``: which judged pairs count (same
place, some overlap, a rating), missing change flags read as false, the per-place mean rating and flag shares,
the control rating subtracted from it (none -> 0), the score (change x min(1, old photos matched at 0.6 / 20)),
places without judged pairs, the sort order, the example phrases, the shortlist columns joined in, and rounding.

Pure pandas on temporary files; runs in the project environment (``.venv``).
"""
from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

from tests.helpers import load_script

rank_places = load_script("vet/rank_places")

FLAGS = dict.fromkeys(rank_places.FLAGS, False)


def _pair(scene_id, rating, control=False, same_place=True, overlap="large", changes=None, a_year=1900, **flags):
    row = {"id": f"{scene_id}|{len(flags)}|{rating}|{control}", "scene_id": scene_id, "a_year": a_year,
           "control": control, "same_place": same_place, "overlap": overlap, "rating": rating,
           "changes": changes if changes is not None else [], **FLAGS, **flags}
    return row


SHORTLIST_COLUMNS = ["heldout", "qid", "inception", "dissolved", "events", "classes", "shared_with_training"]


def _rank(tmp_path, monkeypatch, judged, stats):
    """Write the candidates folder, run ``main`` and return ``ranking.csv`` indexed by scene id."""
    (tmp_path / "judged.jsonl").write_text("".join(json.dumps(r) + "\n" for r in judged) + "\n")
    pd.DataFrame(stats, columns=["scene_id", "scene", "old_photos", "old_matched_06"]).to_csv(
        tmp_path / "scene_stats.csv", index=False)
    short = pd.DataFrame({"scene_id": [s[0] for s in stats], "heldout": False, "qid": "Q1", "inception": 1200,
                          "dissolved": None, "events": "fire", "classes": "church", "shared_with_training": 0.0,
                          "place": "dropped"})
    short.to_csv(tmp_path / "shortlist.csv", index=False)
    monkeypatch.setattr(sys, "argv", ["rank_places.py", str(tmp_path)])
    rank_places.main()
    return pd.read_csv(tmp_path / "ranking.csv").set_index("scene_id")


def test_only_same_place_pairs_with_some_overlap_and_a_rating_count(tmp_path, monkeypatch):
    judged = [_pair(1, 3), _pair(1, 1, same_place=False), _pair(1, 1, overlap="none"), _pair(1, None),
              _pair(1, 1, overlap="small")]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20)])
    assert t.loc[1, "pairs"] == 2
    assert t.loc[1, "rating"] == pytest.approx(2.0)


def test_mean_rating_and_flag_shares_are_per_place(tmp_path, monkeypatch):
    judged = [_pair(1, 3, built_or_demolished=True), _pair(1, 1), _pair(2, 2, traffic=True), _pair(2, 2)]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20), (2, "B", 30, 20)])
    assert t.loc[1, "rating"] == pytest.approx(2.0) and t.loc[1, "built_or_demolished"] == pytest.approx(0.5)
    assert t.loc[2, "traffic"] == pytest.approx(0.5) and t.loc[2, "built_or_demolished"] == pytest.approx(0.0)


def test_a_missing_change_flag_counts_as_false(tmp_path, monkeypatch):
    with_flag, without = _pair(1, 2, altered=True), _pair(1, 2)
    del without["altered"]
    t = _rank(tmp_path, monkeypatch, [with_flag, without], [(1, "A", 30, 20)])
    assert t.loc[1, "altered"] == pytest.approx(0.5)


def test_change_is_the_rating_minus_the_control_rating(tmp_path, monkeypatch):
    judged = [_pair(1, 3), _pair(1, 2), _pair(1, 1, control=True), _pair(1, 0, control=True)]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20)])
    assert (t.loc[1, "pairs"], t.loc[1, "control_pairs"]) == (2, 2)
    assert t.loc[1, "control_rating"] == pytest.approx(0.5)
    assert t.loc[1, "change"] == pytest.approx(2.0)


def test_a_place_without_control_pairs_has_its_full_rating_as_change(tmp_path, monkeypatch):
    t = _rank(tmp_path, monkeypatch, [_pair(1, 2)], [(1, "A", 30, 20)])
    assert pd.isna(t.loc[1, "control_rating"])
    assert t.loc[1, "change"] == pytest.approx(2.0)


def test_score_scales_change_by_matched_old_photos_up_to_twenty(tmp_path, monkeypatch):
    judged = [_pair(1, 2), _pair(2, 2), _pair(3, 2)]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 50, 5), (2, "B", 50, 20), (3, "C", 50, 40)])
    assert t.score.to_dict() == {1: pytest.approx(0.5), 2: pytest.approx(2.0), 3: pytest.approx(2.0)}


def test_a_place_without_judged_pairs_is_kept_with_score_zero(tmp_path, monkeypatch):
    t = _rank(tmp_path, monkeypatch, [_pair(1, 2)], [(1, "A", 30, 20), (2, "B", 30, 20)])
    assert t.loc[2, "score"] == 0 and pd.isna(t.loc[2, "pairs"])


def test_ranking_is_sorted_by_score_highest_first(tmp_path, monkeypatch):
    judged = [_pair(1, 1), _pair(2, 3), _pair(3, 2)]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20), (2, "B", 30, 20), (3, "C", 30, 20)])
    assert t.index.tolist() == [2, 3, 1]


def test_a_place_whose_controls_change_more_than_its_old_photos_scores_below_zero(tmp_path, monkeypatch):
    judged = [_pair(1, 1), _pair(1, 3, control=True), _pair(2, 0)]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20), (2, "B", 30, 20)])
    assert t.loc[1, "score"] == pytest.approx(-2.0)
    assert t.index.tolist() == [2, 1]


def test_oldest_is_the_earliest_year_of_the_judged_old_photos(tmp_path, monkeypatch):
    judged = [_pair(1, 2, a_year=1910), _pair(1, 2, a_year=1875), _pair(1, 2, control=True, a_year=1800)]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20)])
    assert t.loc[1, "oldest"] == 1875


def test_example_lists_the_first_phrase_of_each_pair_once_sorted_at_most_four(tmp_path, monkeypatch):
    phrases = [["tram added", "x"], ["new spire"], ["tram added"], ["e"], ["d"], ["c"], []]
    judged = [_pair(1, 2, changes=p) for p in phrases]
    judged.append(_pair(1, 2, changes="not a list"))
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20)])
    assert t.loc[1, "example"] == "c; d; e; new spire"


def test_shortlist_columns_are_joined_and_its_other_columns_are_not(tmp_path, monkeypatch):
    t = _rank(tmp_path, monkeypatch, [_pair(1, 2)], [(1, "A", 30, 20)])
    assert set(SHORTLIST_COLUMNS) <= set(t.columns)
    assert "place" not in t.columns
    assert (t.loc[1, "qid"], t.loc[1, "events"]) == ("Q1", "fire")


def test_ranking_values_are_rounded_to_three_decimals(tmp_path, monkeypatch):
    judged = [_pair(1, 1), _pair(1, 1), _pair(1, 2)]
    t = _rank(tmp_path, monkeypatch, judged, [(1, "A", 30, 20)])
    assert t.loc[1, "rating"] == 1.333
