"""Unit tests for ``scripts/iconic/sources.py``: where a place's Commons files come from.

Covered, with a fake Commons client (no network):

* ``GLOBAL_SKIP`` and ``_skip_reason``: which subcategories are never followed, and why (global, place, source
  and ``only`` rules, in that order);
* ``walk_category``: breadth-first walk to the source's depth, the labels and categories recorded per file, the
  walk log (harvested and skipped categories), cycles, and the listing cache shared between sources;
* ``run_search``: search hits, their label, the limit passed on, and the log entry;
* ``collect``: every category source, then every search, with the place's skip rule and a reusable listing cache;
* ``Collected.save`` / ``Collected.load``: the JSON cache round trip;
* the two source dataclasses' defaults.

Runs in the project's environment (``.venv``); ``scripts/iconic`` is put on the import path because the script
imports its sibling ``commons`` module by name.
"""
from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections import defaultdict

import pytest

from tests.helpers import REPO, load_script

ICONIC = str(REPO / "scripts" / "iconic")
if ICONIC not in sys.path:
    sys.path.insert(0, ICONIC)

sources = load_script("iconic/sources")


class FakeCommons:
    """Category listings from a dict (``name -> (subcategories, files)``), search hits per query; counts calls."""

    def __init__(self, tree: dict[str, tuple[list[str], list[str]]] | None = None,
                 hits: dict[str, list[str]] | None = None):
        self.tree = tree or {}
        self.hits = hits or {}
        self.listed: list[str] = []
        self.searches: list[tuple[str, int]] = []

    def subcats_and_files(self, name):
        self.listed.append(name)
        return self.tree.get(name, ([], []))

    def search_files(self, query, limit):
        self.searches.append((query, limit))
        return list(self.hits.get(query, []))


def walk(api, source, place_skip=None, listings=None):
    out = sources.Collected()
    sources.walk_category(api, source, place_skip, out, {} if listings is None else listings)
    return out


# --- skip rules ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["Interiors of Notre-Dame", "Maps of Paris", "Notre-Dame in art", "Paintings of X",
                                  "Wiki Loves Monuments 2015", "Stained glass windows of X", "Signs in Mostar",
                                  "Quality images of X", "Photographs taken with Nikon D90"])
def test_global_skip_matches_subcategories_that_are_not_exterior_photos(name):
    assert sources.GLOBAL_SKIP.search(name)


@pytest.mark.parametrize("name", ["History of Bennelong Point", "Stari Most in the 1930s", "Signal box at X",
                                  "Mapping the city", "Sydney Opera House by year"])
def test_global_skip_leaves_ordinary_place_subcategories_alone(name):
    assert not sources.GLOBAL_SKIP.search(name)


def test_skip_reason_is_empty_for_a_subcategory_that_is_followed():
    assert sources._skip_reason("Stari Most in the 1930s", None, None, None) == ""


def test_skip_reason_names_the_global_rule_and_the_matched_text():
    assert sources._skip_reason("Maps of Mostar", None, None, None) == "global: Maps"


def test_skip_reason_names_the_place_rule():
    place = re.compile(r"at night", re.I)
    assert sources._skip_reason("Sydney Opera House at night", place, None, None) == "place: at night"


def test_skip_reason_names_the_source_rule():
    extra = re.compile(r"demonstration", re.I)
    assert sources._skip_reason("Demonstrations at Potsdamer Platz", None, extra, None) == "source: Demonstration"


def test_skip_reason_checks_the_global_rule_before_the_place_and_source_rules():
    anything = re.compile(r".", re.I)
    assert sources._skip_reason("Maps of X", anything, anything, None).startswith("global:")


def test_skip_reason_checks_the_place_rule_before_the_source_rule():
    anything = re.compile(r".", re.I)
    assert sources._skip_reason("X", anything, anything, None).startswith("place:")


def test_skip_reason_rejects_a_subcategory_that_misses_the_only_rule():
    only = re.compile(r"19\d\d", re.I)
    assert sources._skip_reason("Stari Most in 2010", None, None, only) == "not in 'only'"
    assert sources._skip_reason("Stari Most in 1912", None, None, only) == ""


def test_skip_reason_applies_skip_rules_even_to_subcategories_that_pass_only():
    only = re.compile(r"19\d\d", re.I)
    assert sources._skip_reason("Maps of Mostar in 1912", None, None, only).startswith("global:")


# --- walk_category ------------------------------------------------------------------------------------------------
TREE = {
    "Bridge": (["Bridge in 1912", "Maps of Bridge", "Bridge at night"], ["File:A.jpg", "File:B.jpg"]),
    "Bridge in 1912": (["Bridge in 1912 (detail)"], ["File:B.jpg", "File:C.jpg"]),
    "Bridge at night": ([], ["File:N.jpg"]),
    "Bridge in 1912 (detail)": ([], ["File:D.jpg"]),
}


def test_walk_at_depth_zero_takes_only_the_categorys_own_files():
    api = FakeCommons(TREE)
    out = walk(api, sources.CategorySource("Bridge", depth=0))
    assert sorted(out.found) == ["File:A.jpg", "File:B.jpg"]
    assert api.listed == ["Bridge"]


def test_walk_at_depth_zero_does_not_log_its_subcategories():
    out = walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=0))
    assert [entry["category"] for entry in out.log] == ["Bridge"]


def test_walk_follows_subcategories_down_to_the_source_depth_and_no_further():
    api = FakeCommons(TREE)
    out = walk(api, sources.CategorySource("Bridge", depth=1))
    assert "File:C.jpg" in out.found and "File:N.jpg" in out.found
    assert "File:D.jpg" not in out.found                      # two levels down
    assert "Bridge in 1912 (detail)" not in api.listed


def test_walk_labels_every_file_with_its_category_source():
    out = walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=1))
    assert all(labels == ["category:Bridge"] for labels in out.found.values())


def test_walk_records_each_category_a_file_was_found_in_once():
    out = walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=1))
    assert out.found_in["File:B.jpg"] == ["Bridge", "Bridge in 1912"]
    assert out.found_in["File:A.jpg"] == ["Bridge"]


def test_walk_logs_harvested_categories_with_depth_parent_and_counts():
    out = walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=1))
    entry = next(e for e in out.log if e["category"] == "Bridge in 1912")
    assert entry == {"source": "category:Bridge", "category": "Bridge in 1912", "depth": 1, "parent": "Bridge",
                     "files": 2, "subcats": 1, "status": "harvested", "listed_before": False}


def test_walk_logs_skipped_subcategories_with_the_reason_and_does_not_list_them():
    api = FakeCommons({"Bridge": (["Maps of Bridge"], [])})
    out = walk(api, sources.CategorySource("Bridge", depth=1))
    skipped = [e for e in out.log if e["status"].startswith("skipped")]
    assert skipped == [{"source": "category:Bridge", "category": "Maps of Bridge", "depth": 1, "parent": "Bridge",
                        "files": None, "subcats": None, "status": "skipped (global: Maps)"}]
    assert api.listed == ["Bridge"]


def test_walk_skips_subcategories_matching_the_place_rule():
    out = walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=1), place_skip=re.compile("at night", re.I))
    assert "File:N.jpg" not in out.found


def test_walk_skips_subcategories_matching_the_sources_own_rule():
    out = walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=1, skip="AT NIGHT"))
    assert "File:N.jpg" not in out.found
    assert any(e["status"] == "skipped (source: at night)" for e in out.log)


def test_walk_follows_only_subcategories_matching_the_sources_only_rule():
    out = walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=2, only=r"1912"))
    assert {"File:C.jpg", "File:D.jpg"} <= set(out.found)
    assert "File:N.jpg" not in out.found


def test_walk_visits_a_category_reached_twice_only_once():
    cyclic = {"A": (["B"], ["File:1.jpg"]), "B": (["A"], ["File:2.jpg"])}
    api = FakeCommons(cyclic)
    out = walk(api, sources.CategorySource("A", depth=5))
    assert api.listed == ["A", "B"]
    assert [e["category"] for e in out.log] == ["A", "B"]


def test_walk_reuses_cached_listings_and_marks_them_listed_before():
    api = FakeCommons(TREE)
    listings = {"Bridge": (["Bridge in 1912"], ["File:A.jpg"])}
    out = walk(api, sources.CategorySource("Bridge", depth=0), listings=listings)
    assert api.listed == []
    assert out.log[0]["listed_before"] is True
    assert list(out.found) == ["File:A.jpg"]


def test_walk_adds_new_listings_to_the_cache():
    listings: dict = {}
    walk(FakeCommons(TREE), sources.CategorySource("Bridge", depth=0), listings=listings)
    assert listings == {"Bridge": TREE["Bridge"]}


# --- run_search ---------------------------------------------------------------------------------------------------
def test_search_labels_its_hits_with_the_query():
    api = FakeCommons(hits={'"Stari Most"': ["File:A.jpg", "File:B.jpg"]})
    out = sources.Collected()
    sources.run_search(api, sources.SearchSource('"Stari Most"'), out)
    assert dict(out.found) == {"File:A.jpg": ['search:"Stari Most"'], "File:B.jpg": ['search:"Stari Most"']}


def test_search_passes_the_sources_limit_to_the_client():
    api = FakeCommons()
    sources.run_search(api, sources.SearchSource("q", limit=7), sources.Collected())
    assert api.searches == [("q", 7)]


def test_search_logs_the_number_of_hits():
    api = FakeCommons(hits={"q": ["File:A.jpg", "File:A.jpg"]})
    out = sources.Collected()
    sources.run_search(api, sources.SearchSource("q"), out)
    assert out.log == [{"source": "search:q", "category": "", "depth": None, "parent": "", "files": 2,
                        "subcats": None, "status": "searched"}]
    assert out.found["File:A.jpg"] == ["search:q"]         # a repeated hit is labelled once


def test_search_does_not_record_categories_for_its_hits():
    api = FakeCommons(hits={"q": ["File:A.jpg"]})
    out = sources.Collected()
    sources.run_search(api, sources.SearchSource("q"), out)
    assert dict(out.found_in) == {}


# --- collect ------------------------------------------------------------------------------------------------------
def test_collect_merges_the_labels_of_every_source_that_found_a_file():
    api = FakeCommons(TREE, hits={"q": ["File:A.jpg", "File:Z.jpg"]})
    out = sources.collect(api, [sources.CategorySource("Bridge", depth=0),
                                sources.CategorySource("Bridge in 1912", depth=0)], [sources.SearchSource("q")])
    assert out.found["File:A.jpg"] == ["category:Bridge", "search:q"]
    assert out.found["File:B.jpg"] == ["category:Bridge", "category:Bridge in 1912"]
    assert out.found["File:Z.jpg"] == ["search:q"]


def test_collect_runs_category_sources_before_searches():
    api = FakeCommons(TREE, hits={"q": []})
    out = sources.collect(api, [sources.CategorySource("Bridge", depth=0)], [sources.SearchSource("q")])
    assert [e["status"] for e in out.log] == ["harvested", "searched"]


def test_collect_applies_the_place_skip_rule_case_insensitively():
    out = sources.collect(FakeCommons(TREE), [sources.CategorySource("Bridge", depth=1)], [], place_skip="AT NIGHT")
    assert "File:N.jpg" not in out.found
    assert any(e["status"] == "skipped (place: at night)" for e in out.log)


def test_collect_lists_a_category_reached_by_two_sources_only_once():
    api = FakeCommons(TREE)
    sources.collect(api, [sources.CategorySource("Bridge", depth=1), sources.CategorySource("Bridge in 1912", 1)], [])
    assert api.listed.count("Bridge in 1912") == 1


def test_collect_walks_a_shared_category_as_deep_as_its_deepest_source_asks():
    api = FakeCommons(TREE)
    out = sources.collect(api, [sources.CategorySource("Bridge", depth=0),
                                sources.CategorySource("Bridge in 1912", depth=1)], [])
    assert "File:D.jpg" in out.found


def test_collect_updates_the_listings_it_is_given_in_place():
    listings: dict = {}
    sources.collect(FakeCommons(TREE), [sources.CategorySource("Bridge", depth=0)], [], listings=listings)
    assert "Bridge" in listings


def test_collect_with_no_sources_finds_nothing():
    out = sources.collect(FakeCommons(), [], [])
    assert dict(out.found) == {} and out.log == []


# --- Collected cache ----------------------------------------------------------------------------------------------
def test_collected_save_and_load_round_trip(tmp_path):
    out = sources.collect(FakeCommons(TREE, hits={"q": ["File:Ü.jpg"]}),
                          [sources.CategorySource("Bridge", depth=1)], [sources.SearchSource("q")])
    path = tmp_path / "walk.json"
    out.save(path)
    back = sources.Collected.load(path)
    assert back.found == out.found and back.found_in == out.found_in and back.log == out.log


def test_collected_load_gives_default_dicts_that_accept_new_titles(tmp_path):
    path = tmp_path / "walk.json"
    sources.Collected().save(path)
    back = sources.Collected.load(path)
    assert isinstance(back.found, defaultdict) and isinstance(back.found_in, defaultdict)
    back.found["File:new.jpg"].append("search:q")
    assert back.found["File:new.jpg"] == ["search:q"]


def test_collected_save_keeps_non_ascii_titles_readable(tmp_path):
    out = sources.Collected()
    out.found["File:原爆ドーム.jpg"].append("search:q")
    path = tmp_path / "walk.json"
    out.save(path)
    assert "原爆ドーム" in path.read_text()
    assert json.loads(path.read_text())["found"] == {"File:原爆ドーム.jpg": ["search:q"]}


# --- source dataclasses -------------------------------------------------------------------------------------------
def test_category_source_defaults_to_one_level_of_subcategories_and_no_rules():
    source = sources.CategorySource("X")
    assert (source.depth, source.reason, source.skip, source.only) == (1, "", None, None)


def test_search_source_defaults_to_five_thousand_hits():
    assert sources.SearchSource("q").limit == 5000


def test_sources_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        sources.CategorySource("X").depth = 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        sources.SearchSource("q").limit = 3
