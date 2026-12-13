"""Unit tests for ``scripts/iconic/places.py``: the iconic places to harvest and their Commons sources.

The module is configuration, so the tests check what the harvest relies on:

* ``Place`` defaults (no skip rule, old window to 1960, no notes, a fresh ``extra_scenes`` list per place);
* ``PLACES`` / ``BY_ID``: unique scene ids, every place reachable by id, the scene's own category listed first,
  at least one category and one search per place, valid depths, every search restricted to bitmaps, every regex
  compiling, and the old window (1960, 1973 for the Sydney Opera House);
* ``OLD_YEAR``: which year and decade subcategories it admits (1600 to 1990), alone and as an ``only`` rule in
  ``sources._skip_reason``.

Runs in the project's environment (``.venv``); ``scripts/iconic`` is put on the import path because the module
imports its sibling ``sources`` module by name. No network.
"""
from __future__ import annotations

import re
import sys

import pytest

from tests.helpers import REPO, load_script

ICONIC = str(REPO / "scripts" / "iconic")
if ICONIC not in sys.path:
    sys.path.insert(0, ICONIC)

places = load_script("iconic/places")
import sources  # noqa: E402  (the sibling module places.py itself imports)


def tiny_place(**kwargs):
    return places.Place(1, "Some_Scene", "Some scene", categories=[], searches=[], **kwargs)


# --- Place --------------------------------------------------------------------------------------------------------
def test_place_defaults_to_no_skip_rule_an_old_window_to_1960_and_no_notes():
    place = tiny_place()
    assert (place.skip, place.main_until, place.notes, place.extra_scenes) == (None, 1960, "", [])


def test_each_place_gets_its_own_extra_scenes_list():
    assert tiny_place().extra_scenes is not tiny_place().extra_scenes


# --- PLACES and BY_ID ---------------------------------------------------------------------------------------------
def test_scene_ids_are_unique():
    ids = [p.scene_id for p in places.PLACES]
    assert len(ids) == len(set(ids))


def test_by_id_finds_every_place_by_its_scene_id():
    assert places.BY_ID == {p.scene_id: p for p in places.PLACES}
    assert places.BY_ID[537].label == "Stari Most"


@pytest.mark.parametrize("place", places.PLACES, ids=lambda p: p.label)
def test_the_first_category_of_a_place_is_its_megascenes_scene(place):
    assert place.categories[0].name == place.scene.replace("_", " ")


@pytest.mark.parametrize("place", places.PLACES, ids=lambda p: p.label)
def test_every_place_has_category_sources_and_searches(place):
    assert place.categories and place.searches
    assert all(isinstance(c, sources.CategorySource) for c in place.categories)
    assert all(isinstance(s, sources.SearchSource) for s in place.searches)


@pytest.mark.parametrize("place", places.PLACES, ids=lambda p: p.label)
def test_every_category_depth_is_a_small_non_negative_number(place):
    assert all(0 <= c.depth <= 3 for c in place.categories)


@pytest.mark.parametrize("place", places.PLACES, ids=lambda p: p.label)
def test_every_search_is_restricted_to_bitmap_files(place):
    assert all(s.query.endswith(places.BITMAP) for s in place.searches)


@pytest.mark.parametrize("place", places.PLACES, ids=lambda p: p.label)
def test_every_category_and_search_says_why_it_is_harvested(place):
    assert all(c.reason for c in place.categories) and all(s.reason for s in place.searches)


@pytest.mark.parametrize("place", places.PLACES, ids=lambda p: p.label)
def test_every_skip_and_only_rule_compiles(place):
    rules = [place.skip] + [c.skip for c in place.categories] + [c.only for c in place.categories]
    for rule in filter(None, rules):
        re.compile(rule, re.I)


def test_the_old_window_ends_in_1960_except_for_the_sydney_opera_houses_construction_years():
    windows = {p.label: p.main_until for p in places.PLACES}
    assert windows.pop("Sydney Opera House") == 1973
    assert set(windows.values()) == {1960}


def test_the_bitmap_filter_is_a_cirrussearch_filetype_clause():
    assert places.BITMAP == " filetype:bitmap"


# --- OLD_YEAR -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["Stari Most in the 1930s", "Bennelong Point in the 1820s", "Mostar in 1600",
                                  "Coventry in 1899", "Sydney Opera House in 1966", "Piccadilly Circus in 1989",
                                  "Sydney Opera House in 1990"])
def test_old_year_admits_years_and_decades_from_1600_to_1990(name):
    assert re.search(places.OLD_YEAR, name)


@pytest.mark.parametrize("name", ["Sydney Opera House in 1991", "Stari Most in 2004", "Sydney Opera House in the "
                                  "1990s", "Mostar in the 1500s", "Hiroshima by decade", "Stari Most by year"])
def test_old_year_rejects_later_and_earlier_years_and_undated_names(name):
    assert not re.search(places.OLD_YEAR, name)


def test_old_year_as_an_only_rule_follows_old_subcategories_and_skips_recent_ones():
    only = re.compile(places.OLD_YEAR, re.I)
    assert sources._skip_reason("Stari Most in 1912", None, None, only) == ""
    assert sources._skip_reason("Stari Most in 2010", None, None, only) == "not in 'only'"


def test_a_place_skip_rule_keeps_its_subcategories_out_of_the_walk():
    sydney = places.BY_ID[102311]
    assert sources._skip_reason("Sydney Opera House at night", re.compile(sydney.skip, re.I), None, None) \
        == "place: at night"
