"""Unit tests for ``scripts/iconic/harvest.py``, which harvests and dates every Commons file of an iconic place.

Covered: :func:`megascenes_rows` (index lookup by both Unicode forms, keys re-normalized, other files left out),
:func:`known_metadata` (census rows reused, the place's own scene preferred, scenes without a table skipped,
provenance columns), :func:`load_cached_pages` (missing cache, a cache cut short mid-write or holding a broken line is
trimmed to its complete pages and rewritten cleanly), :func:`fetch_pages` (only uncached titles fetched, 500 per
round, every page appended to the cache as it arrives, also when a later round fails), :func:`live_metadata`,
:func:`_as_list`, :func:`build_table` (known and live metadata merged, harvest provenance, MegaScenes membership flags,
bucket location, dating), :func:`write_notes`, :func:`harvest_place` (cached walk reused, ``--dry-run`` re-walks and
stops, listings kept when the walk fails) and ``main``'s place selection.

No network: the Commons client is a fake that serves pages from ``tests/fixtures/commons_pages.json``; the
MegaScenes index, categories and census tables are tiny files under ``tmp_path`` (``harvest.PATHS`` and
``harvest.OUT`` are pointed there). Runs in the project's environment (``.venv``).
"""
from __future__ import annotations

import copy
import gzip
import json
import sys
import unicodedata
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from tests.helpers import REPO, load_script

if str(REPO / "scripts" / "iconic") not in sys.path:      # harvest.py imports its siblings commons, places, sources
    sys.path.insert(0, str(REPO / "scripts" / "iconic"))
harvest = load_script("iconic/harvest")
import places  # noqa: E402  (the same modules harvest.py imported)
import sources  # noqa: E402

from timemachine.config import DataPaths  # noqa: E402
from timemachine.megascenes.index import file_key  # noqa: E402
from timemachine.megascenes.metadata import parse_page, records_to_frame  # noqa: E402

FIXTURE_PAGES = [item["page"] for item in json.loads((REPO / "tests" / "fixtures" / "commons_pages.json").read_text())]
PAGE_A, PAGE_B, PAGE_C = FIXTURE_PAGES[4], FIXTURE_PAGES[8], FIXTURE_PAGES[12]   # a 1930s photo, an 1880s photo, 2012
A, B, C = PAGE_A["title"], PAGE_B["title"], PAGE_C["title"]
SCENE_IDS = {"Stari_Most": 537, "Mostar_Bridge": 538, "Other_Scene": 900}


# ----------------------------------------------------------------------------------------------------------------
# Fixtures and fakes
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def paths(tmp_path, monkeypatch):
    """A data root under tmp_path with the MegaScenes categories file; PATHS and OUT point there."""
    data = DataPaths(root=tmp_path / "data")
    data.categories.parent.mkdir(parents=True)
    data.categories.write_text(json.dumps(SCENE_IDS))
    monkeypatch.setattr(harvest, "PATHS", data)
    monkeypatch.setattr(harvest, "OUT", data.root / "iconic")
    return data


def write_index(paths: DataPaths, rows: list[tuple[str, str, str]]) -> None:
    """``images_index.parquet`` rows of (scene, bucket image path, image name with spaces)."""
    pd.DataFrame(rows, columns=["cat", "image", "image_name"]).to_parquet(paths.images_index)


def write_census(paths: DataPaths, scene: str, pages: list[dict], subcats: list[list[str]]) -> None:
    """A census metadata table (``image_metadata/<id>.parquet``) for ``pages``, as MegaScenes harvesting writes it."""
    table = records_to_frame([parse_page(p) for p in pages])
    table.insert(0, "scene_id", SCENE_IDS[scene])
    table["subcats"] = subcats
    path = paths.image_metadata_table(SCENE_IDS[scene])
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)


def make_place(**overrides) -> places.Place:
    fields = dict(scene_id=537, scene="Stari_Most", label="Stari Most",
                  categories=[sources.CategorySource("Stari Most", 1, "the scene's own category"),
                              sources.CategorySource("Old Mostar", 0, "old views", only="19[0-5]")],
                  searches=[sources.SearchSource('"Stari Most"', "pages naming the bridge")],
                  skip=r"interior", notes="Destroyed 1993, rebuilt 2004.", extra_scenes=["Mostar_Bridge"])
    fields.update(overrides)
    return places.Place(**fields)


class FakeCommons:
    """Serves ``imageinfo`` from a dict of pages (title -> page), recording each request; may fail on a round."""

    def __init__(self, pages: dict[str, dict] | None = None, fail_on_call: int | None = None):
        self.pages = pages or {}
        self.fail_on_call = fail_on_call
        self.asked: list[list[str]] = []
        self.requests = 0

    def imageinfo(self, titles):
        titles = list(titles)
        self.asked.append(titles)
        if self.fail_on_call is not None and len(self.asked) == self.fail_on_call:
            raise RuntimeError("API down")
        return [copy.deepcopy(self.pages[t]) for t in titles if t in self.pages]


def fake_page(title: str, pageid: int = 1) -> dict:
    return {"pageid": pageid, "title": title, "imageinfo": [{"url": "u"}]}


def write_gzip_lines(path, lines: list[str], mode: str = "wt") -> None:
    with gzip.open(path, mode, encoding="utf-8") as f:
        f.writelines(line + "\n" for line in lines)


# ----------------------------------------------------------------------------------------------------------------
# megascenes_rows
# ----------------------------------------------------------------------------------------------------------------
def test_megascenes_rows_finds_files_by_their_name_with_spaces(paths):
    write_index(paths, [("Stari_Most", "commons/x/0/pictures/A b.jpg", "A b.jpg"),
                        ("Other_Scene", "commons/y/0/pictures/Other.jpg", "Other.jpg")])
    rows = harvest.megascenes_rows({"A_b.jpg"})
    assert rows.to_dict("records") == [{"cat": "Stari_Most", "image": "commons/x/0/pictures/A b.jpg",
                                        "file_key": "A_b.jpg"}]


def test_megascenes_rows_finds_names_stored_in_decomposed_unicode_and_returns_nfc_keys(paths):
    nfd = unicodedata.normalize("NFD", "Café Most.jpg")
    write_index(paths, [("Stari_Most", "commons/x/0/pictures/cafe.jpg", nfd)])
    key = unicodedata.normalize("NFC", "Café_Most.jpg")
    rows = harvest.megascenes_rows({key})
    assert rows.file_key.tolist() == [key]


def test_megascenes_rows_keeps_every_scene_holding_a_file(paths):
    write_index(paths, [("Stari_Most", "p1", "A.jpg"), ("Mostar_Bridge", "p2", "A.jpg")])
    assert sorted(harvest.megascenes_rows({"A.jpg"}).cat) == ["Mostar_Bridge", "Stari_Most"]


def test_megascenes_rows_is_empty_for_files_outside_megascenes(paths):
    write_index(paths, [("Stari_Most", "p1", "A.jpg")])
    rows = harvest.megascenes_rows({"Nowhere.jpg"})
    assert rows.empty and list(rows.columns) == ["cat", "image", "file_key"]


# ----------------------------------------------------------------------------------------------------------------
# known_metadata
# ----------------------------------------------------------------------------------------------------------------
def index_rows(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["cat", "image", "file_key"])


def test_known_metadata_reuses_census_rows_with_their_provenance(paths):
    write_census(paths, "Stari_Most", [PAGE_A], [["Sub"]])
    known = harvest.known_metadata(index_rows([("Stari_Most", "commons/a.jpg", file_key(A))]), make_place())
    assert known.file_key.tolist() == [file_key(A)]
    row = known.iloc[0]
    assert row.metadata_from == "megascenes:Stari_Most"
    assert row.bucket_scene_id == 537 and row.bucket_path == "commons/a.jpg"


def test_known_metadata_prefers_the_places_own_scene(paths):
    write_census(paths, "Stari_Most", [PAGE_A], [["Sub"]])
    write_census(paths, "Other_Scene", [PAGE_A], [["Sub"]])
    rows = index_rows([("Other_Scene", "commons/other.jpg", file_key(A)),
                       ("Stari_Most", "commons/own.jpg", file_key(A))])
    known = harvest.known_metadata(rows, make_place())
    assert len(known) == 1
    assert known.iloc[0].metadata_from == "megascenes:Stari_Most" and known.iloc[0].bucket_path == "commons/own.jpg"


def test_known_metadata_falls_back_to_another_scenes_table(paths):
    write_census(paths, "Other_Scene", [PAGE_B], [[]])
    known = harvest.known_metadata(index_rows([("Other_Scene", "commons/b.jpg", file_key(B))]), make_place())
    assert known.iloc[0].metadata_from == "megascenes:Other_Scene" and known.iloc[0].bucket_scene_id == 900


def test_known_metadata_only_returns_the_requested_files_of_a_table(paths):
    write_census(paths, "Stari_Most", [PAGE_A, PAGE_B], [[], []])
    known = harvest.known_metadata(index_rows([("Stari_Most", "commons/a.jpg", file_key(A))]), make_place())
    assert known.file_key.tolist() == [file_key(A)]


def test_known_metadata_skips_scenes_without_a_census_table_or_an_id(paths):
    rows = index_rows([("Mostar_Bridge", "p", file_key(A)), ("Unknown_Scene", "q", file_key(B))])
    known = harvest.known_metadata(rows, make_place())
    assert isinstance(known, pd.DataFrame) and known.empty


# ----------------------------------------------------------------------------------------------------------------
# load_cached_pages, fetch_pages
# ----------------------------------------------------------------------------------------------------------------
def test_load_cached_pages_of_a_missing_cache_is_empty(tmp_path):
    assert harvest.load_cached_pages(tmp_path / "raw_pages.jsonl.gz") == {}


def test_load_cached_pages_reads_every_page_by_title(tmp_path):
    cache = tmp_path / "raw_pages.jsonl.gz"
    write_gzip_lines(cache, [json.dumps(fake_page("File:A.jpg", 1)), json.dumps(fake_page("File:B.jpg", 2))])
    pages = harvest.load_cached_pages(cache)
    assert list(pages) == ["File:A.jpg", "File:B.jpg"] and pages["File:B.jpg"]["pageid"] == 2


def test_load_cached_pages_keeps_the_complete_pages_of_a_cache_cut_short(tmp_path, capsys):
    cache = tmp_path / "raw_pages.jsonl.gz"
    write_gzip_lines(cache, [json.dumps(fake_page("File:A.jpg", 1)), json.dumps(fake_page("File:B.jpg", 2))])
    whole = cache.stat().st_size
    write_gzip_lines(cache, [json.dumps(fake_page(f"File:C{i}.jpg", 3 + i)) for i in range(50)], mode="at")
    cache.write_bytes(cache.read_bytes()[:whole + 30])        # the second gzip member is cut mid-write
    pages = harvest.load_cached_pages(cache)
    assert list(pages) == ["File:A.jpg", "File:B.jpg"]
    assert "was truncated; kept 2 pages" in capsys.readouterr().out


def test_load_cached_pages_rewrites_a_truncated_cache_as_a_valid_file(tmp_path):
    cache = tmp_path / "raw_pages.jsonl.gz"
    write_gzip_lines(cache, [json.dumps(fake_page("File:Ünïcode.jpg", 1))])
    whole = cache.stat().st_size
    write_gzip_lines(cache, [json.dumps(fake_page("File:B.jpg", 2))] * 20, mode="at")
    cache.write_bytes(cache.read_bytes()[:whole + 20])
    harvest.load_cached_pages(cache)
    with gzip.open(cache, "rt", encoding="utf-8") as f:
        assert [json.loads(line)["title"] for line in f] == ["File:Ünïcode.jpg"]
    assert not (tmp_path / "raw_pages.jsonl.gz.tmp").exists()


def test_load_cached_pages_stops_at_a_broken_line(tmp_path, capsys):
    cache = tmp_path / "raw_pages.jsonl.gz"
    write_gzip_lines(cache, [json.dumps(fake_page("File:A.jpg")), '{"title": "File:B.j', json.dumps(fake_page("File:C.jpg"))])
    assert list(harvest.load_cached_pages(cache)) == ["File:A.jpg"]
    assert "truncated" in capsys.readouterr().out


def test_load_cached_pages_leaves_a_sound_cache_untouched(tmp_path, capsys):
    cache = tmp_path / "raw_pages.jsonl.gz"
    write_gzip_lines(cache, [json.dumps(fake_page("File:A.jpg"))])
    before = cache.read_bytes()
    harvest.load_cached_pages(cache)
    assert cache.read_bytes() == before and capsys.readouterr().out == ""


def test_fetch_pages_fetches_only_titles_not_cached_and_appends_them(tmp_path):
    cache = tmp_path / "raw_pages.jsonl.gz"
    write_gzip_lines(cache, [json.dumps(fake_page("File:A.jpg", 1))])
    api = FakeCommons({t: fake_page(t, i) for i, t in enumerate(["File:B.jpg", "File:C.jpg"], 2)})
    pages = harvest.fetch_pages(api, ["File:A.jpg", "File:B.jpg", "File:C.jpg", "File:Gone.jpg"], cache)
    assert api.asked == [["File:B.jpg", "File:C.jpg", "File:Gone.jpg"]]
    assert sorted(pages) == ["File:A.jpg", "File:B.jpg", "File:C.jpg"]
    assert sorted(harvest.load_cached_pages(cache)) == ["File:A.jpg", "File:B.jpg", "File:C.jpg"]


def test_fetch_pages_asks_for_at_most_500_titles_per_round(tmp_path):
    titles = [f"File:{i}.jpg" for i in range(1201)]
    api = FakeCommons()
    harvest.fetch_pages(api, titles, tmp_path / "raw_pages.jsonl.gz")
    assert [len(t) for t in api.asked] == [500, 500, 201]


def test_fetch_pages_makes_no_request_when_everything_is_cached(tmp_path):
    cache = tmp_path / "raw_pages.jsonl.gz"
    write_gzip_lines(cache, [json.dumps(fake_page("File:A.jpg"))])
    api = FakeCommons()
    assert list(harvest.fetch_pages(api, ["File:A.jpg"], cache)) == ["File:A.jpg"]
    assert api.asked == []


def test_fetch_pages_keeps_the_pages_of_earlier_rounds_when_a_later_round_fails(tmp_path):
    cache = tmp_path / "raw_pages.jsonl.gz"
    titles = [f"File:{i}.jpg" for i in range(600)]
    api = FakeCommons({t: fake_page(t, i + 1) for i, t in enumerate(titles)}, fail_on_call=2)
    with pytest.raises(RuntimeError):
        harvest.fetch_pages(api, titles, cache)
    assert len(harvest.load_cached_pages(cache)) == 500


# ----------------------------------------------------------------------------------------------------------------
# live_metadata, _as_list
# ----------------------------------------------------------------------------------------------------------------
def test_live_metadata_parses_pages_and_keeps_mime_and_urls():
    page = copy.deepcopy(PAGE_A)
    page["imageinfo"][0].update(mime="image/jpeg", thumburl="https://t/960px.jpg", descriptionurl="https://d")
    meta = harvest.live_metadata([page, copy.deepcopy(PAGE_B)])
    assert meta.file_key.tolist() == [file_key(A), file_key(B)]
    assert meta.metadata_from.tolist() == ["commons_api", "commons_api"]
    assert meta.mime.tolist() == ["image/jpeg", ""]
    assert meta.thumb_url.tolist() == ["https://t/960px.jpg", ""]
    assert meta.description_url.tolist() == ["https://d", ""]


@pytest.mark.parametrize("value, expected", [
    (None, []), (float("nan"), []), (["a", "b"], ["a", "b"]), (("a",), ["a"]), (np.array(["x", "y"]), ["x", "y"]),
    ([], []),
])
def test_as_list_makes_lists_of_list_cells_and_empty_lists_of_missing_ones(value, expected):
    assert list(harvest._as_list(value)) == expected


# ----------------------------------------------------------------------------------------------------------------
# build_table
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def built(paths, tmp_path):
    """build_table on three files: A known from the place's census table (also in an extra scene), B found only by
    search and in no scene, C in another scene without a census table (its metadata is fetched live)."""
    name = lambda title: title.removeprefix("File:")          # noqa: E731
    write_index(paths, [("Stari_Most", "commons/sm/a.jpg", name(A)), ("Mostar_Bridge", "commons/mb/a.jpg", name(A)),
                        ("Other_Scene", "commons/os/c.jpg", name(C))])
    write_census(paths, "Stari_Most", [PAGE_A], [["Stari_Most_in_the_1930s"]])
    got = sources.Collected()
    got.found.update({A: ["category:Stari Most"], B: ['search:"Stari Most"'],
                      C: ["category:Old Mostar", 'search:"Stari Most"']})
    got.found_in.update({A: ["Stari Most"], C: ["Old Mostar"]})
    api = FakeCommons({B: PAGE_B, C: PAGE_C})
    folder = tmp_path / "out"
    folder.mkdir()
    table = harvest.build_table(api, make_place(), got, folder)
    return table.set_index("file_key", drop=False), api, folder


def test_build_table_has_one_row_per_harvested_file_with_the_place_id_first(built):
    table, _, _ = built
    assert sorted(table.file_key) == sorted(file_key(t) for t in (A, B, C))
    assert table.columns[0] == "scene_id" and (table.scene_id == 537).all()


def test_build_table_fetches_live_only_the_files_without_census_metadata(built):
    table, api, folder = built
    assert api.asked == [[B, C]]
    assert table.loc[file_key(A), "metadata_from"] == "megascenes:Stari_Most"
    assert table.loc[file_key(B), "metadata_from"] == "commons_api"
    assert (folder / "raw_pages.jsonl.gz").exists()


def test_build_table_guesses_the_mime_of_census_files_from_their_extension(built):
    table, _, _ = built
    assert table.loc[file_key(A), "mime"] == "image/jpeg" and table.loc[file_key(A), "thumb_url"] == ""


def test_build_table_records_where_and_how_each_file_was_found(built):
    table, _, _ = built
    assert table.loc[file_key(C), "found_in"] == ["Old Mostar"]
    assert table.loc[file_key(C), "sources"] == ['category:Old Mostar', 'search:"Stari Most"']
    assert table.loc[file_key(B), "found_in"] == []
    assert table.found_by_search_only.to_dict() == {file_key(A): False, file_key(B): True, file_key(C): False}


def test_build_table_merges_megascenes_subcategories_with_the_harvested_categories(built):
    table, _, _ = built
    assert list(table.loc[file_key(A), "subcats"]) == ["Stari Most", "Stari Most in the 1930s"]
    assert list(table.loc[file_key(C), "subcats"]) == ["Old Mostar"]


def test_build_table_flags_membership_of_the_place_extra_and_other_scenes(built):
    table, _, _ = built
    flags = table[["in_megascenes", "in_extra_scenes", "in_other_megascenes"]].astype(bool)
    assert flags.loc[file_key(A)].tolist() == [True, True, True]
    assert flags.loc[file_key(B)].tolist() == [False, False, False]
    assert flags.loc[file_key(C)].tolist() == [False, False, True]
    assert table.loc[file_key(A), "megascenes_scenes"] == ["Mostar_Bridge", "Stari_Most"]


def test_build_table_locates_each_file_in_the_megascenes_bucket(built):
    table, _, _ = built
    assert table.loc[file_key(A), "bucket_path"] == "commons/sm/a.jpg"
    assert table.loc[file_key(A), "bucket_scene_id"] == 537
    assert table.loc[file_key(C), "bucket_path"] == "commons/os/c.jpg"
    assert table.loc[file_key(C), "bucket_scene_id"] == 900
    assert pd.isna(table.loc[file_key(B), "bucket_path"]) and pd.isna(table.loc[file_key(B), "bucket_scene_id"])
    assert str(table.bucket_scene_id.dtype) == "Int64"


def test_build_table_puts_the_bucket_location_in_the_last_two_columns(built):
    table, _, _ = built
    assert list(table.columns[-2:]) == ["bucket_path", "bucket_scene_id"]


def test_build_table_dates_every_file_and_keeps_the_pages_own_date_source(built):
    table, _, _ = built
    assert {"date_lo", "date_hi", "date_mid", "medium", "page_date_source"} <= set(table.columns)
    assert table.loc[file_key(C), "date_mid"] > 2000
    assert table.loc[file_key(B), "date_mid"] < 1900


def test_build_table_fetches_everything_live_when_no_file_is_in_megascenes(paths, tmp_path):
    write_index(paths, [("Other_Scene", "p", "Unrelated.jpg")])
    got = sources.Collected()
    got.found.update({A: ["category:Stari Most"], B: ["category:Stari Most"]})
    api = FakeCommons({A: PAGE_A, B: PAGE_B})
    table = harvest.build_table(api, make_place(), got, tmp_path)
    assert (table.metadata_from == "commons_api").all()
    assert table.bucket_scene_id.isna().all() and not table.in_megascenes.any()


# ----------------------------------------------------------------------------------------------------------------
# write_notes
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def notes(tmp_path):
    place = make_place()
    walk = pd.DataFrame([
        {"source": "category:Stari Most", "category": "Stari Most", "status": "harvested"},
        {"source": "category:Stari Most", "category": "Old bridge", "status": "harvested"},
        {"source": "category:Stari Most", "category": "Interiors", "status": "skipped (global: Interiors)"},
        {"source": "category:Old Mostar", "category": "Old Mostar", "status": "harvested"},
        {"source": 'search:"Stari Most"', "category": "", "status": "searched"},
    ])
    files = pd.DataFrame({
        "sources": [["category:Stari Most"], ["category:Stari Most", 'search:"Stari Most"'], ['search:"Stari Most"']],
        "in_megascenes": [True, False, False],
        "metadata_from": ["megascenes:Stari_Most", "commons_api", "commons_api"],
    })
    path = tmp_path / "notes.md"
    harvest.write_notes(place, walk, files, path)
    return path.read_text().splitlines()


def test_write_notes_starts_with_the_place_and_its_notes(notes):
    assert notes[0] == "# Stari Most (MegaScenes scene Stari_Most, id 537)"
    assert notes[2] == "Destroyed 1993, rebuilt 2004."


def test_write_notes_lists_each_category_source_with_its_counts(notes):
    assert ("- **Stari Most**: the scene's own category (follows 1 level(s) of subcategories). "
            "2 categories visited, 2 files.") in notes
    assert ("- **Old Mostar**: old views (own files only, only subcategories matching `19[0-5]`). "
            "1 categories visited, 0 files.") in notes


def test_write_notes_lists_each_search_with_its_file_count(notes):
    assert '- `"Stari Most"`: pages naming the bridge. 2 files.' in notes


def test_write_notes_counts_skipped_subcategories_and_names_the_place_skip_pattern(notes):
    assert any(line.startswith("1 subcategories were skipped") for line in notes)
    assert "Place-specific skip pattern: `interior`." in notes


def test_write_notes_ends_with_the_metadata_totals(notes):
    assert notes[-1] == ("3 files in all, 1 of them already in the MegaScenes scene; metadata reused from "
                         "MegaScenes for 1 files, fetched live for 2.")


def test_write_notes_has_no_skip_line_for_a_place_without_a_skip_pattern(tmp_path):
    walk = pd.DataFrame({"source": [], "category": [], "status": pd.Series([], dtype=str)})
    files = pd.DataFrame({"sources": [], "in_megascenes": [], "metadata_from": pd.Series([], dtype=str)})
    harvest.write_notes(make_place(skip=None, categories=[], searches=[]), walk, files, tmp_path / "notes.md")
    text = (tmp_path / "notes.md").read_text()
    assert "Place-specific skip pattern" not in text and "0 files in all" in text


# ----------------------------------------------------------------------------------------------------------------
# harvest_place
# ----------------------------------------------------------------------------------------------------------------
LOG = [{"source": "category:Stari Most", "category": "Stari Most", "depth": 0, "parent": "", "files": 1,
        "subcats": 1, "status": "harvested"},
       {"source": "category:Stari Most", "category": "Interiors", "depth": 1, "parent": "Stari Most",
        "files": None, "subcats": None, "status": "skipped (global: Interiors)"}]


@pytest.fixture
def pipeline(paths, monkeypatch):
    """Fake collect / build_table / write_notes, recording their calls."""
    calls = {"collect": [], "build": [], "notes": []}

    def collect(api, categories, searches, skip, listings):
        calls["collect"].append((categories, searches, skip, dict(listings)))
        listings["Stari Most"] = [[], [A]]
        out = sources.Collected()
        out.found[A].append("category:Stari Most")
        out.log.extend(LOG)
        return out

    def build_table(api, place, got, folder):
        calls["build"].append(sorted(got.found))
        return pd.DataFrame({"file_key": [file_key(A)], "in_megascenes": [True]})

    monkeypatch.setattr(harvest, "collect", collect)
    monkeypatch.setattr(harvest, "build_table", build_table)
    monkeypatch.setattr(harvest, "write_notes", lambda place, walk, files, path: calls["notes"].append(path))
    return calls


def test_harvest_place_walks_and_writes_every_output(pipeline, paths):
    place = make_place()
    harvest.harvest_place(FakeCommons(), place)
    folder = harvest.OUT / "537"
    assert pipeline["collect"] == [(place.categories, place.searches, place.skip, {})]
    assert sources.Collected.load(folder / "collected.json").found == {A: ["category:Stari Most"]}
    assert json.loads((folder / "listings.json").read_text()) == {"Stari Most": [[], [A]]}
    assert pd.read_csv(folder / "walk.csv").status.tolist() == ["harvested", "skipped (global: Interiors)"]
    assert pd.read_parquet(folder / "files.parquet").file_key.tolist() == [file_key(A)]
    assert pipeline["notes"] == [folder / "notes.md"]


def test_harvest_place_reuses_a_cached_walk(pipeline, paths):
    folder = harvest.OUT / "537"
    folder.mkdir(parents=True)
    cached = sources.Collected(found=defaultdict(list, {B: ["search:x"]}), log=LOG)
    cached.save(folder / "collected.json")
    harvest.harvest_place(FakeCommons(), make_place())
    assert pipeline["collect"] == [] and pipeline["build"] == [[B]]


def test_harvest_place_passes_cached_listings_to_the_walk(pipeline, paths):
    folder = harvest.OUT / "537"
    folder.mkdir(parents=True)
    (folder / "listings.json").write_text(json.dumps({"Old Mostar": [["Sub"], []]}))
    harvest.harvest_place(FakeCommons(), make_place())
    assert pipeline["collect"][0][3] == {"Old Mostar": [["Sub"], []]}


def test_harvest_place_dry_run_rewalks_and_stops_before_fetching_metadata(pipeline, paths):
    folder = harvest.OUT / "537"
    folder.mkdir(parents=True)
    sources.Collected(found=defaultdict(list, {B: ["search:x"]}), log=LOG).save(folder / "collected.json")
    harvest.harvest_place(FakeCommons(), make_place(), dry_run=True)
    assert len(pipeline["collect"]) == 1 and pipeline["build"] == []
    assert (folder / "walk.csv").exists() and not (folder / "files.parquet").exists()
    assert sources.Collected.load(folder / "collected.json").found == {A: ["category:Stari Most"]}


def test_harvest_place_keeps_the_listings_made_before_a_walk_fails(paths, monkeypatch):
    def failing(api, categories, searches, skip, listings):
        listings["Stari Most"] = [["Old bridge"], []]
        raise RuntimeError("API down")

    monkeypatch.setattr(harvest, "collect", failing)
    with pytest.raises(RuntimeError):
        harvest.harvest_place(FakeCommons(), make_place())
    folder = harvest.OUT / "537"
    assert json.loads((folder / "listings.json").read_text()) == {"Stari Most": [["Old bridge"], []]}
    assert not (folder / "collected.json").exists()


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
@pytest.fixture
def harvested(monkeypatch):
    calls = []
    one, two = make_place(), make_place(scene_id=160281, scene="Hiroshima", label="Hiroshima")
    monkeypatch.setattr(harvest, "PLACES", [one, two])
    monkeypatch.setattr(harvest, "BY_ID", {537: one, 160281: two})
    monkeypatch.setattr(harvest, "Commons", FakeCommons)
    monkeypatch.setattr(harvest, "harvest_place", lambda api, place, dry: calls.append((place.scene_id, dry)))
    return calls


def test_main_harvests_every_place_by_default(monkeypatch, harvested):
    monkeypatch.setattr(sys, "argv", ["harvest.py"])
    harvest.main()
    assert harvested == [(537, False), (160281, False)]


def test_main_harvests_only_the_places_asked_for_in_order(monkeypatch, harvested):
    monkeypatch.setattr(sys, "argv", ["harvest.py", "--place", "160281", "--place", "537", "--dry-run"])
    harvest.main()
    assert harvested == [(160281, True), (537, True)]


def test_main_rejects_a_place_that_is_not_listed(monkeypatch, harvested):
    monkeypatch.setattr(sys, "argv", ["harvest.py", "--place", "1"])
    with pytest.raises(KeyError):
        harvest.main()
