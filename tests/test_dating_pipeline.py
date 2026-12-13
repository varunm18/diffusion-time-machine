"""Unit tests for ``timemachine.dating.pipeline``: dating and typing every image of a scene.

Two groups of tests:

* real Commons pages (Dresden Frauenkirche fixtures in ``tests/fixtures/commons_pages.json``) dated by
  ``date_image``; each case documents a situation we met in the data, see docs/findings.md;
* the pipeline's own logic on hand-built ``ImageMetadata`` records: which source parsers
  ``gather_candidates`` runs (page QS date before the visible date text, which is used only for
  description-page dates; subcategories already among the categories skipped; subcategory confidence
  scaled), the limits ``date_image`` hands the resolver (photo floor, creator lifespan, artwork flag; the
  resolver is replaced by a recording fake), the "predates photography" rule and its boundary, the dates
  table row (``_row``), ``date_metadata_table`` and the cached ``date_scene`` (Parquet tables in
  ``tmp_path``).

Runs in the core environment (``.venv``: pandas, pyarrow).
"""
import json
from pathlib import Path

import pandas as pd
import pytest

from timemachine.config import DataPaths
from timemachine.dating import pipeline
from timemachine.dating.interval import DateCandidate, DateInterval, Precision, Source
from timemachine.dating.medium import Medium, MediumResult
from timemachine.dating.pipeline import (
    MIN_CREATOR_AGE, PHOTOGRAPHY_INVENTED, SUBCATEGORY_CONFIDENCE_SCALE, _row, date_image, date_metadata_table,
    date_scene, gather_candidates,
)
from timemachine.dating.resolve import DateResult
from timemachine.dating.sources.categories import parse_category
from timemachine.dating.sources.title import FIRST_PHOTO_YEAR
from timemachine.megascenes.metadata import ImageMetadata, parse_page, records_to_frame

FIXTURES = Path(__file__).parent / "fixtures"
Y = DateInterval.from_years


@pytest.fixture(scope="module")
def dated():
    out = {}
    for item in json.loads((FIXTURES / "commons_pages.json").read_text()):
        meta = parse_page(item["page"])
        out[meta.title] = date_image(meta, [item["subcat"]])
    return out


def get(dated, prefix):
    (key,) = [k for k in dated if k.startswith(prefix)]
    return dated[key]


@pytest.mark.parametrize("prefix, expected, medium", [
    # hidden QS "circa 1851" on an engraving after a painting
    ("A. H. Payne", Y(1846, 1856), "painting"),
    # QS range narrowed by the category "Dresden in the 1890s"; a color photochrom
    ("Altstadt, Dresden", Y(1890, 1899), "photo"),
    # archive photo with a plain year
    ("Bundesarchiv B 145", Y(1930, 1930), "photo"),
    # "1887/1888" typed in; EskoScan EXIF has no date
    ("Fotothek df hauptkatalog", Y(1887, 1888), "photo"),
    # QS circa 1913 narrowed by "1913 paintings"
    ("Gotthardt Kuehl Dresdner Töpfermarkt", Y(1913, 1913), "painting"),
])
def test_historical_images(dated, prefix, expected, medium):
    result, med = get(dated, prefix)
    assert result.interval == expected
    assert med.medium == medium


def test_museum_scan_exif_is_digitization(dated):
    # Library of Congress photochrom, EXIF from a Phase One P 65+ reproduction back in 2017
    result, med = get(dated, "Dresden. Frauenkirche mit Neumarkt LOC")
    assert result.interval == Y(1898, 1898)
    assert "exif_is_digitization" in result.flags and int(result.digitized.lo) == 2017
    assert med.color == "color"


def test_painting_bounded_by_creator_lifespan(dated):
    # "by 1915" + Photoshop EXIF from 2011: EXIF is impossible (after the painter's death)
    result, _ = get(dated, "Gotthardt Kuehl Neumarkt")
    assert result.interval.lo == 1860 and result.interval.hi == 1916


@pytest.mark.parametrize("prefix, year", [
    ("Anna selbdritt", 2010),       # modern photo of a sculpture from the old church
    ("DD-Lapidarium-29", 2018),     # modern photo filed under "(before 1945)"
    ("20121007150DR", 2012),
])
def test_modern_photos_trust_camera_exif(dated, prefix, year):
    result, med = get(dated, prefix)
    assert int(result.interval.lo) == year and result.confidence >= 0.95
    assert med.medium == "photo"


def test_reprint_postcard_is_flagged_for_review(dated):
    # A 2000 reprint of a c.1930 view: we keep the stated date but flag the conflict.
    result, med = get(dated, "32342-Dresden-2000")
    assert result.interval == Y(2000, 2000)
    assert "weak_conflict:title" in result.flags and med.medium == "postcard"


def test_unknown_type_before_photography_is_artwork():
    from timemachine.megascenes.metadata import ImageMetadata
    meta = ImageMetadata(pageid=1, title="View of the cathedral.jpg", file_key="View_of_the_cathedral.jpg",
                         upload_time="2015-01-01T00:00:00Z", width=100, height=100,
                         date_text="1750", date_source="commons-desc-page")
    result, med = date_image(meta)
    assert int(result.interval.lo) == 1750 and med.medium == "artwork"


# ============================================================================= the pipeline's own logic
def meta(title="View.jpg", date_qs=None, date_text="", date_source="", categories=(), exif=None,
         lifespan=None, upload="2015-01-01T00:00:00Z") -> ImageMetadata:
    return ImageMetadata(pageid=1, title=title, file_key=title.replace(" ", "_"), upload_time=upload, width=10,
                         height=10, date_text=date_text, date_qs=date_qs, date_source=date_source,
                         categories=list(categories), exif=exif or {}, artist_lifespan=lifespan)


def sources(candidates: list[DateCandidate]) -> list[str]:
    return [c.source for c in candidates]


# ----------------------------------------------------------------------------- gather_candidates
def test_gather_candidates_of_an_image_without_any_date_is_empty():
    assert gather_candidates(meta()) == []


def test_gather_candidates_prefers_the_hidden_qs_date_over_the_visible_date_text():
    found = gather_candidates(meta(date_qs="P571,+1851-00-00T00:00:00Z/9", date_text="1900",
                                   date_source="commons-desc-page"))
    assert sources(found) == [Source.QS] and found[0].interval == Y(1851, 1851)


def test_gather_candidates_parses_the_date_text_of_a_description_page_without_qs():
    found = gather_candidates(meta(date_text="circa 1900", date_source="commons-desc-page"))
    assert sources(found) == [Source.DATE_TEXT]


def test_gather_candidates_leaves_exif_filled_date_text_to_the_exif_parser():
    found = gather_candidates(meta(date_text="2014:07:07 11:15:00", date_source="file-metadata",
                                   exif={"DateTimeOriginal": "2014:07:07 11:15:00", "Make": "Canon"}))
    assert sources(found) == [Source.EXIF]


def test_gather_candidates_reads_categories_and_the_title():
    found = gather_candidates(meta(title="Notre-Dame 1925.jpg", categories=["1930 photographs of Paris", "Paris"]))
    assert sources(found) == [Source.CATEGORY, Source.TITLE]
    assert [c.interval for c in found] == [Y(1930, 1930), Y(1925, 1925)]


def test_gather_candidates_reads_subcategories_with_scaled_confidence():
    (found,) = gather_candidates(meta(), subcats=["1930_photographs_of_Paris"])
    direct = parse_category("1930 photographs of Paris")
    assert found.source == Source.SUBCATEGORY and found.interval == direct.interval
    assert found.confidence == pytest.approx(direct.confidence * SUBCATEGORY_CONFIDENCE_SCALE)


def test_gather_candidates_skips_subcategories_that_are_already_categories():
    found = gather_candidates(meta(categories=["1930 photographs of Paris"]),
                              subcats=["1930_photographs_of_Paris", "Paris in the 1890s"])
    assert sources(found) == [Source.CATEGORY, Source.SUBCATEGORY]
    assert found[1].evidence == "Paris in the 1890s"


# ----------------------------------------------------------------------------- date_image: limits for the resolver
@pytest.fixture
def resolver(monkeypatch):
    """Replace the resolver by one that records its arguments and returns ``resolver.result``."""
    calls = []

    def fake_resolve(candidates, upload_time, **kwargs):
        calls.append({"candidates": candidates, "upload_time": upload_time, **kwargs})
        return fake_resolve.result

    fake_resolve.result, fake_resolve.calls = DateResult(None), calls
    monkeypatch.setattr(pipeline, "resolve", fake_resolve)
    return fake_resolve


def test_date_image_forwards_the_candidates_and_the_upload_time(resolver):
    date_image(meta(categories=["1930 photographs of Paris"], upload="2016-05-01T00:00:00Z"))
    (call,) = resolver.calls
    assert call["upload_time"] == "2016-05-01T00:00:00Z" and sources(call["candidates"]) == [Source.CATEGORY]


def test_date_image_limits_photos_to_after_the_first_photograph(resolver):
    date_image(meta(categories=["Photographs of Paris"]))
    (call,) = resolver.calls
    assert call["floor_year"] == FIRST_PHOTO_YEAR and call["ceiling_year"] is None and call["artwork"] is False


def test_date_image_treats_paintings_as_artwork_with_a_historical_hint_and_no_floor(resolver):
    date_image(meta(categories=["Paintings of Paris"]))
    (call,) = resolver.calls
    assert call["artwork"] is True and call["historical_hint"] is True and call["floor_year"] is None


def test_date_image_of_an_unknown_medium_has_no_floor_and_is_not_artwork(resolver):
    date_image(meta())
    (call,) = resolver.calls
    assert call["floor_year"] is None and call["artwork"] is False and call["historical_hint"] is False


@pytest.mark.parametrize("categories, floor", [
    (["Paintings of Paris"], 1812 + MIN_CREATOR_AGE),          # no medium floor: the creator's age decides
    (["Photographs of Paris"], FIRST_PHOTO_YEAR),               # 1826 is later than 1822
])
def test_date_image_bounds_a_work_by_its_creators_lifespan(resolver, categories, floor):
    date_image(meta(categories=categories, lifespan=(1812, 1902)))
    (call,) = resolver.calls
    assert call["floor_year"] == floor and call["ceiling_year"] == 1903.0


def test_date_image_lifespan_floor_can_exceed_the_photo_floor(resolver):
    date_image(meta(categories=["Photographs of Paris"], lifespan=(1850, 1920)))
    assert resolver.calls[0]["floor_year"] == 1850 + MIN_CREATOR_AGE


@pytest.mark.parametrize("interval, medium", [
    (DateInterval(PHOTOGRAPHY_INVENTED - 1, PHOTOGRAPHY_INVENTED), Medium.ARTWORK),   # ends exactly at 1839
    (DateInterval(PHOTOGRAPHY_INVENTED - 1, PHOTOGRAPHY_INVENTED + 0.01), Medium.UNKNOWN),
    (None, Medium.UNKNOWN),
])
def test_date_image_calls_an_unknown_medium_dated_before_photography_artwork(resolver, interval, medium):
    resolver.result = DateResult(interval)
    _, result = date_image(meta())
    assert result.medium == medium
    if medium == Medium.ARTWORK:
        assert result.evidence == "predates photography"


def test_date_image_keeps_a_known_medium_even_before_photography(resolver):
    resolver.result = DateResult(Y(1750, 1750))
    assert date_image(meta(categories=["Postcards of Paris"]))[1].medium == Medium.POSTCARD


# ----------------------------------------------------------------------------- _row
def test_row_of_an_undated_image_has_empty_date_fields():
    row = _row(meta(), DateResult(None), MediumResult(Medium.UNKNOWN, "", "unknown", False))
    assert all(row[k] is None for k in ("date_lo", "date_hi", "date_mid", "date_width", "digitized_year"))
    assert row["n_candidates"] == 0 and row["candidates"] == "" and row["medium"] == Medium.UNKNOWN


def test_row_flattens_the_date_result_and_the_medium():
    candidates = [DateCandidate(Y(1900, 1909), Source.CATEGORY, Precision.DECADE, 0.55, "1900s"),
                  DateCandidate(Y(1905, 1905), Source.TITLE, Precision.YEAR, 0.2, "x 1905.jpg")]
    result = DateResult(Y(1905, 1905), 0.7, Source.CATEGORY, Precision.YEAR, ["narrowed"], candidates, Y(2017, 2017))
    row = _row(meta(title="x 1905.jpg"), result, MediumResult(Medium.PHOTO, "photograph", "bw", True))
    assert row["file_key"] == "x_1905.jpg"
    assert (row["date_lo"], row["date_hi"], row["date_mid"], row["date_width"]) == (1905.0, 1906.0, 1905.5, 1.0)
    assert (row["date_confidence"], row["date_source"], row["date_precision"]) == (0.7, "category", "year")
    assert row["date_flags"] == ["narrowed"] and row["digitized_year"] == 2017.0 and row["n_candidates"] == 2
    assert row["candidates"] == "category:1900-1909@0.55; title:1905@0.2"
    assert (row["medium"], row["medium_evidence"], row["color_hint"], row["historical_hint"]) == \
        ("photo", "photograph", "bw", True)


# ----------------------------------------------------------------------------- tables
RECORDS = [meta(title="Old view.jpg", date_text="1890", date_source="commons-desc-page",
                categories=["Photographs of Paris"]),
           meta(title="Untitled.jpg")]


def test_date_metadata_table_has_one_row_per_file_with_the_scene_id_first():
    df = records_to_frame(RECORDS)
    df.insert(0, "scene_id", 7)
    df["subcats"] = [["Paris"], ["Paris in 1898"]]
    table = date_metadata_table(df)
    assert table.columns[0] == "scene_id" and table["scene_id"].tolist() == [7, 7]
    assert table["file_key"].tolist() == ["Old_view.jpg", "Untitled.jpg"]
    assert table["date_lo"].tolist() == [1890.0, 1898.0]       # the second file is dated by its subcategory


def test_date_metadata_table_works_without_scene_id_or_subcategories():
    table = date_metadata_table(records_to_frame(RECORDS))
    assert "scene_id" not in table and table.loc[0, "date_lo"] == 1890.0 and pd.isna(table.loc[1, "date_lo"])


@pytest.fixture
def harvested(tmp_path):
    paths = DataPaths(root=tmp_path)
    df = records_to_frame(RECORDS)
    df.insert(0, "scene_id", 7)
    paths.image_metadata_table(7).parent.mkdir(parents=True)
    df.to_parquet(paths.image_metadata_table(7))
    return paths


def test_date_scene_writes_the_dates_table_of_a_harvested_scene(harvested):
    table = date_scene(harvested, 7)
    assert harvested.dates_table(7).exists()
    pd.testing.assert_frame_equal(pd.read_parquet(harvested.dates_table(7))[["file_key", "date_lo"]],
                                  table[["file_key", "date_lo"]])


def test_date_scene_reads_the_cached_table_unless_overwrite(harvested, monkeypatch):
    date_scene(harvested, 7)
    monkeypatch.setattr(pipeline, "date_metadata_table", lambda df: pd.DataFrame({"file_key": ["recomputed"]}))
    assert date_scene(harvested, 7)["file_key"].tolist() == ["Old_view.jpg", "Untitled.jpg"]
    assert date_scene(harvested, 7, overwrite=True)["file_key"].tolist() == ["recomputed"]
