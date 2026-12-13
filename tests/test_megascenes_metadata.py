"""Unit tests for ``timemachine.megascenes.metadata``: flattening Commons ``raw_metadata.json`` and harvesting scenes.

Pages are small hand-built dicts in the Commons API shape (no fixture files needed); the bucket is a
``MegaScenesBucket`` whose ``get`` serves bytes from a dict (no network). Covered (beyond the fixture-based
cases in ``tests/test_megascenes.py``):

* ``strip_html``: hidden divs and tags removed, entities decoded, whitespace collapsed, multilingual values
  resolved to English (else the first language), non-string values;
* ``iter_pages`` / ``parse_raw_metadata``: every page of every element, pages without ``imageinfo`` skipped;
* ``parse_page``: defaults for a bare page, the hidden ``date QS`` string, the creator's lifespan, the EXIF
  subset, category splitting, length limits on description and credit;
* ``records_to_frame`` / ``frame_to_records``: flattened EXIF and lifespan columns, nullable integers, empty
  input, and a lossless round trip through a Parquet file;
* ``fetch_raw_metadata``: gzipped cache under ``raw_metadata_dir`` with a filesystem-safe name, cache hits,
  raw control characters accepted, missing files raised;
* ``harvest_scene``: one row per unique file with every subcategory it was found in, missing or malformed
  subcategories reported, the Parquet cache and ``overwrite``.

Runs in the core environment (``.venv``: pandas, pyarrow).
"""
import gzip
import json

import pandas as pd
import pytest

from timemachine.config import DataPaths, safe_filename
from timemachine.megascenes.metadata import (
    ImageMetadata, fetch_raw_metadata, frame_to_records, harvest_scene, iter_pages, parse_page,
    parse_raw_metadata, records_to_frame, strip_html,
)
from timemachine.megascenes.s3 import MegaScenesBucket, raw_metadata_key

SCENE = 7


def page(pageid: int, title: str, ext: dict | None = None, common: list | None = None, **info) -> dict:
    """A Commons API page dict; ``ext`` maps extmetadata keys to their ``value``."""
    imageinfo = {"timestamp": "2015-06-01T12:00:00Z", "width": 800, "height": 600,
                 "url": f"https://upload.example/{pageid}.jpg", **info}
    if ext is not None:
        imageinfo["extmetadata"] = {k: (v if isinstance(v, dict) and "value" in v else {"value": v})
                                    for k, v in ext.items()}
    if common is not None:
        imageinfo["commonmetadata"] = common
    return {"pageid": pageid, "title": title, "imageinfo": [imageinfo]}


def raw(*pages: dict) -> dict:
    return {"elements": [{str(p["pageid"]): p} for p in pages]}


# ----------------------------------------------------------------------------- strip_html
@pytest.mark.parametrize("value, text", [
    ("<b>circa</b> 1851", "circa 1851"),
    ('1851<div style="display: none;">date QS:P571,+1851</div>', "1851"),
    ("<DIV STYLE='display:none'>hidden</DIV>shown", "shown"),
    ("Notre-Dame &amp; Seine&nbsp;view", "Notre-Dame & Seine view"),
    ("  several\n  lines \t here ", "several lines here"),
    (1851, "1851"),
    ("", ""),
])
def test_strip_html_returns_the_visible_plain_text(value, text):
    assert strip_html(value) == text


@pytest.mark.parametrize("value, text", [
    ({"de": "Dom", "en": "<i>Cathedral</i>", "_type": "lang"}, "Cathedral"),
    ({"_type": "lang", "fr": "Cathédrale", "de": "Dom"}, "Cathédrale"),
    ({"_type": "lang"}, ""),
])
def test_strip_html_resolves_multilingual_values_to_english_else_the_first_language(value, text):
    assert strip_html(value) == text


# ----------------------------------------------------------------------------- iter_pages / parse_raw_metadata
def test_iter_pages_yields_every_page_of_every_element():
    data = {"elements": [{"1": {"pageid": 1}, "2": {"pageid": 2}}, {"3": {"pageid": 3}}]}
    assert [p["pageid"] for p in iter_pages(data)] == [1, 2, 3]


def test_iter_pages_of_a_file_without_elements_yields_nothing():
    assert list(iter_pages({})) == []


def test_parse_raw_metadata_skips_pages_without_image_info():
    data = raw(page(1, "File:a.jpg"), {"pageid": 2, "title": "File:b.jpg"}, {"pageid": 3, "title": "File:c.jpg", "imageinfo": []})
    assert [m.pageid for m in parse_raw_metadata(data)] == [1]


# ----------------------------------------------------------------------------- parse_page
def test_parse_page_of_a_bare_page_fills_defaults():
    meta = parse_page({"pageid": "42", "title": "File:A B.jpg", "imageinfo": [{}]})
    assert meta == ImageMetadata(pageid=42, title="A B.jpg", file_key="A_B.jpg", upload_time="", width=0, height=0)


def test_parse_page_reads_size_upload_time_and_url():
    meta = parse_page(page(5, "File:x.jpg", width=1024, height=768))
    assert (meta.width, meta.height, meta.upload_time) == (1024, 768, "2015-06-01T12:00:00Z")
    assert meta.url == "https://upload.example/5.jpg"


def test_parse_page_separates_the_visible_date_from_the_hidden_qs_date():
    value = ('<time class="dtstart">circa 1851</time><div style="display: none;">'
             "date QS:P571,+1851-00-00T00:00:00Z/9,P1480,Q5727902</div>")
    meta = parse_page(page(1, "File:a.jpg", {"DateTimeOriginal": {"value": value, "source": "commons-desc-page"}}))
    assert meta.date_text == "circa 1851"
    assert meta.date_qs == "P571,+1851-00-00T00:00:00Z/9,P1480,Q5727902"
    assert meta.date_source == "commons-desc-page"


def test_parse_page_finds_a_qs_date_hidden_behind_html_entities():
    value = "1900&lt;div style=&quot;display:none&quot;&gt;date QS:P571,+1900-00-00T00:00:00Z/9 &lt;/div&gt;"
    assert parse_page(page(1, "File:a.jpg", {"DateTimeOriginal": value})).date_qs == "P571,+1900-00-00T00:00:00Z/9"


def test_parse_page_without_a_qs_date_has_none():
    meta = parse_page(page(1, "File:a.jpg", {"DateTimeOriginal": {"value": "2014:07:07 11:15:00", "source": "file-metadata"}}))
    assert meta.date_qs is None and meta.date_text == "2014:07:07 11:15:00" and meta.date_source == "file-metadata"


@pytest.mark.parametrize("artist, lifespan", [
    ('<a title="Albert Henry Payne (1812–1902)">Albert Henry Payne</a>', (1812, 1902)),
    ('<a title="Anon (c. 1830 - c. 1890)">Anon</a>', (1830, 1890)),
    ("<a>Some photographer (1812-1902)</a>", None),               # not in a tooltip
    ("Me", None),
])
def test_parse_page_reads_the_creator_lifespan_from_the_artist_tooltip(artist, lifespan):
    meta = parse_page(page(1, "File:a.jpg", {"Artist": artist}))
    assert meta.artist_lifespan == lifespan


def test_parse_page_keeps_only_the_dating_exif_fields_with_scalar_values():
    common = [{"name": "DateTimeOriginal", "value": "2014:07:07 11:15:00"}, {"name": "Make", "value": "Canon"},
              {"name": "Model", "value": 5}, {"name": "GPSLatitude", "value": "48.8"},
              {"name": "Software", "value": [{"name": "nested"}]}, {"value": "no name"}]
    assert parse_page(page(1, "File:a.jpg", {}, common)).exif == {
        "DateTimeOriginal": "2014:07:07 11:15:00", "Make": "Canon", "Model": "5"}


def test_parse_page_splits_categories_and_drops_empty_ones():
    meta = parse_page(page(1, "File:a.jpg", {"Categories": "Notre-Dame de Paris|1900s photographs||"}))
    assert meta.categories == ["Notre-Dame de Paris", "1900s photographs"]


def test_parse_page_strips_text_fields_and_limits_description_and_credit_length():
    meta = parse_page(page(1, "File:a.jpg", {
        "ObjectName": "<b>West front</b>", "ImageDescription": "d" * 3000, "Credit": "c" * 900,
        "LicenseShortName": "CC BY-SA 4.0", "Artist": "<a>Me</a>"}))
    assert meta.object_name == "West front" and meta.artist == "Me" and meta.license == "CC BY-SA 4.0"
    assert len(meta.description) == 2000 and len(meta.credit) == 500


def test_parse_page_removes_only_a_leading_file_prefix_from_the_title():
    assert parse_page(page(1, "A File:b.jpg")).title == "A File:b.jpg"
    assert parse_page(page(1, "File:Notre Dame.jpg")).file_key == "Notre_Dame.jpg"


# ----------------------------------------------------------------------------- records <-> frame
RECORDS = [
    ImageMetadata(1, "a.jpg", "a.jpg", "2015-01-01T00:00:00Z", 10, 20, date_text="1851", date_qs="P571,+1851",
                  categories=["X", "Y"], artist_lifespan=(1812, 1902), exif={"Make": "Canon"}),
    ImageMetadata(2, "b.jpg", "b.jpg", "2016-01-01T00:00:00Z", 30, 40),
]


def test_records_to_frame_flattens_exif_into_one_column_per_field():
    df = records_to_frame(RECORDS)
    assert "exif" not in df and df.loc[0, "exif_Make"] == "Canon" and pd.isna(df.loc[1, "exif_Make"])
    assert {"exif_DateTimeOriginal", "exif_DateTimeDigitized", "exif_DateTime", "exif_Model", "exif_Software"} <= set(df)


def test_records_to_frame_splits_the_lifespan_into_nullable_integer_columns():
    df = records_to_frame(RECORDS)
    assert "artist_lifespan" not in df and str(df["artist_born"].dtype) == "Int64"
    assert df["artist_born"].tolist()[0] == 1812 and df["artist_died"].tolist()[0] == 1902
    assert pd.isna(df.loc[1, "artist_born"]) and pd.isna(df.loc[1, "artist_died"])


def test_records_to_frame_of_no_records_is_an_empty_frame():
    assert records_to_frame([]).empty


def test_frame_to_records_round_trips_through_a_parquet_file(tmp_path):
    path = tmp_path / "meta.parquet"
    records_to_frame(RECORDS).to_parquet(path)
    assert frame_to_records(pd.read_parquet(path)) == RECORDS


def test_frame_to_records_reads_an_all_null_qs_column_as_none():
    df = records_to_frame(RECORDS[1:])
    df["date_qs"] = float("nan")
    (record,) = frame_to_records(df)
    assert record.date_qs is None and record.exif == {} and record.artist_lifespan is None


def test_frame_to_records_needs_both_lifespan_ends():
    df = records_to_frame(RECORDS[:1])
    df["artist_died"] = pd.array([None], dtype="Int64")
    assert frame_to_records(df)[0].artist_lifespan is None


def test_frame_to_records_turns_missing_categories_into_an_empty_list():
    df = records_to_frame(RECORDS[1:])
    df["categories"] = [None]
    assert frame_to_records(df)[0].categories == []


# ----------------------------------------------------------------------------- fetch_raw_metadata
class DictBucket(MegaScenesBucket):
    """Serves objects from a dict; missing keys raise ``FileNotFoundError`` like a 403/404 would."""

    def __init__(self, objects: dict[str, bytes]):
        super().__init__("https://bucket.invalid")
        self.objects, self.requested = objects, []

    def get(self, key: str) -> bytes:
        self.requested.append(key)
        if key not in self.objects:
            raise FileNotFoundError(key)
        return self.objects[key]


def serve(subcats: dict[str, dict | bytes]) -> DictBucket:
    return DictBucket({raw_metadata_key(SCENE, s): (v if isinstance(v, bytes) else json.dumps(v).encode())
                       for s, v in subcats.items()})


@pytest.fixture
def paths(tmp_path):
    return DataPaths(root=tmp_path)


def test_fetch_raw_metadata_caches_the_file_gzipped_under_a_safe_name(paths):
    data = raw(page(1, "File:a.jpg"))
    assert fetch_raw_metadata(serve({"Notre-Dame: 1900s": data}), paths, SCENE, "Notre-Dame: 1900s") == data
    cache = paths.raw_metadata_dir(SCENE) / f"{safe_filename('Notre-Dame: 1900s')}.json.gz"
    assert ":" not in cache.name and json.loads(gzip.decompress(cache.read_bytes())) == data
    assert [p.name for p in cache.parent.iterdir()] == [cache.name]   # no leftover ".part" file


def test_fetch_raw_metadata_reads_the_cache_without_a_request(paths):
    data = raw(page(1, "File:a.jpg"))
    fetch_raw_metadata(serve({"S": data}), paths, SCENE, "S")
    empty = DictBucket({})
    assert fetch_raw_metadata(empty, paths, SCENE, "S") == data and empty.requested == []


def test_fetch_raw_metadata_accepts_raw_control_characters_fresh_and_cached(paths):
    body = b'{"elements": [{"1": {"pageid": 1, "title": "tab\there"}}]}'
    bucket = DictBucket({raw_metadata_key(SCENE, "S"): body})
    assert fetch_raw_metadata(bucket, paths, SCENE, "S")["elements"][0]["1"]["title"] == "tab\there"
    assert fetch_raw_metadata(bucket, paths, SCENE, "S")["elements"][0]["1"]["title"] == "tab\there"
    assert len(bucket.requested) == 1


def test_fetch_raw_metadata_of_a_missing_subcategory_raises_and_caches_nothing(paths):
    with pytest.raises(FileNotFoundError, match="raw_metadata.json"):
        fetch_raw_metadata(DictBucket({}), paths, SCENE, "S")
    assert not paths.raw_metadata_dir(SCENE).exists()


# ----------------------------------------------------------------------------- harvest_scene
@pytest.fixture
def bucket():
    shared = page(2, "File:Shared view.jpg", {"Categories": "Notre-Dame"})
    return serve({
        "Facade": raw(page(1, "File:Facade.jpg"), shared),
        "Old_views": raw(shared, page(3, "File:Old.jpg")),
        "Broken": b"{not json",
    })


def test_harvest_scene_gives_one_row_per_unique_file_with_every_subcategory_it_is_in(bucket, paths):
    df = harvest_scene(bucket, paths, SCENE, ["Old_views", "Facade"], workers=2)
    assert sorted(df["file_key"]) == ["Facade.jpg", "Old.jpg", "Shared_view.jpg"]
    where = dict(zip(df["file_key"], df["subcats"].map(list)))
    assert where == {"Facade.jpg": ["Facade"], "Shared_view.jpg": ["Facade", "Old_views"], "Old.jpg": ["Old_views"]}


def test_harvest_scene_puts_the_scene_id_first(bucket, paths):
    df = harvest_scene(bucket, paths, SCENE, ["Facade"], workers=1)
    assert df.columns[0] == "scene_id" and (df["scene_id"] == SCENE).all()


def test_harvest_scene_reads_each_subcategory_once_even_when_listed_twice(bucket, paths):
    harvest_scene(bucket, paths, SCENE, ["Facade", "Facade"], workers=2)
    assert bucket.requested == [raw_metadata_key(SCENE, "Facade")]


def test_harvest_scene_skips_and_reports_missing_and_malformed_subcategories(bucket, paths):
    df = harvest_scene(bucket, paths, SCENE, ["Facade", "Broken", "Gone"], workers=3)
    assert sorted(df.attrs["missing_subcats"]) == ["Broken", "Gone"]
    assert sorted(df["file_key"]) == ["Facade.jpg", "Shared_view.jpg"]


def test_harvest_scene_caches_the_table_and_reads_it_back_without_requests(bucket, paths):
    first = harvest_scene(bucket, paths, SCENE, ["Facade", "Old_views"], workers=2)
    assert paths.image_metadata_table(SCENE).exists()
    empty = DictBucket({})
    again = harvest_scene(empty, paths, SCENE, ["Facade", "Old_views"])
    assert empty.requested == [] and again["file_key"].tolist() == first["file_key"].tolist()


def test_harvest_scene_with_overwrite_harvests_again(bucket, paths):
    harvest_scene(bucket, paths, SCENE, ["Facade"], workers=1)
    df = harvest_scene(bucket, paths, SCENE, ["Facade", "Old_views"], workers=2, overwrite=True)
    assert "Old.jpg" in set(df["file_key"])


def test_harvest_scene_where_nothing_is_found_writes_an_empty_table(paths):
    df = harvest_scene(DictBucket({}), paths, SCENE, ["Gone"], workers=1)
    assert df.empty and df.attrs["missing_subcats"] == ["Gone"]
    assert pd.read_parquet(paths.image_metadata_table(SCENE)).empty
