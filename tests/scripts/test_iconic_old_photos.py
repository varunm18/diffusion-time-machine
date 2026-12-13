"""Unit tests for ``scripts/iconic/old_photos.py``: picking a place's old photographs and downloading them.

Covered, on hand-built file tables and tiny in-memory images (no network: the Commons client and the MegaScenes
bucket are fakes):

* the photo filters: ``looks_like_artwork``, ``is_aerial`` and ``kind_of`` (photo, postcard, unknown, or not a
  photo);
* ``select_old``: raster, dated, confident and old enough; ``kind``, ``era`` (the place's window or later up to
  1990), ``loosely_dated``, ``decade``, ``image`` path, and the row order;
* thumbnails: ``thumb_width_for`` (standard widths) and ``thumb_url_for`` (Wikimedia thumbnail URLs, TIFFs);
* saving and fetching: ``save_rgb`` (RGB JPEG, EXIF orientation, shrinking, atomic write, broken data),
  ``fetch_from_commons`` and ``fetch_old_photo`` (cache, bucket first, Commons fallback, ``commons=False``);
* ``Breaker`` (stops Commons downloads after failures in a row), ``download_order`` and ``download_all``;
* ``download_lock`` (an exclusive file lock under the output folder);
* ``main``: argument handling (``--place``, ``--no-download``, ``--bucket-only``, ``--main-only``) and the
  ``old_photos.parquet`` it writes, with the downloads faked.

Runs in the project's environment (``.venv``); ``scripts/iconic`` is put on the import path because the script
imports its sibling modules (``commons``, ``places``) by name. Output folders are redirected to ``tmp_path``.
"""
from __future__ import annotations

import fcntl
import io
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tests.helpers import REPO, load_script

ICONIC = str(REPO / "scripts" / "iconic")
if ICONIC not in sys.path:
    sys.path.insert(0, ICONIC)

import timemachine.megascenes.s3 as s3  # noqa: E402
from timemachine.config import USER_AGENT as PACKAGE_USER_AGENT  # noqa: E402

# Importing the script sets the shared S3 client's User-Agent to a generic one (on purpose, for its own runs);
# tests/conftest.py puts the package default back before every test.
old_photos = load_script("iconic/old_photos")
SCRIPT_USER_AGENT = s3.USER_AGENT
places = load_script("iconic/places")

WIKI = "https://upload.wikimedia.org/wikipedia/commons"


# --- helpers ------------------------------------------------------------------------------------------------------
def meta(**kwargs) -> pd.Series:
    """One file's metadata, as a row of ``files.parquet``."""
    row = dict(title="File:Stari Most 1925.jpg", object_name=None, description=None, categories=[],
               medium="unknown")
    row.update(kwargs)
    return pd.Series(row)


def file_row(pageid: int, **kwargs) -> dict:
    row = dict(pageid=pageid, title=f"File:Photo {pageid}.jpg", object_name=None, description=None, categories=[],
               medium="photo", mime="image/jpeg", date_hi=1925.0, date_mid=1922.5, date_width=5.0,
               date_confidence=0.9, in_megascenes=False)
    row.update(kwargs)
    return row


def place(main_until: int = 1960, scene_id: int = 1) -> places.Place:
    return places.Place(scene_id, "Some_Scene", "Some scene", categories=[], searches=[], main_until=main_until)


def image_bytes(size=(40, 20), mode="RGB", fmt="PNG", orientation: int | None = None) -> bytes:
    image = Image.new(mode, size, (200, 30, 30) if mode == "RGB" else (200, 30, 30, 128))
    buffer = io.BytesIO()
    if orientation is None:
        image.save(buffer, fmt)
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        image.save(buffer, fmt, exif=exif)
    return buffer.getvalue()


class FakeBucket:
    def __init__(self, data: bytes | Exception = b""):
        self.data, self.keys = data, []

    def get(self, key):
        self.keys.append(key)
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


class FakeCommons:
    """``download`` writes ``data`` to the destination (or fails if ``data`` is None); records the URLs asked for."""

    def __init__(self, data: bytes | None = None, **kwargs):
        self.data, self.urls, self.kwargs = data, [], kwargs

    def download(self, url, dest):
        self.urls.append(url)
        if self.data is None:
            return False
        dest.write_bytes(self.data)
        return True


def old_row(**kwargs) -> SimpleNamespace:
    row = dict(bucket_path=np.nan, bucket_scene_id=np.nan, width=4000, url=f"{WIKI}/a/ab/Old.jpg")
    row.update(kwargs)
    return SimpleNamespace(**row)


# --- looks_like_artwork / is_aerial / kind_of ---------------------------------------------------------------------
def test_a_plain_old_file_does_not_look_like_an_artwork():
    assert not old_photos.looks_like_artwork(meta())


@pytest.mark.parametrize("field, value", [("title", "File:Painting of Stari Most.jpg"),
                                          ("object_name", "Lithograph of the bridge"),
                                          ("description", "A map of Mostar"),
                                          ("categories", ["Drawings of bridges"]),
                                          ("categories", ["油絵"])])
def test_artwork_words_in_title_name_description_or_categories_mark_an_artwork(field, value):
    assert old_photos.looks_like_artwork(meta(**{field: value}))


def test_only_the_first_500_characters_of_the_description_are_searched():
    assert not old_photos.looks_like_artwork(meta(description="x" * 500 + " painting"))
    assert old_photos.looks_like_artwork(meta(description="x" * 480 + " painting"))


@pytest.mark.parametrize("field, value", [("title", "File:Aerial view of Mostar.jpg"),
                                          ("categories", ["Satellite pictures of Sydney"]),
                                          ("categories", ["Luftbild Berlin"]),
                                          ("title", "File:Bird's-eye view.jpg")])
def test_aerial_and_satellite_views_are_recognized_from_title_or_categories(field, value):
    assert old_photos.is_aerial(meta(**{field: value}))


def test_a_ground_level_view_is_not_aerial():
    assert not old_photos.is_aerial(meta(categories=["Stari Most in the 1920s"]))


@pytest.mark.parametrize("medium", ["photo", "postcard"])
def test_photos_and_postcards_keep_their_medium_as_kind(medium):
    assert old_photos.kind_of(meta(medium=medium)) == medium


def test_a_photo_is_kept_even_if_its_text_mentions_an_artwork():
    assert old_photos.kind_of(meta(medium="photo", title="File:Photo of a painting.jpg")) == "photo"


def test_other_media_are_not_photos():
    assert old_photos.kind_of(meta(medium="painting")) is None


def test_an_aerial_photo_is_not_kept():
    assert old_photos.kind_of(meta(medium="photo", title="File:Aerial photo of Mostar.jpg")) is None


def test_an_unknown_medium_file_titled_as_a_japanese_postcard_is_a_postcard():
    assert old_photos.kind_of(meta(title="File:原爆ドーム 絵葉書.jpg")) == "postcard"


def test_an_unknown_medium_file_that_looks_like_an_artwork_is_not_kept():
    assert old_photos.kind_of(meta(title="File:Engraving of Mostar.jpg")) is None


def test_an_unknown_medium_file_with_nothing_suspicious_is_kept_as_unknown():
    assert old_photos.kind_of(meta()) == "unknown"


# --- select_old ---------------------------------------------------------------------------------------------------
def test_select_old_keeps_only_raster_files():
    files = pd.DataFrame([file_row(1), file_row(2, mime="image/svg+xml"), file_row(3, mime="application/pdf"),
                          file_row(4, mime="image/tiff")])
    assert sorted(old_photos.select_old(files, place()).pageid) == [1, 4]


def test_select_old_drops_undated_files():
    files = pd.DataFrame([file_row(1), file_row(2, date_hi=np.nan, date_mid=np.nan)])
    assert list(old_photos.select_old(files, place()).pageid) == [1]


def test_select_old_keeps_dates_at_the_minimum_confidence_and_drops_less_confident_ones():
    files = pd.DataFrame([file_row(1, date_confidence=old_photos.MIN_CONFIDENCE),
                          file_row(2, date_confidence=old_photos.MIN_CONFIDENCE - 0.01)])
    assert list(old_photos.select_old(files, place()).pageid) == [1]


def test_select_old_keeps_files_dated_up_to_1991_and_drops_later_ones():
    files = pd.DataFrame([file_row(1, date_hi=1991.0, date_mid=1990.5), file_row(2, date_hi=1991.5, date_mid=1991)])
    assert list(old_photos.select_old(files, place()).pageid) == [1]


def test_select_old_drops_files_that_are_not_photos():
    files = pd.DataFrame([file_row(1), file_row(2, medium="painting"),
                          file_row(3, medium="photo", title="File:Aerial view.jpg")])
    assert list(old_photos.select_old(files, place()).pageid) == [1]


def test_select_old_puts_photos_in_the_places_window_in_the_main_era_and_later_ones_in_the_late_era():
    files = pd.DataFrame([file_row(1, date_hi=1961.0, date_mid=1960.5), file_row(2, date_hi=1962.0, date_mid=1961.5)])
    eras = old_photos.select_old(files, place(main_until=1960)).set_index("pageid").era
    assert eras.to_dict() == {1: "main", 2: "late"}


def test_select_old_uses_the_places_own_window():
    files = pd.DataFrame([file_row(1, date_hi=1970.0, date_mid=1969.0)])
    assert old_photos.select_old(files, place(main_until=1973)).era.tolist() == ["main"]


def test_select_old_gives_a_decade_to_narrowly_dated_photos_only():
    files = pd.DataFrame([file_row(1, date_mid=1927.9, date_width=20.0), file_row(2, date_mid=1930.0, date_width=21.0)])
    old = old_photos.select_old(files, place()).set_index("pageid")
    assert old.loc[1, "decade"] == 1920 and not old.loc[1, "loosely_dated"]
    assert pd.isna(old.loc[2, "decade"]) and old.loc[2, "loosely_dated"]
    assert str(old.decade.dtype) == "Int64"


def test_select_old_names_each_image_after_its_page_id():
    files = pd.DataFrame([file_row(12345)])
    assert old_photos.select_old(files, place()).image.tolist() == ["images/12345.jpg"]


def test_select_old_sorts_by_era_then_date_and_resets_the_index():
    files = pd.DataFrame([file_row(1, date_hi=1950.0, date_mid=1950.0), file_row(2, date_hi=1900.0, date_mid=1900.0),
                          file_row(3, date_hi=1980.0, date_mid=1980.0), file_row(4, date_hi=1970.0, date_mid=1970.0)])
    old = old_photos.select_old(files, place())
    assert old.pageid.tolist() == [4, 3, 2, 1]                # "late" sorts before "main"
    assert old.index.tolist() == [0, 1, 2, 3]


def test_select_old_keeps_the_files_other_columns_and_adds_its_own():
    old = old_photos.select_old(pd.DataFrame([file_row(1)]), place())
    assert {"in_megascenes", "kind", "era", "loosely_dated", "decade", "image"} <= set(old.columns)


def test_select_old_of_files_with_no_old_photo_is_empty():
    files = pd.DataFrame([file_row(1, date_hi=2010.0, date_mid=2010.0)])
    assert len(old_photos.select_old(files, place())) == 0


# --- thumbnails ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("original, expected", [(4000, 960), (961, 960), (960, 500), (600, 500), (501, 500),
                                                (330, 250), (251, 250)])
def test_thumbnail_width_is_960_or_the_largest_standard_width_below_a_smaller_original(original, expected):
    assert old_photos.thumb_width_for(original) == expected


@pytest.mark.parametrize("original", [250, 200, 100])
def test_originals_too_small_for_a_250_px_thumbnail_get_no_thumbnail(original):
    assert old_photos.thumb_width_for(original) is None


def test_thumbnail_url_of_a_jpeg_original():
    assert old_photos.thumb_url_for(f"{WIKI}/a/ab/Stari_Most_1912.jpg", 960) == \
        f"{WIKI}/thumb/a/ab/Stari_Most_1912.jpg/960px-Stari_Most_1912.jpg"


@pytest.mark.parametrize("name", ["Scan.tif", "Scan.TIFF"])
def test_thumbnail_url_of_a_tiff_original_asks_for_a_jpeg_of_its_first_page(name):
    assert old_photos.thumb_url_for(f"{WIKI}/0/0f/{name}", 500) == \
        f"{WIKI}/thumb/0/0f/{name}/lossy-page1-500px-{name}.jpg"


def test_thumbnail_url_ignores_a_query_string():
    assert old_photos.thumb_url_for(f"{WIKI}/a/ab/X.jpg?20200101", 960) == f"{WIKI}/thumb/a/ab/X.jpg/960px-X.jpg"


@pytest.mark.parametrize("url", ["https://upload.wikimedia.org/wikipedia/en/a/ab/X.jpg", "https://example.org/X.jpg",
                                 f"{WIKI}/thumb/a/ab/X.jpg/960px-X.jpg", "", None])
def test_thumbnail_url_is_none_for_anything_but_a_commons_original(url):
    assert old_photos.thumb_url_for(url, 960) is None


# --- save_rgb / fetch_from_commons --------------------------------------------------------------------------------
def test_save_rgb_writes_an_rgb_jpeg_and_creates_the_folder(tmp_path):
    dest = tmp_path / "images" / "1.jpg"
    assert old_photos.save_rgb(image_bytes(mode="RGBA"), dest)
    with Image.open(dest) as saved:
        assert saved.format == "JPEG" and saved.mode == "RGB" and saved.size == (40, 20)


def test_save_rgb_leaves_no_temporary_file(tmp_path):
    old_photos.save_rgb(image_bytes(), tmp_path / "1.jpg")
    assert not (tmp_path / "1.jpg.tmp").exists()


def test_save_rgb_shrinks_to_the_given_side(tmp_path):
    old_photos.save_rgb(image_bytes(size=(200, 100)), tmp_path / "1.jpg", side=50)
    with Image.open(tmp_path / "1.jpg") as saved:
        assert saved.size == (50, 25)


def test_save_rgb_applies_the_exif_orientation(tmp_path):
    old_photos.save_rgb(image_bytes(size=(40, 20), fmt="JPEG", orientation=6), tmp_path / "1.jpg")
    with Image.open(tmp_path / "1.jpg") as saved:
        assert saved.size == (20, 40)


def test_save_rgb_returns_false_and_writes_nothing_for_data_that_does_not_decode(tmp_path):
    dest = tmp_path / "1.jpg"
    assert not old_photos.save_rgb(b"not an image", dest)
    assert not dest.exists() and not dest.with_name("1.jpg.tmp").exists()


def test_fetch_from_commons_saves_the_download_and_removes_the_raw_file(tmp_path):
    dest = tmp_path / "1.jpg"
    assert old_photos.fetch_from_commons(FakeCommons(image_bytes()), "https://x/1.jpg", dest)
    assert dest.exists() and not dest.with_suffix(".download").exists()


def test_fetch_from_commons_fails_when_the_download_fails(tmp_path):
    dest = tmp_path / "1.jpg"
    assert not old_photos.fetch_from_commons(FakeCommons(None), "https://x/1.jpg", dest)
    assert not dest.exists() and not dest.with_suffix(".download").exists()


def test_fetch_from_commons_fails_and_cleans_up_when_the_download_is_not_an_image(tmp_path):
    dest = tmp_path / "1.jpg"
    assert not old_photos.fetch_from_commons(FakeCommons(b"<html>429</html>"), "https://x/1.jpg", dest)
    assert not dest.exists() and not dest.with_suffix(".download").exists()


# --- fetch_old_photo ----------------------------------------------------------------------------------------------
def test_fetch_old_photo_takes_a_cached_image_without_any_request(tmp_path):
    dest = tmp_path / "1.jpg"
    dest.write_bytes(b"cached")
    api, bucket = FakeCommons(image_bytes()), FakeBucket(image_bytes())
    assert old_photos.fetch_old_photo(api, bucket, old_row(bucket_path="commons/x/0/pictures/A.jpg",
                                                           bucket_scene_id=537.0), dest)
    assert api.urls == [] and bucket.keys == []


def test_fetch_old_photo_takes_a_megascenes_file_from_the_bucket_shrunk_to_1024_px(tmp_path):
    dest = tmp_path / "1.jpg"
    api, bucket = FakeCommons(image_bytes()), FakeBucket(image_bytes(size=(2048, 1024)))
    row = old_row(bucket_path="commons/Stari Most/0/pictures/A B.jpg", bucket_scene_id=537.0)
    assert old_photos.fetch_old_photo(api, bucket, row, dest)
    assert bucket.keys == ["images/000/537/commons/Stari_Most/0/pictures/A_B.jpg"]
    assert api.urls == []
    with Image.open(dest) as saved:
        assert saved.size == (old_photos.BUCKET_SIDE, old_photos.BUCKET_SIDE // 2)


@pytest.mark.parametrize("bucket_data", [FileNotFoundError("missing"), b"broken"])
def test_fetch_old_photo_falls_back_to_a_commons_thumbnail_when_the_bucket_fails(tmp_path, bucket_data):
    api = FakeCommons(image_bytes())
    row = old_row(bucket_path="commons/x/0/pictures/A.jpg", bucket_scene_id=537.0)
    assert old_photos.fetch_old_photo(api, FakeBucket(bucket_data), row, tmp_path / "1.jpg")
    assert api.urls == [f"{WIKI}/thumb/a/ab/Old.jpg/960px-Old.jpg"]


def test_fetch_old_photo_asks_commons_for_a_standard_width_below_a_small_original(tmp_path):
    api = FakeCommons(image_bytes())
    assert old_photos.fetch_old_photo(api, FakeBucket(), old_row(width=700), tmp_path / "1.jpg")
    assert api.urls == [f"{WIKI}/thumb/a/ab/Old.jpg/500px-Old.jpg"]


def test_fetch_old_photo_without_commons_only_uses_the_bucket(tmp_path):
    api = FakeCommons(image_bytes())
    assert not old_photos.fetch_old_photo(api, FakeBucket(), old_row(), tmp_path / "1.jpg", commons=False)
    assert api.urls == []


def test_fetch_old_photo_skips_originals_too_small_for_a_thumbnail(tmp_path):
    api = FakeCommons(image_bytes())
    assert not old_photos.fetch_old_photo(api, FakeBucket(), old_row(width=200), tmp_path / "1.jpg")
    assert api.urls == []


def test_fetch_old_photo_skips_files_whose_url_is_not_a_commons_original(tmp_path):
    api = FakeCommons(image_bytes())
    assert not old_photos.fetch_old_photo(api, FakeBucket(), old_row(url="https://example.org/x.jpg"),
                                          tmp_path / "1.jpg")
    assert api.urls == []


def test_fetch_old_photo_ignores_an_empty_bucket_path(tmp_path):
    api, bucket = FakeCommons(image_bytes()), FakeBucket(image_bytes())
    assert old_photos.fetch_old_photo(api, bucket, old_row(bucket_path=""), tmp_path / "1.jpg")
    assert bucket.keys == [] and len(api.urls) == 1


# --- Breaker ------------------------------------------------------------------------------------------------------
def test_breaker_opens_after_the_limit_of_failures_in_a_row(capsys):
    breaker = old_photos.Breaker(limit=2)
    breaker.record(False)
    assert not breaker.open
    breaker.record(False)
    assert breaker.open
    assert "2 Commons downloads failed in a row" in capsys.readouterr().out


def test_breaker_success_resets_the_failure_count():
    breaker = old_photos.Breaker(limit=2)
    breaker.record(False)
    breaker.record(True)
    breaker.record(False)
    assert not breaker.open and breaker.failures == 1


def test_breaker_defaults_to_five_failures():
    assert old_photos.Breaker().limit == old_photos.MAX_FAILURES_IN_A_ROW == 5


# --- download_order / download_all --------------------------------------------------------------------------------
def todo_table(rows: list[dict]) -> pd.DataFrame:
    base = dict(bucket_path=np.nan, era="main", kind="photo", date_mid=1920.0)
    return pd.DataFrame([{**base, "image": f"images/{i}.jpg", **row} for i, row in enumerate(rows)])


def test_download_order_puts_bucket_files_first_then_main_photos_postcards_and_late_photos():
    old = todo_table([dict(era="late"), dict(kind="postcard"), dict(), dict(bucket_path="commons/x.jpg", era="late"),
                      dict(era="late", kind="postcard")])
    assert old_photos.download_order(old).index.tolist() == [3, 2, 1, 0, 4]


def test_download_order_breaks_ties_by_date():
    old = todo_table([dict(date_mid=1950.0), dict(date_mid=1900.0), dict(date_mid=1925.0)])
    assert old_photos.download_order(old).index.tolist() == [1, 2, 0]


@pytest.fixture()
def fake_downloads(monkeypatch):
    """Fake client, bucket and ``fetch_old_photo``: records ``(image, commons)`` per call, answers from ``results``."""
    state = SimpleNamespace(calls=[], results={}, clients=[])

    def fake_commons(**kwargs):
        client = FakeCommons(**kwargs)
        state.clients.append(client)
        return client

    def fake_fetch(api, bucket, row, dest, commons=True):
        state.calls.append((row.image, commons))
        return state.results.get(row.image, False)

    monkeypatch.setattr(old_photos, "Commons", fake_commons)
    monkeypatch.setattr(old_photos.s3, "MegaScenesBucket", FakeBucket)
    monkeypatch.setattr(old_photos, "fetch_old_photo", fake_fetch)
    return state


def test_download_all_reports_which_photos_are_on_disk(tmp_path, fake_downloads):
    old = todo_table([dict(), dict(), dict()]).set_index(pd.Index([10, 11, 12]))
    fake_downloads.results = {"images/0.jpg": True, "images/2.jpg": True}
    ok = old_photos.download_all(old, tmp_path)
    assert ok.to_dict() == {10: True, 11: False, 12: True}


def test_download_all_fetches_in_download_order(tmp_path, fake_downloads):
    old = todo_table([dict(era="late"), dict(bucket_path="commons/x.jpg")])
    old_photos.download_all(old, tmp_path)
    assert [image for image, _ in fake_downloads.calls] == ["images/1.jpg", "images/0.jpg"]


def test_download_all_uses_a_commons_client_with_two_retries(tmp_path, fake_downloads):
    old_photos.download_all(todo_table([dict()]), tmp_path)
    assert fake_downloads.clients[0].kwargs == {"retries": 2}


def test_download_all_without_commons_never_asks_commons(tmp_path, fake_downloads):
    old_photos.download_all(todo_table([dict(), dict()]), tmp_path, commons=False)
    assert [commons for _, commons in fake_downloads.calls] == [False, False]


def test_download_all_stops_asking_commons_once_the_breaker_opens(tmp_path, fake_downloads):
    breaker = old_photos.Breaker(limit=2)
    old_photos.download_all(todo_table([dict(), dict(), dict()]), tmp_path, breaker=breaker)
    assert [commons for _, commons in fake_downloads.calls] == [True, True, False]
    assert breaker.open


def test_download_all_does_not_count_bucket_or_cached_files_against_the_breaker(tmp_path, fake_downloads):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "1.jpg").write_bytes(b"cached")
    old = todo_table([dict(bucket_path="commons/x.jpg"), dict(), dict()])
    breaker = old_photos.Breaker(limit=2)
    old_photos.download_all(old, tmp_path, breaker=breaker)
    assert breaker.failures == 1                               # only images/2.jpg needed Commons


def test_download_all_with_an_open_breaker_only_takes_free_files(tmp_path, fake_downloads):
    breaker = old_photos.Breaker(limit=1)
    breaker.failures = 1
    old_photos.download_all(todo_table([dict(), dict()]), tmp_path, breaker=breaker)
    assert [commons for _, commons in fake_downloads.calls] == [False, False]


def test_download_all_prints_progress_every_50_files(tmp_path, fake_downloads, capsys):
    fake_downloads.results = {f"images/{i}.jpg": True for i in range(50)}
    old_photos.download_all(todo_table([dict() for _ in range(50)]), tmp_path)
    assert "50/50 (50 on disk)" in capsys.readouterr().out


# --- download_lock ------------------------------------------------------------------------------------------------
def test_download_lock_holds_an_exclusive_lock_and_releases_it(tmp_path, monkeypatch):
    out = tmp_path / "iconic"
    monkeypatch.setattr(old_photos, "OUT", out)
    with old_photos.download_lock():
        with open(out / ".download.lock") as other, pytest.raises(BlockingIOError):
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(out / ".download.lock") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)      # free again
        fcntl.flock(other, fcntl.LOCK_UN)


# --- main ---------------------------------------------------------------------------------------------------------
@pytest.fixture()
def harvested(tmp_path, monkeypatch):
    """One harvested place (scene 1, old window to 1960) and one not harvested (scene 2) under ``tmp_path``."""
    out = tmp_path / "iconic"
    folder = out / "1"
    folder.mkdir(parents=True)
    pd.DataFrame([file_row(1, date_hi=1925.0, date_mid=1922.5, categories=["Stari Most in the 1920s"]),
                  file_row(2, date_hi=1975.0, date_mid=1974.0, in_megascenes=True),
                  file_row(3, date_hi=2015.0, date_mid=2015.0)]).to_parquet(folder / "files.parquet", index=False)
    one, two = place(scene_id=1), place(scene_id=2)
    monkeypatch.setattr(old_photos, "OUT", out)
    monkeypatch.setattr(old_photos, "PLACES", [one, two])
    monkeypatch.setattr(old_photos, "BY_ID", {1: one, 2: two})
    calls = []
    monkeypatch.setattr(old_photos, "download_all",
                        lambda todo, folder, commons=True, breaker=None: calls.append((todo, folder, commons, breaker)))
    return SimpleNamespace(out=out, folder=folder, calls=calls)


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["old_photos.py", *args])
    old_photos.main()


def test_main_reports_places_that_are_not_harvested_yet(harvested, monkeypatch, capsys):
    run_main(monkeypatch, "--place", "2")
    assert "Some scene: not harvested yet" in capsys.readouterr().out
    assert not (harvested.out / "2").exists()


def test_main_writes_the_selected_old_photos_with_whether_they_are_on_disk(harvested, monkeypatch):
    (harvested.folder / "images").mkdir()
    (harvested.folder / "images" / "1.jpg").write_bytes(b"jpeg")
    run_main(monkeypatch, "--place", "1", "--no-download")
    old = pd.read_parquet(harvested.folder / "old_photos.parquet").set_index("pageid")
    assert old.downloaded.to_dict() == {1: True, 2: False}
    assert old.era.to_dict() == {1: "main", 2: "late"}


def test_main_with_no_download_does_not_download(harvested, monkeypatch):
    run_main(monkeypatch, "--no-download")
    assert harvested.calls == []


def test_main_downloads_every_old_photo_from_commons_by_default(harvested, monkeypatch):
    run_main(monkeypatch, "--place", "1")
    (todo, folder, commons, breaker), = harvested.calls
    assert sorted(todo.pageid) == [1, 2] and folder == harvested.folder and commons is True
    assert isinstance(breaker, old_photos.Breaker)


def test_main_with_bucket_only_does_not_ask_commons(harvested, monkeypatch):
    run_main(monkeypatch, "--place", "1", "--bucket-only")
    assert harvested.calls[0][2] is False


def test_main_with_main_only_downloads_only_the_old_window(harvested, monkeypatch):
    run_main(monkeypatch, "--place", "1", "--main-only")
    assert harvested.calls[0][0].pageid.tolist() == [1]


def test_main_without_place_goes_through_every_place(harvested, monkeypatch, capsys):
    run_main(monkeypatch, "--no-download")
    printed = capsys.readouterr().out
    assert "Some scene: 2 old (1 by 1960" in printed and "not harvested yet" in printed


def test_main_rejects_an_unknown_place_id(harvested, monkeypatch):
    with pytest.raises(KeyError):
        run_main(monkeypatch, "--place", "99")


def test_main_rejects_a_place_id_that_is_not_a_number(harvested, monkeypatch):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--place", "Stari_Most")


# --- import side effect -------------------------------------------------------------------------------------------
def test_the_script_uses_a_generic_user_agent_for_the_bucket():
    assert SCRIPT_USER_AGENT == "research-data-client/0.1" != PACKAGE_USER_AGENT
