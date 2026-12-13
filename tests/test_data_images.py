"""Unit tests for ``timemachine.data.images``: the local, resized image cache and its colour statistics.

Images are tiny PIL images encoded in memory; the bucket is a ``MegaScenesBucket`` whose ``get`` serves them
from a dict (no network); the cache lives in ``tmp_path``. Covered (beyond the toned-print case in
``tests/test_data.py``):

* ``local_image_path``: ``<root>/images/<scene folder>/<safe file key>.jpg``;
* ``color_stats``: saturation of grey and saturated images, zero chroma spread for flat or toned images,
  any input mode;
* ``fetch_image``: download by the bucket key of the index path, conversion to RGB, downscaling to
  ``max_side`` with the aspect ratio kept, an atomic JPEG write, cache hits without requests, and the
  returned statistics;
* ``download_view_images``: image columns added, ``is_monochrome`` from ``MONOCHROME_CHROMA``, failed images
  dropped and listed in ``attrs["failed"]``, including the case where every image (or no image) is fetched.

Runs in the core environment (``.venv``: numpy, pandas, PIL).
"""
import io

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from timemachine.config import DataPaths
from timemachine.data.images import (
    MONOCHROME_CHROMA, color_stats, download_view_images, fetch_image, local_image_path,
)
from timemachine.megascenes.s3 import MegaScenesBucket, image_key

SCENE = 110925
IMAGE_COLUMNS = ["image_path", "image_width", "image_height", "saturation", "chroma_minor"]


def encode(image: Image.Image, fmt: str = "PNG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def noise(size=(40, 30), seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def smooth(size=(40, 30)) -> Image.Image:
    """A colour gradient: survives the JPEG cache almost unchanged, unlike noise."""
    x, y = np.meshgrid(np.linspace(0, 1, size[0]), np.linspace(0, 1, size[1]))
    return Image.fromarray((np.stack([x, y, 0.5 + 0 * x], -1) * 255).astype(np.uint8))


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


@pytest.fixture
def paths(tmp_path):
    return DataPaths(root=tmp_path)


# ----------------------------------------------------------------------------- local_image_path
def test_local_image_path_is_a_jpeg_under_the_scene_folder(paths):
    assert local_image_path(paths, SCENE, "A_B.jpg") == paths.root / "images" / "110" / "925" / "A_B.jpg.jpg"


def test_local_image_path_makes_the_file_key_safe_for_the_filesystem(paths):
    path = local_image_path(paths, 7, 'Vue:"Notre-Dame"?.png')
    assert path.parent == paths.root / "images" / "000" / "007"
    assert path.name == "Vue%3A%22Notre-Dame%22%3F.png.jpg"


# ----------------------------------------------------------------------------- color_stats
def test_color_stats_returns_saturation_and_minor_chroma_spread():
    assert set(color_stats(noise())) == {"saturation", "chroma_minor"}


def test_color_stats_of_a_grey_image_has_no_saturation_and_no_chroma_spread():
    stats = color_stats(Image.new("RGB", (50, 50), (120, 120, 120)))
    assert stats["saturation"] == 0.0 and stats["chroma_minor"] == 0.0


def test_color_stats_of_a_pure_red_image_is_fully_saturated():
    assert color_stats(Image.new("RGB", (20, 20), (255, 0, 0)))["saturation"] == pytest.approx(1.0)


@pytest.mark.parametrize("mode, color", [("L", 90), ("RGBA", (10, 200, 30, 128)), ("P", 3), ("I;16", 1000)])
def test_color_stats_accepts_any_image_mode(mode, color):
    stats = color_stats(Image.new(mode, (16, 16), color))
    assert 0.0 <= stats["saturation"] <= 1.0 and stats["chroma_minor"] >= 0.0


def test_color_stats_tells_random_colour_noise_from_a_monochrome_image():
    gray = Image.fromarray(np.asarray(noise().convert("L")))
    assert color_stats(gray)["chroma_minor"] < MONOCHROME_CHROMA < color_stats(noise())["chroma_minor"]


# ----------------------------------------------------------------------------- fetch_image
INDEX_PATH = "commons/Notre Dame/0/pictures/A B.png"


def test_fetch_image_downloads_by_the_bucket_key_of_the_index_path(paths):
    bucket = DictBucket({image_key(SCENE, INDEX_PATH): encode(noise())})
    fetch_image(bucket, paths, SCENE, "A_B.png", INDEX_PATH)
    assert bucket.requested == ["images/110/925/commons/Notre_Dame/0/pictures/A_B.png"]


def test_fetch_image_caches_an_rgb_jpeg_and_returns_its_statistics(paths):
    image = smooth((40, 30))
    bucket = DictBucket({image_key(SCENE, INDEX_PATH): encode(image)})
    info = fetch_image(bucket, paths, SCENE, "A_B.png", INDEX_PATH)
    dest = local_image_path(paths, SCENE, "A_B.png")
    assert info["file_key"] == "A_B.png" and info["image_path"] == str(dest)
    assert (info["image_width"], info["image_height"]) == (40, 30)
    assert {k: info[k] for k in ("saturation", "chroma_minor")} == color_stats(image)   # of the decoded image
    with Image.open(dest) as cached:
        assert cached.format == "JPEG" and cached.mode == "RGB"
    assert [p.name for p in dest.parent.iterdir()] == [dest.name]   # no leftover ".part" file


@pytest.mark.parametrize("size, max_side, expected", [
    ((400, 300), 100, (100, 75)),
    ((300, 400), 100, (75, 100)),
    ((50, 40), 100, (50, 40)),                                  # never upscaled
])
def test_fetch_image_downscales_to_max_side_keeping_the_aspect_ratio(paths, size, max_side, expected):
    bucket = DictBucket({image_key(SCENE, INDEX_PATH): encode(noise(size))})
    info = fetch_image(bucket, paths, SCENE, "A_B.png", INDEX_PATH, max_side=max_side)
    assert (info["image_width"], info["image_height"]) == expected
    with Image.open(info["image_path"]) as cached:
        assert cached.size == expected


@pytest.mark.parametrize("mode, color", [("L", 128), ("RGBA", (10, 20, 30, 0)), ("P", 5), ("CMYK", (0, 50, 50, 0))])
def test_fetch_image_converts_every_source_mode_to_rgb(paths, mode, color):
    fmt = "JPEG" if mode == "CMYK" else "PNG"
    bucket = DictBucket({image_key(SCENE, INDEX_PATH): encode(Image.new(mode, (12, 10), color), fmt)})
    info = fetch_image(bucket, paths, SCENE, "A_B.png", INDEX_PATH)
    with Image.open(info["image_path"]) as cached:
        assert cached.mode == "RGB" and cached.size == (12, 10)


def test_fetch_image_reads_a_cached_image_without_a_request(paths):
    bucket = DictBucket({image_key(SCENE, INDEX_PATH): encode(smooth((40, 30)))})
    first = fetch_image(bucket, paths, SCENE, "A_B.png", INDEX_PATH)
    empty = DictBucket({})
    again = fetch_image(empty, paths, SCENE, "A_B.png", INDEX_PATH, max_side=10)
    assert empty.requested == []
    assert {k: again[k] for k in ("file_key", "image_path", "image_width", "image_height")} == \
        {k: first[k] for k in ("file_key", "image_path", "image_width", "image_height")}   # cached size wins
    # Statistics are measured on the cached JPEG now, so they match only up to compression.
    assert again["saturation"] == pytest.approx(first["saturation"], abs=0.02)
    assert again["chroma_minor"] == pytest.approx(first["chroma_minor"], rel=0.05)


def test_fetch_image_of_a_missing_image_raises_and_caches_nothing(paths):
    with pytest.raises(FileNotFoundError):
        fetch_image(DictBucket({}), paths, SCENE, "A_B.png", INDEX_PATH)
    assert not (paths.root / "images").exists()


def test_fetch_image_of_undecodable_bytes_raises_and_caches_nothing(paths):
    with pytest.raises(Image.UnidentifiedImageError):
        fetch_image(DictBucket({image_key(SCENE, INDEX_PATH): b"not an image"}), paths, SCENE, "A_B.png", INDEX_PATH)
    assert not (paths.root / "images").exists()


# ----------------------------------------------------------------------------- download_view_images
def view_table(keys: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"scene_id": [SCENE] * len(keys), "file_key": keys,
                         "path": [f"commons/S/0/pictures/{k}" for k in keys], "date_mid": np.arange(len(keys)) + 1900.0})


def serve(images: dict[str, Image.Image]) -> DictBucket:
    return DictBucket({image_key(SCENE, f"commons/S/0/pictures/{k}"): encode(im) for k, im in images.items()})


def test_download_view_images_adds_the_image_columns_to_the_view_table(paths):
    views = view_table(["a.png", "b.png"])
    out = download_view_images(serve({"a.png": noise(seed=1), "b.png": noise(seed=2)}), paths, views, workers=2)
    assert list(out.columns) == [*views.columns, *IMAGE_COLUMNS, "is_monochrome"]
    assert out["file_key"].tolist() == ["a.png", "b.png"] and out["date_mid"].tolist() == [1900.0, 1901.0]
    assert out.attrs["failed"] == []


def test_download_view_images_flags_monochrome_images_by_their_chroma_spread(paths):
    gray = Image.fromarray(np.asarray(noise().convert("L"))).convert("RGB")
    out = download_view_images(serve({"color.png": noise(), "gray.png": gray}), paths,
                               view_table(["color.png", "gray.png"]), workers=1)
    assert out["is_monochrome"].tolist() == [False, True]
    assert (out["is_monochrome"] == (out["chroma_minor"] < MONOCHROME_CHROMA)).all()


def test_download_view_images_drops_and_lists_the_images_that_fail(paths):
    bucket = serve({"a.png": noise()})
    bucket.objects[image_key(SCENE, "commons/S/0/pictures/broken.png")] = b"garbage"
    out = download_view_images(bucket, paths, view_table(["a.png", "missing.png", "broken.png"]), workers=3)
    assert out["file_key"].tolist() == ["a.png"]
    failed = {f["file_key"]: f["error"] for f in out.attrs["failed"]}
    assert set(failed) == {"missing.png", "broken.png"}
    assert failed["missing.png"].startswith("FileNotFoundError(")
    assert failed["broken.png"].startswith("UnidentifiedImageError(")


def test_download_view_images_where_every_image_fails_returns_an_empty_table_listing_the_failures(paths):
    views = view_table(["missing.png"])
    out = download_view_images(DictBucket({}), paths, views, workers=1)
    assert out.empty and [f["file_key"] for f in out.attrs["failed"]] == ["missing.png"]
    assert list(out.columns) == [*views.columns, *IMAGE_COLUMNS, "is_monochrome"]


def test_download_view_images_of_an_empty_view_table_is_empty(paths):
    out = download_view_images(DictBucket({}), paths, view_table(["a.png"]).iloc[:0], workers=1)   # e.g. filtered
    assert out.empty and out.attrs["failed"] == []
