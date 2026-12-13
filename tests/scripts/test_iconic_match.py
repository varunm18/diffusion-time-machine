"""Unit tests for ``scripts/iconic/match.py``: matching each place's old photos to its modern posed photos.

Covered, on hand-built tables and tiny images under ``tmp_path`` (the output folder is redirected there), with no
network, GPU or model weights (a fake ``transformers`` stands in for DINOv2, a fake bucket for MegaScenes, and a
colour-based fake embedder for the matching):

* ``Embedder``: loads its processor and model from the DINOv2 snapshot, batches, L2-normalizes the CLS token, and
  returns an empty ``(0, 1024)`` array for no images;
* ``scene_poses``: the census poses table, else the place's own cached table, else every model read from the bucket;
* ``modern_posed``: real photos from 2005 on, posed in the scene's largest model and listed in the scene's image
  index, with their bucket path and cached image name;
* ``fetch_modern`` (cache, EXIF orientation, shrinking to 768 px, broken or missing files) and ``load_images``;
* ``match_place``: the files it writes (``modern.parquet``, ``embeddings.npz``, ``matches.parquet`` with the three
  best matches and whether each old photo is posed), and which photos it leaves out;
* ``main``: ``--place`` handling and skipping places without ``old_photos.parquet``;
* the generic User-Agent set on import.

Runs in the project's environment (``.venv``: torch, PIL, pandas). The script looks up the cluster's DINOv2-large
snapshot folder when it is imported (no weights are read), so the file is skipped where that folder is absent.
``scripts/iconic`` is put on the import path because the script imports its sibling ``places`` module by name.
"""
from __future__ import annotations

import hashlib
import io
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from tests.helpers import REPO, load_script

SNAPSHOTS = Path("/fs/nexus-projects/wildnvs/liger/weights/hf/hub/models--facebook--dinov2-large/snapshots")
if not SNAPSHOTS.is_dir() or not any(SNAPSHOTS.iterdir()):
    pytest.skip("match.py looks up the cluster's DINOv2-large snapshot folder on import", allow_module_level=True)

ICONIC = str(REPO / "scripts" / "iconic")
if ICONIC not in sys.path:
    sys.path.insert(0, ICONIC)

match = load_script("iconic/match")
SCRIPT_USER_AGENT = match.s3.USER_AGENT     # what the import set (tests/conftest.py resets it before each test)
places = load_script("iconic/places")

from timemachine.config import DataPaths  # noqa: E402

SID = 537
PLACE = places.Place(SID, "Stari_Most", "Stari Most", categories=[], searches=[])


# --- helpers ------------------------------------------------------------------------------------------------------
def solid(color, size=(8, 8)) -> Image.Image:
    return Image.new("RGB", size, color)


def jpeg_bytes(size=(40, 20), orientation: int | None = None) -> bytes:
    buffer = io.BytesIO()
    if orientation is None:
        solid((10, 120, 200), size).save(buffer, "JPEG")
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        solid((10, 120, 200), size).save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


class FakeBucket:
    def __init__(self, data: bytes | Exception = b""):
        self.data, self.keys = data, []

    def get(self, key):
        self.keys.append(key)
        if isinstance(self.data, Exception):
            raise self.data
        return self.data


@pytest.fixture()
def out(tmp_path, monkeypatch):
    folder = tmp_path / "iconic"
    monkeypatch.setattr(match, "OUT", folder)
    return folder


# --- Embedder -----------------------------------------------------------------------------------------------------
class FakeBatch(dict):
    def to(self, device):
        self.device = device
        return self


class FakeProcessor:
    """Each image becomes its mean colour (a 3-vector), as ``pixel_values``."""

    loaded_from = None

    @classmethod
    def from_pretrained(cls, path):
        cls.loaded_from = path
        return cls()

    def __call__(self, images, return_tensors):
        assert return_tensors == "pt"
        colours = [np.asarray(im, dtype=np.float32).reshape(-1, 3).mean(0) for im in images]
        return FakeBatch(pixel_values=torch.tensor(np.stack(colours)))


class FakeModel:
    """Token 0 (CLS) of ``last_hidden_state`` is the input colour; token 1 is noise the embedder must ignore."""

    loaded_from = None

    def __init__(self):
        self.device, self.calls, self.training = None, 0, True

    @classmethod
    def from_pretrained(cls, path):
        cls.loaded_from = path
        cls.instance = cls()
        return cls.instance

    def eval(self):
        self.training = False
        return self

    def to(self, device):
        self.device = device
        return self

    def __call__(self, pixel_values):
        self.calls += 1
        return SimpleNamespace(last_hidden_state=torch.stack([pixel_values, torch.full_like(pixel_values, 7.0)], 1))


@pytest.fixture()
def fake_transformers(monkeypatch):
    module = types.ModuleType("transformers")
    module.AutoImageProcessor, module.AutoModel = FakeProcessor, FakeModel
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module


def test_embedder_loads_processor_and_model_from_the_dinov2_snapshot(fake_transformers):
    embedder = match.Embedder("cpu")
    assert FakeProcessor.loaded_from == match.DINO and FakeModel.loaded_from == match.DINO
    assert embedder.model.device == "cpu" and not embedder.model.training


def test_embedder_returns_the_l2_normalized_cls_token(fake_transformers):
    features = match.Embedder("cpu")([solid((30, 40, 0)), solid((0, 0, 9))])
    np.testing.assert_allclose(features, [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]], atol=1e-6)


def test_embedder_runs_the_model_once_per_batch(fake_transformers):
    embedder = match.Embedder("cpu")
    features = embedder([solid((i + 1, 0, 0)) for i in range(5)], batch=2)
    assert FakeModel.instance.calls == 3 and features.shape == (5, 3)


def test_embedder_of_no_images_is_an_empty_1024_wide_array(fake_transformers):
    features = match.Embedder("cpu")([])
    assert features.shape == (0, 1024) and features.dtype == np.float32


def test_embedder_picks_a_device_when_none_is_given(fake_transformers):
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert match.Embedder().model.device == expected


# --- scene_poses --------------------------------------------------------------------------------------------------
def poses_table(rows: list[tuple[int, str]]) -> pd.DataFrame:
    return pd.DataFrame({"model": pd.Series([m for m, _ in rows], dtype="int64"),
                         "file_key": pd.Series([k for _, k in rows], dtype=object)})


def test_scene_poses_returns_the_census_poses_table(tmp_path, out):
    paths = DataPaths(root=tmp_path)
    write_parquet(paths.poses_table(SID), poses_table([(0, "a.jpg"), (1, "b.jpg")]))
    bucket = FakeBucket(RuntimeError("no bucket access expected"))
    assert match.scene_poses(paths, bucket, PLACE).file_key.tolist() == ["a.jpg", "b.jpg"]
    assert bucket.keys == []


def test_scene_poses_falls_back_to_the_places_own_table_when_the_census_one_is_empty(tmp_path, out):
    paths = DataPaths(root=tmp_path)
    write_parquet(paths.poses_table(SID), poses_table([]))
    write_parquet(out / str(SID) / "poses.parquet", poses_table([(0, "own.jpg")]))
    assert match.scene_poses(paths, FakeBucket(), PLACE).file_key.tolist() == ["own.jpg"]


def test_scene_poses_reads_every_model_from_the_bucket_and_caches_them(tmp_path, out, monkeypatch, capsys):
    paths = DataPaths(root=tmp_path)
    write_parquet(paths.poses_table(SID), poses_table([]))
    write_parquet(paths.scene_table, pd.DataFrame({"scene_id": [1, SID], "n_models": [5, 2]}))
    (out / str(SID)).mkdir(parents=True)
    calls = []

    def fake_load_model(bucket, paths_, scene_id, model):
        calls.append((scene_id, model))
        return poses_table([(model, f"m{model}.jpg")])

    monkeypatch.setattr(match, "load_model", fake_load_model)
    poses = match.scene_poses(paths, FakeBucket(), PLACE)
    assert calls == [(SID, 0), (SID, 1)]
    assert poses.file_key.tolist() == ["m0.jpg", "m1.jpg"] and poses.index.tolist() == [0, 1]
    cached = pd.read_parquet(out / str(SID) / "poses.parquet")
    assert cached.to_dict("list") == {"model": [0, 1], "file_key": ["m0.jpg", "m1.jpg"]}
    assert "read 2 models from the bucket (2 images)" in capsys.readouterr().out


# --- modern_posed -------------------------------------------------------------------------------------------------
@pytest.fixture()
def scene_tables(tmp_path):
    """Scene 537: model 0 is the largest; dates and image index for its files (and some that must be dropped)."""
    paths = DataPaths(root=tmp_path)
    poses = poses_table([(0, "Old_Bridge.jpg"), (0, "early.jpg"), (0, "card.jpg"), (0, "unindexed.jpg"),
                         (0, "edge.jpg"), (0, "Old_Bridge.jpg"), (1, "other_model.jpg"), (1, "other2.jpg")])
    dates = pd.DataFrame({
        "file_key": ["Old_Bridge.jpg", "early.jpg", "card.jpg", "unindexed.jpg", "edge.jpg", "other_model.jpg"],
        "medium": ["photo", "photo", "postcard", "photo", "photo", "photo"],
        "date_lo": [2010.0, 2004.0, 2010.0, 2010.0, 2005.0, 2010.0],
        "date_hi": [2010.9, 2004.9, 2010.9, 2010.9, 2005.9, 2010.9],
        "date_mid": [2010.5, 2004.5, 2010.5, 2010.5, 2005.5, 2010.5],
    })
    write_parquet(paths.dates_table(SID), dates)
    index = pd.DataFrame({
        "cat": ["Stari_Most", "Stari_Most", "Stari_Most", "Stari_Most", "Stari_Most", "Stari_Most", "Elsewhere"],
        "image": ["commons/Stari Most/0/pictures/Old Bridge.jpg", "commons/Mostar/0/pictures/Old Bridge.jpg",
                  "commons/Stari Most/0/pictures/early.jpg", "commons/Stari Most/0/pictures/card.jpg",
                  "commons/Stari Most/0/pictures/edge.jpg", "commons/Stari Most/0/pictures/other_model.jpg",
                  "commons/Elsewhere/0/pictures/unindexed.jpg"],
        "image_name": ["Old Bridge.jpg", "Old Bridge.jpg", "early.jpg", "card.jpg", "edge.jpg", "other_model.jpg",
                       "unindexed.jpg"],
    })
    write_parquet(paths.images_index, index)
    return paths, poses


def test_modern_posed_keeps_photos_from_2005_on_in_the_largest_model_listed_in_the_scenes_index(scene_tables):
    paths, poses = scene_tables
    modern = match.modern_posed(paths, PLACE, poses)
    assert modern.file_key.tolist() == ["Old_Bridge.jpg", "edge.jpg"]


def test_modern_posed_gives_the_bucket_path_of_the_first_index_entry(scene_tables):
    modern = match.modern_posed(scene_tables[0], PLACE, scene_tables[1])
    assert modern.bucket_path.tolist() == ["commons/Stari Most/0/pictures/Old Bridge.jpg",
                                           "commons/Stari Most/0/pictures/edge.jpg"]


def test_modern_posed_names_cached_images_by_a_hash_of_the_file_key(scene_tables):
    modern = match.modern_posed(scene_tables[0], PLACE, scene_tables[1])
    digest = hashlib.sha1(b"Old_Bridge.jpg").hexdigest()[:16]
    assert modern.image.iloc[0] == f"modern/{digest}.jpg"


def test_modern_posed_records_the_largest_model_and_the_dates(scene_tables):
    modern = match.modern_posed(scene_tables[0], PLACE, scene_tables[1])
    assert list(modern.columns) == ["file_key", "bucket_path", "model", "date_lo", "date_hi", "date_mid", "image"]
    assert modern.model.tolist() == [0, 0] and modern.date_mid.tolist() == [2010.5, 2005.5]
    assert modern.index.tolist() == [0, 1]


def test_modern_posed_counts_a_models_size_in_distinct_files(scene_tables):
    paths, _ = scene_tables
    poses = poses_table([(0, "Old_Bridge.jpg")] * 5 + [(1, "Old_Bridge.jpg"), (1, "edge.jpg")])
    assert match.modern_posed(paths, PLACE, poses).model.unique().tolist() == [1]


# --- fetch_modern / load_images -----------------------------------------------------------------------------------
def test_fetch_modern_takes_a_cached_image_without_asking_the_bucket(tmp_path):
    dest = tmp_path / "modern" / "x.jpg"
    dest.parent.mkdir()
    solid((1, 2, 3), (10, 5)).save(dest)
    bucket = FakeBucket(RuntimeError("no bucket access expected"))
    image = match.fetch_modern(bucket, SID, "commons/x.jpg", dest)
    assert image.size == (10, 5) and image.mode == "RGB" and bucket.keys == []


def test_fetch_modern_downloads_uprights_shrinks_and_caches_a_photo(tmp_path):
    dest = tmp_path / "modern" / "x.jpg"
    bucket = FakeBucket(jpeg_bytes(size=(1600, 800), orientation=6))
    image = match.fetch_modern(bucket, SID, "commons/Stari Most/0/pictures/A B.jpg", dest)
    assert bucket.keys == ["images/000/537/commons/Stari_Most/0/pictures/A_B.jpg"]
    assert image.size == (match.SIDE // 2, match.SIDE)        # rotated to portrait, longest side 768
    with Image.open(dest) as saved:
        assert saved.size == image.size


@pytest.mark.parametrize("data", [FileNotFoundError("gone"), b"not an image"])
def test_fetch_modern_returns_none_for_a_missing_or_broken_photo(tmp_path, data):
    dest = tmp_path / "modern" / "x.jpg"
    assert match.fetch_modern(FakeBucket(data), SID, "commons/x.jpg", dest) is None
    assert not dest.exists()


def test_load_images_keeps_the_order_and_gives_none_for_missing_or_broken_files(tmp_path):
    solid((255, 0, 0)).save(tmp_path / "a.png")
    (tmp_path / "broken.jpg").write_bytes(b"nope")
    solid((0, 255, 0)).convert("L").save(tmp_path / "grey.png")
    images = match.load_images(tmp_path, ["a.png", "missing.jpg", "broken.jpg", "grey.png"])
    assert [im is None for im in images] == [False, True, True, False]
    assert images[0].getpixel((0, 0)) == (255, 0, 0) and images[3].mode == "RGB"


def test_load_images_of_no_paths_is_empty(tmp_path):
    assert match.load_images(tmp_path, []) == []


# --- match_place --------------------------------------------------------------------------------------------------
MODERN_COLOURS = {"m1": (255, 0, 0), "m2": (0, 255, 0), "m3": (0, 0, 255), "m4": None}   # m4 fails to download


def colour_embed(images):
    """Unit mean colour of each image: cosine similarity between colours stands in for DINOv2's."""
    colours = np.stack([np.asarray(im, dtype=np.float64).reshape(-1, 3).mean(0) for im in images])
    return colours / np.linalg.norm(colours, axis=1, keepdims=True)


@pytest.fixture()
def place_folder(out, monkeypatch, capsys):
    """Four old photos (two usable), four modern ones (three fetchable); scene_poses / modern_posed faked."""
    folder = out / str(SID)
    (folder / "images").mkdir(parents=True)
    old = pd.DataFrame({
        "file_key": ["old_a", "old_b", "old_c", "old_d"],
        "downloaded": [True, True, False, True],
        "image": ["images/a.png", "images/b.png", "images/c.png", "images/d.png"],     # d.png is never written
        "era": ["main", "main", "main", "main"],
        "kind": ["photo", "postcard", "photo", "photo"],
    })
    old.to_parquet(folder / "old_photos.parquet", index=False)
    solid((255, 100, 0)).save(folder / "images" / "a.png")    # closest to m1, then m2, then m3
    solid((0, 200, 60)).save(folder / "images" / "b.png")     # closest to m2, then m3, then m1
    solid((255, 255, 255)).save(folder / "images" / "c.png")
    poses = poses_table([(0, "m1"), (0, "m2"), (0, "m3"), (0, "old_a"), (1, "old_b")])
    modern = pd.DataFrame({"file_key": list(MODERN_COLOURS), "bucket_path": [f"commons/{k}.jpg" for k in MODERN_COLOURS],
                           "model": 0, "date_lo": 2010.0, "date_hi": 2010.9,
                           "date_mid": [2010.0, 2011.0, 2012.0, 2013.0],
                           "image": [f"modern/{k}.jpg" for k in MODERN_COLOURS]})
    fetched = []

    def fake_fetch(bucket, sid, bucket_path, dest):
        fetched.append((sid, bucket_path, dest))
        colour = MODERN_COLOURS[bucket_path.split("/")[1][:-4]]
        return None if colour is None else solid(colour)

    monkeypatch.setattr(match, "scene_poses", lambda paths, bucket, place: poses)
    monkeypatch.setattr(match, "modern_posed", lambda paths, place, poses_: modern)
    monkeypatch.setattr(match, "fetch_modern", fake_fetch)
    match.match_place(PLACE, colour_embed, DataPaths(root=out.parent), FakeBucket())
    return SimpleNamespace(folder=folder, fetched=fetched, printed=capsys.readouterr().out)


def test_match_place_fetches_every_modern_photo_into_the_place_folder(place_folder):
    assert sorted(place_folder.fetched) == [(SID, f"commons/{k}.jpg", place_folder.folder / f"modern/{k}.jpg")
                                            for k in MODERN_COLOURS]


def test_match_place_keeps_only_the_modern_photos_it_could_fetch(place_folder):
    modern = pd.read_parquet(place_folder.folder / "modern.parquet")
    assert modern.file_key.tolist() == ["m1", "m2", "m3"]


def test_match_place_matches_only_downloaded_old_photos_that_load(place_folder):
    matches = pd.read_parquet(place_folder.folder / "matches.parquet")
    assert matches.file_key.tolist() == ["old_a", "old_b"]


def test_match_place_saves_both_sets_of_embeddings_with_their_keys(place_folder):
    with np.load(place_folder.folder / "embeddings.npz", allow_pickle=True) as saved:
        assert saved["old"].shape == (2, 3) and saved["modern"].shape == (3, 3)
        assert saved["old_keys"].tolist() == ["old_a", "old_b"]
        assert saved["modern_keys"].tolist() == ["m1", "m2", "m3"]


def test_match_place_records_the_three_best_modern_matches_in_order(place_folder):
    matches = pd.read_parquet(place_folder.folder / "matches.parquet").set_index("file_key")
    assert matches.loc["old_a", ["match_key", "match_key_2", "match_key_3"]].tolist() == ["m1", "m2", "m3"]
    assert matches.loc["old_b", ["match_key", "match_key_2", "match_key_3"]].tolist() == ["m2", "m3", "m1"]
    assert matches.loc["old_a", ["match_image", "match_year"]].tolist() == ["modern/m1.jpg", 2010.0]
    assert matches.loc["old_b", ["match_image_3", "match_year_3"]].tolist() == ["modern/m1.jpg", 2010.0]


def test_match_place_records_cosine_similarities_rounded_to_four_digits(place_folder):
    matches = pd.read_parquet(place_folder.folder / "matches.parquet").set_index("file_key")
    a = np.array([255.0, 100.0, 0.0])
    assert matches.loc["old_a", "similarity"] == round(255 / np.linalg.norm(a), 4)
    assert matches.loc["old_a", "similarity_2"] == round(100 / np.linalg.norm(a), 4)
    assert matches.loc["old_a", "similarity_3"] == 0.0


def test_match_place_marks_old_photos_posed_in_the_scene_and_in_its_largest_model(place_folder):
    matches = pd.read_parquet(place_folder.folder / "matches.parquet").set_index("file_key")
    assert matches.posed_in_scene.to_dict() == {"old_a": True, "old_b": True}
    assert matches.posed_in_largest.to_dict() == {"old_a": True, "old_b": False}


def test_match_place_reports_main_era_photo_matches(place_folder):
    printed = place_folder.printed
    assert "Stari Most: 2 old photos, 3 modern posed photos (model 0)" in printed
    assert "main-era photos matched: 1 at 0.6, 1 at 0.5 (of 1)" in printed     # old_b is a postcard


# --- main ---------------------------------------------------------------------------------------------------------
@pytest.fixture()
def main_env(out, monkeypatch):
    one = places.Place(1, "One", "Place one", categories=[], searches=[])
    two = places.Place(2, "Two", "Place two", categories=[], searches=[])
    for place in (one, two):
        (out / str(place.scene_id)).mkdir(parents=True)
        pd.DataFrame({"file_key": ["x"]}).to_parquet(out / str(place.scene_id) / "old_photos.parquet")
    three = places.Place(3, "Three", "Place three", categories=[], searches=[])     # never harvested
    monkeypatch.setattr(match, "PLACES", [one, two, three])
    monkeypatch.setattr(match, "BY_ID", {1: one, 2: two, 3: three})
    monkeypatch.setattr(match, "Embedder", lambda: "embedder")
    monkeypatch.setattr(match.s3, "MegaScenesBucket", FakeBucket)
    calls = []
    monkeypatch.setattr(match, "match_place", lambda place, embed, paths, bucket: calls.append((place.scene_id, embed)))
    return calls


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["match.py", *args])
    match.main()


def test_main_matches_every_place_with_old_photos_and_skips_the_rest(main_env, monkeypatch, capsys):
    run_main(monkeypatch)
    assert main_env == [(1, "embedder"), (2, "embedder")]
    assert "Place three: no old_photos.parquet, skipped" in capsys.readouterr().out


def test_main_matches_only_the_places_asked_for_in_the_order_given(main_env, monkeypatch):
    run_main(monkeypatch, "--place", "2", "--place", "1")
    assert [sid for sid, _ in main_env] == [2, 1]


def test_main_rejects_an_unknown_place_id(main_env, monkeypatch):
    with pytest.raises(KeyError):
        run_main(monkeypatch, "--place", "99")


# --- import side effect -------------------------------------------------------------------------------------------
def test_the_script_uses_a_generic_user_agent_for_the_bucket():
    assert SCRIPT_USER_AGENT == "research-data-client/0.1"
