"""Unit tests for ``scripts/data/build_scene_dataset.py`` (posed + dated views of one COLMAP model, with images).

Covered, through ``main`` with every library call replaced by a fake: the required ``--scene``; the default
COLMAP model (most pre-1970 photos, ties broken by 2000+ photos) and ``--model`` skipping that census;
``--max-modern`` capping the 2000+ views only, reproducibly for a seed, and doing nothing when above the
count; the download arguments and the failed-download note; stereo cards dropped by default and kept with
``--keep-stereo``; ``--vggt-tag`` adding the confident VGGT registrations that are not already views;
the ``views.parquet`` written to the dataset folder; the sampling dataset and previews built from it; and
an unknown scene name. The scene table and the VGGT registrations are tiny parquet files under
``tmp_path``. No network, no images.

Runs in the core environment (``.venv``).
"""
from __future__ import annotations

import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from tests.helpers import load_script
from timemachine.config import DataPaths

build = load_script("data/build_scene_dataset")

SID = 25512


def view_table(n_old: int = 3, n_modern: int = 6) -> pd.DataFrame:
    """What ``build_view_table`` returns: COLMAP views of two eras with image and camera sizes."""
    n = n_old + n_modern
    return pd.DataFrame({
        "file_key": [f"old_{i}" for i in range(n_old)] + [f"new_{i}" for i in range(n_modern)],
        "era": ["1900-1944"] * n_old + ["2000+"] * n_modern,
        "pose_source": "megascenes_colmap",
        "is_monochrome": [True] * n_old + [False] * n_modern,
        "image_width": 400, "image_height": 300, "camera_width": 800, "camera_height": 600,
    })


class World:
    """Recording fakes for the library calls ``main`` makes."""

    def __init__(self, paths: DataPaths):
        self.paths = paths
        self.census_calls = 0
        self.view_table_args = None
        self.download_args = None
        self.stereo = set()            # file keys the stereo detector flags
        self.stereo_calls = 0
        self.confident_args = None
        self.dataset_args = None
        self.preview_dir = None
        self.failed: list[str] = []

    def load_scene(self, paths, sid):
        return ("files of", sid)

    def model_census(self, files, name):
        self.census_calls += 1
        return pd.DataFrame({"model": [0, 1, 2], "pre-1970": [5, 9, 9], "2000+": [900, 10, 40]})

    def build_view_table(self, paths, sid, model):
        self.view_table_args = (sid, model)
        return view_table()

    def download_view_images(self, bucket, paths, views, max_side, workers):
        self.download_args = (bucket, max_side, workers, len(views))
        views = views.copy()
        views.attrs["failed"] = self.failed
        return views

    def likely_stereo_cards(self, views):
        self.stereo_calls += 1
        return views["file_key"].isin(self.stereo)

    def confident_registrations(self, registered, max_center_spread):
        self.confident_args = (len(registered), max_center_spread)
        return registered[registered["confident"]].drop(columns="confident")

    def dataset(self, views, config, seed):
        self.dataset_args = (len(views), config.old_target_fraction, seed)
        return SimpleNamespace(anchors=list(range(len(views))), config=SimpleNamespace(n_views=8))

    def save_sample_previews(self, dataset, folder):
        self.preview_dir = folder
        return [folder / "sample_0.jpg"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    paths = DataPaths(tmp_path)
    paths.tables.mkdir(parents=True)
    pd.DataFrame({"scene_id": [SID, 7], "scene": ["Notre_Dame", "Other"]}).to_parquet(paths.scene_table)
    w = World(paths)
    monkeypatch.setattr(build, "DataPaths", lambda: paths)
    monkeypatch.setattr(build, "MegaScenesBucket", lambda: "bucket")
    monkeypatch.setattr(build, "load_scene", w.load_scene)
    monkeypatch.setattr(build, "model_census", w.model_census)
    monkeypatch.setattr(build, "build_view_table", w.build_view_table)
    monkeypatch.setattr(build, "download_view_images", w.download_view_images)
    monkeypatch.setattr(build, "likely_stereo_cards", w.likely_stereo_cards)
    monkeypatch.setattr(build, "confident_registrations", w.confident_registrations)
    monkeypatch.setattr(build, "DatedViewsDataset", w.dataset)
    monkeypatch.setattr(build, "save_sample_previews", w.save_sample_previews)
    return w


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["build_scene_dataset.py", *argv])
    build.main()


def written(world: World, model: int) -> pd.DataFrame:
    return pd.read_parquet(world.paths.dataset_dir(SID, model) / "views.parquet")


def test_the_scene_is_required(world, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch)


def test_the_default_model_has_the_most_old_photos_with_ties_broken_by_modern_ones(world, monkeypatch):
    run(monkeypatch, "--scene", "Notre_Dame")
    assert world.census_calls == 1
    assert world.view_table_args == (SID, 2)          # models 1 and 2 both have 9 old photos; 2 has more 2000+


def test_an_explicit_model_skips_the_census(world, monkeypatch):
    run(monkeypatch, "--scene", str(SID), "--model", "0")
    assert world.census_calls == 0
    assert world.view_table_args == (SID, 0)
    assert len(written(world, 0)) == 9


def test_max_modern_caps_only_the_modern_views(world, monkeypatch):
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0", "--max-modern", "2")
    views = written(world, 0)
    assert views["era"].value_counts().to_dict() == {"1900-1944": 3, "2000+": 2}
    assert world.download_args[3] == 5                 # only the kept views are downloaded


def test_the_modern_subset_is_the_same_for_the_same_seed(world, monkeypatch):
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0", "--max-modern", "3", "--seed", "4")
    first = written(world, 0)["file_key"].tolist()
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0", "--max-modern", "3", "--seed", "4")
    assert written(world, 0)["file_key"].tolist() == first


def test_max_modern_above_the_modern_count_keeps_every_view(world, monkeypatch):
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0", "--max-modern", "100")
    assert len(written(world, 0)) == 9


def test_images_are_downloaded_with_the_requested_side_and_workers(world, monkeypatch):
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0", "--max-side", "512", "--workers", "2")
    assert world.download_args == ("bucket", 512, 2, 9)


def test_failed_downloads_are_reported(world, monkeypatch, capsys):
    world.failed = ["old_9", "new_9"]
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0")
    assert "2 images failed to download (skipped)" in capsys.readouterr().out


def test_likely_stereo_cards_are_dropped_by_default(world, monkeypatch):
    world.stereo = {"old_1"}
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0")
    assert "old_1" not in written(world, 0)["file_key"].tolist()
    assert len(written(world, 0)) == 8


def test_keep_stereo_keeps_them_without_running_the_detector(world, monkeypatch):
    world.stereo = {"old_1"}
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0", "--keep-stereo")
    assert world.stereo_calls == 0
    assert len(written(world, 0)) == 9


def test_vggt_tag_adds_confident_registrations_that_are_not_already_views(world, monkeypatch):
    folder = world.paths.posing_dir(SID, 0)
    folder.mkdir(parents=True)
    registered = view_table(n_old=3, n_modern=0).assign(pose_source="vggt_omega")
    registered["file_key"] = ["old_0", "vggt_a", "vggt_b"]       # old_0 is already a COLMAP view
    registered["confident"] = [True, True, False]
    registered.to_parquet(folder / "register_v2_views.parquet")
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "0", "--vggt-tag", "v2", "--max-center-spread", "0.3")
    views = written(world, 0)
    assert world.confident_args == (3, 0.3)
    assert views["file_key"].tolist().count("old_0") == 1
    assert views.loc[views["file_key"] == "vggt_a", "pose_source"].tolist() == ["vggt_omega"]
    assert "vggt_b" not in views["file_key"].tolist()


def test_the_dataset_and_its_previews_are_built_from_the_written_views(world, monkeypatch, capsys):
    run(monkeypatch, "--scene", "Notre_Dame", "--model", "1", "--seed", "5")
    assert world.dataset_args == (9, 0.5, 5)
    assert world.preview_dir == world.paths.dataset_dir(SID, 1) / "previews"
    out = capsys.readouterr().out
    assert "9 views can anchor a sample of 8 views" in out
    assert "max aspect mismatch between cached image and COLMAP camera: 0.0000" in out


def test_an_unknown_scene_fails(world, monkeypatch):
    with pytest.raises(KeyError, match="Unknown scenes"):
        run(monkeypatch, "--scene", "Atlantis")
