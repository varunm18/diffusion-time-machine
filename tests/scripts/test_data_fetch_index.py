"""Unit tests for ``scripts/data/fetch_index.py`` (step 0: MegaScenes index files and the scene table).

Covered: both bucket metadata files are requested to their local paths, with ``--overwrite`` passed on; the
reconstruction metadata is fetched over HTTP only when missing or with ``--overwrite`` (with the project
User-Agent and a timeout), and an HTTP error stops the run before anything is built; the scene table is
built from the three loaded inputs and written as parquet (its folder created); the printed summary. The
bucket, ``requests.get`` and the index loaders are fakes, so nothing touches the network.

Runs in the core environment (``.venv``).
"""
from __future__ import annotations

import sys

import pandas as pd
import pytest
import requests

from tests.helpers import load_script
from timemachine.config import RECON_METADATA_URL, USER_AGENT, DataPaths

fetch_index = load_script("data/fetch_index")


class FakeBucket:
    def __init__(self):
        self.downloads: list[tuple[str, str, bool]] = []

    def download(self, key, dest, overwrite=False):
        self.downloads.append((key, dest, overwrite))
        return dest


class FakeResponse:
    def __init__(self, content: bytes, status: int = 200):
        self.content, self.status = content, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"{self.status} error")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Fakes for the bucket, HTTP and the index loaders; ``world["get"]`` records every HTTP request."""
    paths = DataPaths(tmp_path)
    paths.megascenes_metadata.mkdir(parents=True)
    bucket = FakeBucket()
    state = {"paths": paths, "bucket": bucket, "get": [], "status": 200, "built_from": None}

    def fake_get(url, headers=None, timeout=None):
        state["get"].append((url, headers, timeout))
        return FakeResponse(b'{"recon": 1}', state["status"])

    def fake_build(index, categories, recon):
        state["built_from"] = (index, categories, recon)
        return pd.DataFrame({"scene_id": [7, 8], "scene": ["Seven", "Eight"]})

    monkeypatch.setattr(fetch_index, "DataPaths", lambda: paths)
    monkeypatch.setattr(fetch_index, "MegaScenesBucket", lambda: bucket)
    monkeypatch.setattr(fetch_index.requests, "get", fake_get)
    monkeypatch.setattr(fetch_index, "load_image_index", lambda path, columns=None: ("index", path, columns))
    monkeypatch.setattr(fetch_index, "load_categories", lambda path: ("categories", path))
    monkeypatch.setattr(fetch_index, "load_recon_metadata", lambda path: ("recon", path))
    monkeypatch.setattr(fetch_index, "build_scene_table", fake_build)
    return state


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["fetch_index.py", *argv])
    fetch_index.main()


def test_both_bucket_metadata_files_are_downloaded_to_their_local_paths(world, monkeypatch):
    run(monkeypatch)
    paths = world["paths"]
    assert world["bucket"].downloads == [
        ("metadata/images_index.parquet", paths.images_index, False),
        ("metadata/categories.json", paths.categories, False),
    ]


def test_overwrite_is_passed_to_the_bucket_downloads(world, monkeypatch):
    run(monkeypatch, "--overwrite")
    assert [overwrite for _, _, overwrite in world["bucket"].downloads] == [True, True]


def test_missing_recon_metadata_is_fetched_with_the_project_user_agent(world, monkeypatch):
    run(monkeypatch)
    assert world["get"] == [(RECON_METADATA_URL, {"User-Agent": USER_AGENT}, 120)]
    assert world["paths"].recon_metadata.read_bytes() == b'{"recon": 1}'


def test_existing_recon_metadata_is_not_fetched_again(world, monkeypatch):
    world["paths"].recon_metadata.write_bytes(b"cached")
    run(monkeypatch)
    assert world["get"] == []
    assert world["paths"].recon_metadata.read_bytes() == b"cached"


def test_overwrite_fetches_existing_recon_metadata_again(world, monkeypatch):
    world["paths"].recon_metadata.write_bytes(b"cached")
    run(monkeypatch, "--overwrite")
    assert len(world["get"]) == 1
    assert world["paths"].recon_metadata.read_bytes() == b'{"recon": 1}'


def test_an_http_error_stops_the_run_before_the_table_is_built(world, monkeypatch):
    world["status"] = 404
    with pytest.raises(requests.HTTPError):
        run(monkeypatch)
    assert world["built_from"] is None
    assert not world["paths"].recon_metadata.exists()


def test_the_scene_table_is_built_from_the_three_loaded_inputs(world, monkeypatch):
    run(monkeypatch)
    paths = world["paths"]
    assert world["built_from"] == (("index", paths.images_index, ["cat", "subcat"]),
                                   ("categories", paths.categories), ("recon", paths.recon_metadata))


def test_the_scene_table_is_written_as_parquet_in_a_new_tables_folder(world, monkeypatch, capsys):
    run(monkeypatch)
    table = pd.read_parquet(world["paths"].scene_table)
    assert table["scene"].tolist() == ["Seven", "Eight"]
    assert "(2 scenes)" in capsys.readouterr().out
