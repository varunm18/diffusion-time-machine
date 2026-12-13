"""Unit tests for ``timemachine.config``: project paths, service settings and file-name helpers.

Covered (beyond the basic ``safe_filename`` / ``scene_prefix`` cases in ``tests/test_megascenes.py``):

* module settings: the repository root, the HTTPS service URLs, and the two environment variables
  (``TIMEMACHINE_DATA``, ``TIMEMACHINE_CONTACT``), which are read at import time; they are checked on a
  fresh copy of the module loaded under another name, so the real module is left untouched;
* ``scene_prefix``: zero padding and ids with more than six digits;
* ``safe_filename``: safe characters kept, unsafe and non-ASCII characters percent-encoded, the 180-byte
  limit (kept at the limit, truncated with a hash of the full name above it, collision-free, deterministic);
* ``DataPaths``: the default root, immutability, and where every table, cache and output directory lives.

Runs in the core environment (``.venv``); pure Python, no data read.
"""
import dataclasses
import importlib.util
import re
import sys
from pathlib import Path

import pytest

from timemachine import config
from timemachine.config import (
    DATA_ROOT, MEGASCENES_S3_URL, RECON_METADATA_URL, REPO_ROOT, USER_AGENT, DataPaths, safe_filename, scene_prefix,
)


def fresh_config(monkeypatch, **env) -> object:
    """A new copy of the config module, imported with the given environment (``None`` unsets a variable)."""
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    spec = importlib.util.spec_from_file_location("timemachine_config_copy", config.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)      # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------- module settings
def test_repo_root_is_the_repository_holding_the_package():
    assert (REPO_ROOT / "pyproject.toml").is_file() and (REPO_ROOT / "src" / "timemachine" / "config.py").is_file()


def test_service_urls_are_https():
    assert MEGASCENES_S3_URL.startswith("https://") and RECON_METADATA_URL.startswith("https://")
    assert RECON_METADATA_URL.endswith("recon_metadata.json")


def test_data_root_defaults_to_the_repository_data_directory(monkeypatch):
    assert fresh_config(monkeypatch, TIMEMACHINE_DATA=None).DATA_ROOT == REPO_ROOT / "data"


def test_data_root_follows_the_timemachine_data_variable(monkeypatch, tmp_path):
    module = fresh_config(monkeypatch, TIMEMACHINE_DATA=str(tmp_path))
    assert module.DATA_ROOT == tmp_path and module.DataPaths().root == tmp_path


def test_user_agent_names_the_project_and_a_contact(monkeypatch):
    module = fresh_config(monkeypatch, TIMEMACHINE_CONTACT=None)
    assert re.fullmatch(r"DiffusionTimeMachine-research/\d+\.\d+ \(https://\S+\)", module.USER_AGENT)


def test_user_agent_contact_follows_the_timemachine_contact_variable(monkeypatch):
    module = fresh_config(monkeypatch, TIMEMACHINE_CONTACT="lab-contact")
    assert module.USER_AGENT.endswith("(lab-contact)")


def test_loading_a_copy_leaves_the_imported_settings_alone(monkeypatch, tmp_path):
    fresh_config(monkeypatch, TIMEMACHINE_DATA=str(tmp_path), TIMEMACHINE_CONTACT="x")
    assert config.DATA_ROOT == DATA_ROOT and config.USER_AGENT == USER_AGENT


# ----------------------------------------------------------------------------- scene_prefix
@pytest.mark.parametrize("scene_id, prefix", [
    (0, "000/000"), (7, "000/007"), (1000, "001/000"), (110925, "110/925"), (999999, "999/999"),
    (1234567, "1234/567"),
])
def test_scene_prefix_splits_the_id_into_zero_padded_thousands(scene_id, prefix):
    assert scene_prefix(scene_id) == prefix


# ----------------------------------------------------------------------------- safe_filename
def test_safe_filename_keeps_the_safe_punctuation():
    name = "A b ()_,.'-&!+=@~[]"
    assert safe_filename(name) == name


@pytest.mark.parametrize("char, encoded", [
    (":", "%3A"), ('"', "%22"), ("/", "%2F"), ("?", "%3F"), ("#", "%23"), ("%", "%25"), ("*", "%2A"),
    ("<", "%3C"), (">", "%3E"), ("|", "%7C"), ("\\", "%5C"), ("é", "%C3%A9"),
])
def test_safe_filename_percent_encodes_unsafe_and_non_ascii_characters(char, encoded):
    assert safe_filename(f"a{char}b") == f"a{encoded}b"


def test_safe_filename_keeps_a_name_of_exactly_the_byte_limit():
    assert safe_filename("x" * 180) == "x" * 180


def test_safe_filename_truncates_longer_names_and_appends_a_hash():
    out = safe_filename("x" * 181)
    assert len(out.encode()) == 180 and re.fullmatch(r"x{167}_[0-9a-f]{12}", out)


def test_safe_filename_counts_the_encoded_length():
    out = safe_filename("é" * 40)                               # 40 characters but 240 bytes once encoded
    assert len(out.encode()) <= 180 and out != "%C3%A9" * 40


def test_safe_filename_keeps_long_names_that_differ_only_at_the_end_distinct():
    assert safe_filename("x" * 300 + "a") != safe_filename("x" * 300 + "b")


def test_safe_filename_is_deterministic():
    assert safe_filename("Notre-Dame: " * 30) == safe_filename("Notre-Dame: " * 30)


# ----------------------------------------------------------------------------- DataPaths
def test_data_paths_default_to_the_data_root():
    assert DataPaths().root == DATA_ROOT


def test_data_paths_are_immutable(tmp_path):
    with pytest.raises(dataclasses.FrozenInstanceError):
        DataPaths(tmp_path).root = Path("/elsewhere")


@pytest.mark.parametrize("attribute, args, relative", [
    ("megascenes_metadata", None, "megascenes/metadata"),
    ("images_index", None, "megascenes/metadata/images_index.parquet"),
    ("categories", None, "megascenes/metadata/categories.json"),
    ("recon_metadata", None, "megascenes/metadata/recon_metadata.json"),
    ("raw_metadata_dir", (110925,), "megascenes/raw_metadata/110/925"),
    ("reconstruction_dir", (110925, 3), "megascenes/reconstruct/110/925/3"),
    ("tables", None, "tables"),
    ("scene_table", None, "tables/scenes.parquet"),
    ("image_metadata_table", (7,), "tables/image_metadata/7.parquet"),
    ("poses_table", (7,), "tables/poses/7.parquet"),
    ("dates_table", (7,), "tables/dates/7.parquet"),
    ("posing_dir", (7, 2), "posing/7_model2"),
    ("dataset_dir", (7, 2), "datasets/7_model2"),
])
def test_data_paths_layout_under_the_root(tmp_path, attribute, args, relative):
    value = getattr(DataPaths(tmp_path), attribute)
    assert (value if args is None else value(*args)) == tmp_path / relative
