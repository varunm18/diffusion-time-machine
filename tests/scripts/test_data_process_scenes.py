"""Unit tests for ``scripts/data/process_scenes.py`` (steps 1-3 per scene: metadata, poses, dates).

Covered: ``read_scene_file`` (comments, blank lines, inline comments, non-ASCII names, empty file); the
argument parser (one scene selector required, selectors mutually exclusive, unknown steps rejected); and the
wiring of ``main``: which scenes are selected (by name, from a file, the largest N), which steps run and with
which arguments (subcategories of the scene, COLMAP models above ``--min-model-images``, ``--workers``,
``--overwrite``), and that one failing scene is reported without stopping the others. The Commons harvest,
the pose fetch and the dating step are replaced by recording fakes; the scene table and the image index are
tiny parquet files under ``tmp_path``. No network.

Runs in the core environment (``.venv``).
"""
from __future__ import annotations

import sys

import pandas as pd
import pytest

from tests.helpers import load_script
from timemachine.config import DataPaths

process_scenes = load_script("data/process_scenes")

SCENES = pd.DataFrame({
    "scene_id": [101, 202, 303],
    "scene": ["Alpha_Tower", "Beta_Bridge", "Gamma_Gate"],
    "largest_model_images": [500, 2000, 900],
})
INDEX = pd.DataFrame({
    "cat": ["Alpha_Tower", "Alpha_Tower", "Beta_Bridge", "Gamma_Gate"],
    "subcat": ["Alpha_Tower", "Alpha_Tower_interior", "Beta_Bridge", "Gamma_Gate"],
})
RECON = pd.DataFrame({
    "scene_id": [101, 101, 101, 202, 303],
    "model": [0, 1, 2, 0, 0],
    "n_images": [400, 50, 49, 1500, 800],
})


class Recorder:
    """Fakes for the three per-scene steps; each call is appended to ``calls`` as (step, args)."""

    def __init__(self, fail_on: int | None = None):
        self.calls: list[tuple[str, tuple]] = []
        self.fail_on = fail_on

    def harvest_scene(self, bucket, paths, sid, subcats, workers, overwrite):
        self.calls.append(("meta", (sid, sorted(subcats), workers, overwrite)))
        if sid == self.fail_on:
            raise RuntimeError("bucket unreachable")
        meta = pd.DataFrame({"file_key": ["a", "b"]})
        meta.attrs["missing_subcats"] = ["gone"] if sid == 101 else []
        return meta

    def fetch_scene_poses(self, bucket, paths, sid, models, overwrite):
        self.calls.append(("poses", (sid, models, overwrite)))
        return pd.DataFrame({"file_key": ["a", "a", "b"]})

    def date_scene(self, paths, sid, overwrite):
        self.calls.append(("dates", (sid, overwrite)))
        return pd.DataFrame({"date_lo": [1900.0, None]})


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A data root with a scene table and an image index, and recording fakes for every step."""
    paths = DataPaths(tmp_path)
    paths.tables.mkdir(parents=True)
    paths.megascenes_metadata.mkdir(parents=True)
    SCENES.to_parquet(paths.scene_table, index=False)
    INDEX.to_parquet(paths.images_index, index=False)
    recorder = Recorder()
    monkeypatch.setattr(process_scenes, "DataPaths", lambda: paths)
    monkeypatch.setattr(process_scenes, "MegaScenesBucket", lambda: "bucket")
    monkeypatch.setattr(process_scenes, "load_recon_metadata", lambda path: RECON)
    monkeypatch.setattr(process_scenes, "harvest_scene", recorder.harvest_scene)
    monkeypatch.setattr(process_scenes, "fetch_scene_poses", recorder.fetch_scene_poses)
    monkeypatch.setattr(process_scenes, "date_scene", recorder.date_scene)
    return recorder


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["process_scenes.py", *argv])
    process_scenes.main()


# --- read_scene_file -----------------------------------------------------------------------------------------
def test_read_scene_file_skips_blank_lines_and_comment_lines(tmp_path):
    path = tmp_path / "scenes.txt"
    path.write_text("# pilot scenes\n\nAlpha_Tower\n   \n# another comment\n202\n", encoding="utf-8")
    assert process_scenes.read_scene_file(path) == ["Alpha_Tower", "202"]


def test_read_scene_file_strips_inline_comments_and_surrounding_whitespace(tmp_path):
    path = tmp_path / "scenes.txt"
    path.write_text("  Alpha_Tower   # the tall one\n\t202\t#id\n", encoding="utf-8")
    assert process_scenes.read_scene_file(path) == ["Alpha_Tower", "202"]


def test_read_scene_file_keeps_non_ascii_scene_names(tmp_path):
    path = tmp_path / "scenes.txt"
    path.write_text("Cathédrale_Notre-Dame_de_Paris\nKölner_Dom\n", encoding="utf-8")
    assert process_scenes.read_scene_file(path) == ["Cathédrale_Notre-Dame_de_Paris", "Kölner_Dom"]


def test_read_scene_file_of_only_comments_is_empty(tmp_path):
    path = tmp_path / "scenes.txt"
    path.write_text("# nothing yet\n\n", encoding="utf-8")
    assert process_scenes.read_scene_file(path) == []


# --- argument handling ---------------------------------------------------------------------------------------
def test_main_requires_one_way_of_choosing_scenes(world, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch)


def test_main_rejects_two_ways_of_choosing_scenes_at_once(world, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--scenes", "Alpha_Tower", "--top", "2")


def test_main_rejects_an_unknown_step(world, monkeypatch):
    with pytest.raises(AssertionError, match="unknown steps"):
        run(monkeypatch, "--scenes", "Alpha_Tower", "--steps", "meta,render")
    assert world.calls == []


# --- wiring ----------------------------------------------------------------------------------------------------
def test_main_runs_every_step_in_order_by_default(world, monkeypatch):
    run(monkeypatch, "--scenes", "Beta_Bridge")
    assert [step for step, _ in world.calls] == ["meta", "poses", "dates"]


def test_main_passes_the_scene_subcategories_workers_and_overwrite_to_the_harvest(world, monkeypatch):
    run(monkeypatch, "--scenes", "Alpha_Tower", "--steps", "meta", "--workers", "3", "--overwrite")
    assert world.calls == [("meta", (101, ["Alpha_Tower", "Alpha_Tower_interior"], 3, True))]


def test_main_runs_only_the_requested_steps(world, monkeypatch):
    run(monkeypatch, "--scenes", "Alpha_Tower", "--steps", "dates")
    assert world.calls == [("dates", (101, False))]


def test_main_fetches_poses_only_of_models_with_enough_images(world, monkeypatch):
    run(monkeypatch, "--scenes", "Alpha_Tower", "--steps", "poses", "--min-model-images", "50")
    assert world.calls == [("poses", (101, [0, 1], False))]


def test_main_selects_scenes_by_id_as_well_as_by_name(world, monkeypatch):
    run(monkeypatch, "--scenes", "303", "Alpha_Tower", "--steps", "dates")
    assert sorted(args[0] for _, args in world.calls) == [101, 303]


def test_main_reads_the_scenes_from_a_scene_file(world, monkeypatch, tmp_path):
    scene_file = tmp_path / "pilot.txt"
    scene_file.write_text("# pilot\nGamma_Gate\n", encoding="utf-8")
    run(monkeypatch, "--scene-file", str(scene_file), "--steps", "dates")
    assert world.calls == [("dates", (303, False))]


def test_main_top_takes_the_scenes_with_the_largest_reconstructions(world, monkeypatch):
    run(monkeypatch, "--top", "2", "--steps", "dates")
    assert [args[0] for _, args in world.calls] == [202, 303]


def test_main_reports_the_missing_subcategory_count(world, monkeypatch, capsys):
    run(monkeypatch, "--scenes", "Alpha_Tower", "--steps", "meta")
    assert "2 files (1 subcats missing)" in capsys.readouterr().out


def test_main_prints_posed_file_and_dated_fractions(world, monkeypatch, capsys):
    run(monkeypatch, "--scenes", "Beta_Bridge", "--steps", "poses,dates")
    out = capsys.readouterr().out
    assert "1 models, 2 posed files" in out and "50% dated" in out


def test_a_failing_scene_is_reported_and_the_others_still_run(world, monkeypatch, capsys):
    world.fail_on = 101
    run(monkeypatch, "--scenes", "Alpha_Tower", "Gamma_Gate")
    out = capsys.readouterr().out
    assert [args[0] for step, args in world.calls if step == "dates"] == [303]
    assert "1 scenes failed" in out and "Alpha_Tower: RuntimeError('bucket unreachable')" in out


def test_an_unknown_scene_name_stops_the_run_before_any_step(world, monkeypatch):
    with pytest.raises(KeyError, match="Unknown scenes"):
        run(monkeypatch, "--scenes", "Nowhere_Castle")
    assert world.calls == []
