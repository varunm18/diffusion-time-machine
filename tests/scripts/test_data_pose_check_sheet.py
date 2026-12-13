"""Unit tests for ``scripts/data/pose_check_sheet.py`` (contact sheets to check old-photo poses by eye).

The script keeps its logic in ``main``, so it is tested through ``main`` on a synthetic posed photo: a camera
at the origin (identity rotation, focal 480, 960 x 480 photo) and a tiny COLMAP model whose anchor observes
four points: one near (depth 2), one far (depth 4), one behind the camera and one outside the image.
Covered: only posed photos get a tile, ordered by inlier count; tiles are photo | photo with projected
points | best anchor; near points are drawn red and far points blue at their projections, points behind
the camera or outside the frame are not drawn, the plain photo stays untouched; sheets hold ``--per-sheet``
tiles each and are named ``check_01.jpg``...; without ``--colmap-dir`` the model of most modern photos is
read from the scene's reconstruction folder; the required arguments. Sheets are inspected as the images
handed to ``save`` (before JPEG compression). The bold DejaVu font is taken from matplotlib's copy.

Runs in the core environment (``.venv``: PIL, scipy, matplotlib).
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from unittest import mock

import matplotlib
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from tests.helpers import load_script

sheet_script = load_script("data/pose_check_sheet")

DINO_SNAPSHOTS = Path("/fs/nexus-projects/wildnvs/liger/weights/hf/hub/models--facebook--dinov2-large/snapshots")
GREY = (128, 128, 128)
ANCHOR = "commons/X/0/pictures/Front_View.jpg"


def images_bin(images: list[tuple[str, list[tuple[float, float, int]]]]) -> bytes:
    out = struct.pack("<Q", len(images))
    for k, (name, points) in enumerate(images, 1):
        out += struct.pack("<I7dI", k, 1.0, 0, 0, 0, 0, 0, 0, 1) + name.encode() + b"\x00"
        out += struct.pack("<Q", len(points)) + b"".join(struct.pack("<ddq", x, y, p) for x, y, p in points)
    return out


def points3d_bin(points: dict[int, tuple[float, float, float]]) -> bytes:
    out = struct.pack("<Q", len(points))
    for pid, xyz in points.items():
        out += struct.pack("<QdddBBBd", pid, *xyz, 0, 0, 0, 0.1) + struct.pack("<Q", 0)
    return out


# near: projects to (480, 240); far: (540, 240); behind: would project to (360, 180); outside: u = 1200
POINTS = {1: (0.0, 0.0, 2.0), 2: (0.5, 0.0, 4.0), 3: (1.0, 0.5, -4.0), 4: (3.0, 0.0, 2.0)}


def write_colmap(folder: Path) -> None:
    folder.mkdir(parents=True)
    observed = [(10.0, 10.0, pid) for pid in POINTS]
    (folder / "images.bin").write_bytes(images_bin([(ANCHOR, observed), ("commons/X/other.jpg", [])]))
    (folder / "points3D.bin").write_bytes(points3d_bin(POINTS))


def pose(key: str, ok: bool, inliers: int) -> dict:
    return {"key": key, "ok": ok, "inliers": inliers, "inlier_anchors": 2, "anchors": json.dumps([ANCHOR]),
            "qw": 1.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "tx": 0.0, "ty": 0.0, "tz": 0.0,
            "focal": 480.0, "width": 960, "height": 480}


@pytest.fixture
def place(tmp_path):
    """A place folder ``537`` with three old photos (two posed), one modern anchor, and a poses folder."""
    folder = tmp_path / "537"
    (folder / "old").mkdir(parents=True)
    (folder / "modern").mkdir()
    colours = {"p_few": (0, 200, 0), "p_many": GREY, "p_failed": (0, 0, 0)}
    for key, colour in colours.items():
        Image.new("RGB", (960, 480), colour).save(folder / "old" / f"{key}.png")
    Image.new("RGB", (960, 480), (250, 250, 0)).save(folder / "modern" / "front.png")
    pd.DataFrame({"file_key": list(colours), "image": [f"old/{k}.png" for k in colours],
                  "date_mid": [1890.0, 1925.4, 1900.0]}).to_parquet(folder / "old_photos.parquet")
    pd.DataFrame({"bucket_path": ["commons/X/0/pictures/Front View.jpg", "commons/X/other.jpg"],
                  "image": ["modern/front.png", "modern/front.png"], "model": [5, 5]}).to_parquet(
        folder / "modern.parquet")
    poses = tmp_path / "poses"
    poses.mkdir()
    pd.DataFrame([pose("p_few", True, 45), pose("p_many", True, 90), pose("p_failed", False, 3)]).to_parquet(
        poses / "poses.parquet")
    write_colmap(tmp_path / "colmap")
    return folder, poses, tmp_path / "colmap"


@pytest.fixture
def sheets(monkeypatch):
    """The contact sheets as handed to ``save``, by file name; the font and the DINOv2 folder made available."""
    saved: dict[str, Image.Image] = {}
    real_save = Image.Image.save

    def save(self, fp, *args, **kwargs):
        if Path(fp).name.startswith("check_"):
            saved[Path(fp).name] = self.copy()
        return real_save(self, fp, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", save)
    monkeypatch.setattr(sheet_script, "FONT", str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf"))
    if not (DINO_SNAPSHOTS.is_dir() and any(DINO_SNAPSHOTS.iterdir())):
        # main() loads pose_old_photos.py, which lists its DINOv2 snapshot folder when imported
        real_iterdir = Path.iterdir
        monkeypatch.setattr(Path, "iterdir", lambda self: iter([self / "absent"]) if self == DINO_SNAPSHOTS
                            else real_iterdir(self))
    return saved


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["pose_check_sheet.py", *argv])
    sheet_script.main()


def run_place(monkeypatch, place, *extra: str) -> None:
    folder, poses, colmap = place
    run(monkeypatch, "--poses", str(poses), "--place-dir", str(folder), "--colmap-dir", str(colmap),
        "--thumb", "960", *extra)


def test_only_posed_photos_get_a_tile(place, sheets, monkeypatch, capsys):
    run_place(monkeypatch, place)
    assert list(sheets) == ["check_01.jpg"]
    assert sheets["check_01.jpg"].size == (3 * 960, 2 * 960)
    assert "2 posed photos" in capsys.readouterr().out


def test_tiles_are_ordered_by_inlier_count(place, sheets, monkeypatch):
    run_place(monkeypatch, place)
    sheet = sheets["check_01.jpg"]
    assert sheet.getpixel((480, 400)) == GREY                    # p_many (90 inliers) first
    assert sheet.getpixel((480, 960 + 400)) == (0, 200, 0)       # p_few (45 inliers) second


def test_the_third_column_shows_the_best_anchor(place, sheets, monkeypatch):
    run_place(monkeypatch, place)
    assert sheets["check_01.jpg"].getpixel((1920 + 480, 400)) == (250, 250, 0)


def test_near_points_are_drawn_red_and_far_points_blue_at_their_projections(place, sheets, monkeypatch):
    run_place(monkeypatch, place)
    overlay = sheets["check_01.jpg"].crop((960, 0, 1920, 480))
    assert overlay.getpixel((480, 240)) == (255, 60, 0)          # depth 2
    assert overlay.getpixel((540, 240)) == (0, 60, 255)          # depth 4


def test_points_behind_the_camera_are_not_drawn(place, sheets, monkeypatch):
    run_place(monkeypatch, place)
    overlay = sheets["check_01.jpg"].crop((960, 0, 1920, 480))
    assert overlay.getpixel((360, 180)) == GREY


def test_the_plain_photo_is_left_without_points(place, sheets, monkeypatch):
    run_place(monkeypatch, place)
    assert sheets["check_01.jpg"].getpixel((480, 240)) == GREY


def test_tiles_are_split_into_sheets_of_per_sheet_rows(place, sheets, monkeypatch):
    run_place(monkeypatch, place, "--per-sheet", "1")
    assert sorted(sheets) == ["check_01.jpg", "check_02.jpg"]
    assert sheets["check_02.jpg"].size == (3 * 960, 960)
    assert (place[1] / "check_02.jpg").exists()


def test_the_thumbnail_size_sets_the_tile_size(place, sheets, monkeypatch):
    folder, poses, colmap = place
    run(monkeypatch, "--poses", str(poses), "--place-dir", str(folder), "--colmap-dir", str(colmap), "--thumb", "100")
    assert sheets["check_01.jpg"].size == (300, 200)


def test_without_colmap_dir_the_model_of_most_modern_photos_is_read_from_the_scene_folder(place, sheets, monkeypatch,
                                                                                         tmp_path):
    folder, poses, _ = place
    write_colmap(tmp_path / "data/megascenes/reconstruct/000/537/colmap/5")
    monkeypatch.chdir(tmp_path)                                    # the default folder is relative to the run
    run(monkeypatch, "--poses", str(poses), "--place-dir", str(folder), "--thumb", "960")
    assert list(sheets) == ["check_01.jpg"]


@pytest.mark.parametrize("missing", ["--poses", "--place-dir"])
def test_poses_and_place_dir_are_required(monkeypatch, sheets, missing, tmp_path):
    argv = {"--poses": str(tmp_path), "--place-dir": str(tmp_path)}
    argv.pop(missing)
    with pytest.raises(SystemExit):
        run(monkeypatch, *[x for kv in argv.items() for x in kv])
