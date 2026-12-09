"""Tests for scripts/splat_mvgen_year.py."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image
import numpy as np
from plyfile import PlyData

import scripts.splat_mvgen_year as smy
from scripts.splat_mvgen_year import (
    _expand_and_fix_dust3r_transforms,
    _flip_transforms_to_opengl,
    _subsample_ply,
    _write_points3d_ply,
    prepare_aligned_year_workspace,
    prepare_workspace,
)


def test_prepare_workspace(tmp_path: Path):
    """Verify prepare_workspace creates transforms.json, images/, and points3D.ply."""
    path_dir = tmp_path / "ms1"
    year_dir = path_dir / "2016"
    year_dir.mkdir(parents=True)

    Image.new("RGB", (64, 64), color="blue").save(year_dir / "ref_0.png")
    Image.new("RGB", (64, 64), color="red").save(year_dir / "frame_00.png")
    Image.new("RGB", (64, 64), color="green").save(year_dir / "frame_01.png")

    K = [[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]]
    c2w = np.eye(4).tolist()
    meta = {
        "cameras": [
            {"kind": "reference", "index": 0, "width": 64, "height": 64, "K": K, "c2w": c2w},
            {"kind": "frame", "index": 0, "width": 64, "height": 64, "K": K, "c2w": c2w},
            {"kind": "frame", "index": 1, "width": 64, "height": 64, "K": K, "c2w": c2w},
        ]
    }
    (path_dir / "cameras.json").write_text(json.dumps(meta))

    ws = tmp_path / "ws_2016"
    prepare_workspace(path_dir, "2016", ws, include_refs=False, opengl_poses=True)

    transforms = json.loads((ws / "transforms.json").read_text())
    assert len(transforms["frames"]) == 2
    assert transforms["camera_convention"] == "OPENGL"
    assert (ws / "images" / "frame_00.png").exists()
    assert not (ws / "images" / "ref_0.png").exists()
    assert (ws / "sparse" / "0" / "points3D.ply").exists()

    ws_refs = tmp_path / "ws_2016_refs"
    prepare_workspace(path_dir, "2016", ws_refs, include_refs=True, opengl_poses=False)
    transforms_refs = json.loads((ws_refs / "transforms.json").read_text())
    assert len(transforms_refs["frames"]) == 3
    assert transforms_refs["camera_convention"] == "OPENCV"
    assert (ws_refs / "images" / "ref_0.png").exists()


def test_prepare_aligned_year_workspace(tmp_path: Path):
    """Verify aligned year workspace reuses anchor transforms/points3D.ply with new year's images."""
    path_dir = tmp_path / "ms1"
    for year, color in (("2016", "red"), ("2021", "blue")):
        yd = path_dir / year
        yd.mkdir(parents=True)
        Image.new("RGB", (64, 64), color=color).save(yd / "frame_00.png")
        Image.new("RGB", (64, 64), color=color).save(yd / "frame_01.png")

    K = [[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]]
    c2w = np.eye(4).tolist()
    meta = {
        "cameras": [
            {"kind": "frame", "index": 0, "width": 64, "height": 64, "K": K, "c2w": c2w},
            {"kind": "frame", "index": 1, "width": 64, "height": 64, "K": K, "c2w": c2w},
        ]
    }
    (path_dir / "cameras.json").write_text(json.dumps(meta))

    ws_2016 = tmp_path / "ws_2016"
    prepare_workspace(path_dir, "2016", ws_2016)

    ws_2021 = tmp_path / "ws_2021"
    prepare_aligned_year_workspace(path_dir, "2021", ws_2021, anchor_workspace=ws_2016)

    assert (ws_2021 / "transforms.json").read_text() == (ws_2016 / "transforms.json").read_text()
    assert (ws_2021 / "sparse" / "0" / "points3D.ply").exists()
    img_2021 = np.array(Image.open(ws_2021 / "images" / "frame_00.png"))
    assert img_2021[0, 0, 2] == 255 and img_2021[0, 0, 0] == 0


def test_expand_and_fix_dust3r_transforms(tmp_path: Path):
    """Verify DUSt3R cropped transforms (512x384) expand to actual 512x512 and interpolate missing frames."""
    year_dir = tmp_path / "2016"
    year_dir.mkdir()
    all_frames = []
    for i in range(3):
        p = year_dir / f"frame_{i:02d}.png"
        Image.new("RGB", (512, 512), color="white").save(p)
        all_frames.append(p)

    ws = tmp_path / "ws"
    ws.mkdir()
    c0 = np.eye(4)
    c2 = np.eye(4)
    c2[0, 3] = 2.0
    transforms_path = ws / "transforms.json"
    transforms_path.write_text(json.dumps({
        "fl_x": 1000.0, "fl_y": 1000.0, "cx": 256.0, "cy": 192.0, "w": 512, "h": 384,
        "frames": [
            {"file_path": "images/frame_00.png", "fl_x": 1000.0, "fl_y": 1000.0, "cx": 256.0, "cy": 192.0, "w": 512, "h": 384, "transform_matrix": c0.tolist()},
            {"file_path": "images/frame_02.png", "fl_x": 1000.0, "fl_y": 1000.0, "cx": 256.0, "cy": 192.0, "w": 512, "h": 384, "transform_matrix": c2.tolist()},
        ],
    }))

    _expand_and_fix_dust3r_transforms(transforms_path, all_frames, ws, expand_all=True)

    meta = json.loads(transforms_path.read_text())
    assert meta["w"] == 512 and meta["h"] == 512 and meta["cy"] == 256.0
    assert len(meta["frames"]) == 3
    assert (ws / "images" / "frame_01.png").exists()
    mid_c2w = np.array(meta["frames"][1]["transform_matrix"])
    assert np.isclose(mid_c2w[0, 3], 1.0)


def test_write_and_subsample_points3d_ply(tmp_path: Path):
    """Verify _write_points3d_ply writes XYZ+RGB and _subsample_ply caps point count."""
    ply_path = tmp_path / "points3D.ply"
    pts = np.arange(300, dtype=np.float32).reshape(100, 3)
    colors = np.full((100, 3), 128, dtype=np.uint8)
    _write_points3d_ply(ply_path, pts, colors)
    assert len(PlyData.read(str(ply_path))["vertex"]) == 100

    _subsample_ply(ply_path, max_points=25, seed=0)
    assert len(PlyData.read(str(ply_path))["vertex"]) == 25


def test_flip_transforms_to_opengl(tmp_path: Path):
    """Verify _flip_transforms_to_opengl negates Y/Z camera axes and sets OPENGL tag."""
    tf_path = tmp_path / "transforms.json"
    tf_path.write_text(json.dumps({
        "frames": [{"file_path": "images/f.png", "transform_matrix": np.eye(4).tolist()}]
    }))
    _flip_transforms_to_opengl(tf_path)
    meta = json.loads(tf_path.read_text())
    assert meta["camera_convention"] == "OPENGL"
    assert np.allclose(meta["frames"][0]["transform_matrix"], np.diag([1.0, -1.0, -1.0, 1.0]))


def test_lazy_src_viz_exports():
    """Verify src.viz lazily resolves symbols and rejects unknown attributes."""
    import pytest
    import src.viz as viz

    assert callable(viz.estimate_sim3_from_poses)
    assert callable(viz.compute_temporal_diff)
    with pytest.raises(AttributeError):
        _ = viz.nonexistent_symbol_xyz


@patch("scripts.splat_mvgen_year.visualize_timeline")
@patch("scripts.splat_mvgen_year.MSplat")
@patch("scripts.splat_mvgen_year.prepare_aligned_year_workspace")
@patch("scripts.splat_mvgen_year.prepare_workspace")
def test_main_supports_fractional_year_timeline(mock_prep, mock_align, mock_msplat, mock_viz, tmp_path: Path):
    """Verify main supports fractional years (e.g. 2019.5) when building 4D timelines."""
    rrd = tmp_path / "out.rrd"
    smy.main([
        "--path_dir", str(tmp_path),
        "--years", "2016", "2019.5",
        "--workspace", str(tmp_path / "out_ws"),
        "--backend", "msplat",
        "--save_rrd", str(rrd),
    ])
    targets = mock_viz.call_args.args[0]
    assert targets[0][0] == 2016 and isinstance(targets[0][0], int)
    assert targets[1][0] == 2019.5 and isinstance(targets[1][0], float)
