"""
Unit tests for src.viz.viewer (Rerun 3D Gaussian Splatting and scene visualizer).
"""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.viz.viewer import (
    SH_C0,
    _filter_streak_mask,
    _parse_timeline_arg,
    compute_temporal_diff,
    log_cameras,
    log_ply_file,
    visualize,
    visualize_splats,
    visualize_timeline,
)


def test_sh_constant():
    """Verify spherical harmonics degree 0 normalization constant."""
    assert abs(SH_C0 - 0.28209479177387814) < 1e-8


def test_visualize_alias():
    """Verify backward compatibility alias."""
    assert visualize_splats is visualize


def test_visualize_missing_path():
    """Verify visualize raises FileNotFoundError when target path doesn't exist."""
    with pytest.raises(FileNotFoundError):
        visualize("non_existent_path_xyz_123")


def test_visualize_empty_workspace_missing_ply(tmp_path: Path):
    """Verify visualize raises FileNotFoundError when workspace has no PLY file."""
    ws = tmp_path / "empty_ws"
    ws.mkdir()
    with pytest.raises(FileNotFoundError, match="Could not find 3D PLY file"):
        visualize(ws)


@patch("src.viz.viewer.rr")
@patch("src.viz.viewer.PlyData.read")
def test_log_ply_file_gaussian_splats(mock_ply_read, mock_rr, tmp_path: Path):
    """Verify logging 3D Gaussian Splat PLY with rotation, scales, colors, and opacity boost."""
    fake_ply = tmp_path / "scene_3dgs.ply"
    fake_ply.touch()

    # Create mock vertex data with 3DGS fields
    n_points = 5
    names = [
        "x", "y", "z",
        "rot_0", "rot_1", "rot_2", "rot_3",
        "scale_0", "scale_1", "scale_2",
        "opacity",
        "f_dc_0", "f_dc_1", "f_dc_2",
    ]
    mock_vertex = {
        name: np.ones(n_points, dtype=np.float32) for name in names
    }
    # Provide property name simulation
    mock_prop_list = [MagicMock(name=name) for name in names]
    for p, name in zip(mock_prop_list, names):
        p.name = name

    mock_vertex_element = MagicMock()
    mock_vertex_element.properties = mock_prop_list
    mock_vertex_element.__getitem__.side_effect = lambda k: mock_vertex[k]
    mock_vertex_element.__len__.return_value = n_points

    mock_ply = MagicMock()
    mock_ply.__getitem__.return_value = mock_vertex_element
    mock_ply_read.return_value = mock_ply

    log_ply_file(fake_ply, opacity_mult=4.0, scale_mult=1.5)

    assert mock_rr.log.called
    call_args = mock_rr.log.call_args_list[0]
    entity_path, splats_obj = call_args[0][0], call_args[0][1]
    assert entity_path == "world/gaussians"
    assert call_args[1]["static"] is True


@patch("src.viz.viewer.rr")
@patch("src.viz.viewer.PlyData.read")
def test_log_ply_file_pointcloud(mock_ply_read, mock_rr, tmp_path: Path):
    """Verify fallback logging for standard point cloud PLY."""
    fake_ply = tmp_path / "points3D.ply"
    fake_ply.touch()

    # Create mock vertex data without rotation or scale attributes
    n_points = 10
    names = ["x", "y", "z", "red", "green", "blue"]
    mock_vertex = {
        "x": np.zeros(n_points, dtype=np.float32),
        "y": np.ones(n_points, dtype=np.float32),
        "z": np.full(n_points, 2.0, dtype=np.float32),
        "red": np.full(n_points, 255, dtype=np.uint8),
        "green": np.full(n_points, 128, dtype=np.uint8),
        "blue": np.full(n_points, 64, dtype=np.uint8),
    }
    mock_prop_list = [MagicMock(name=name) for name in names]
    for p, name in zip(mock_prop_list, names):
        p.name = name

    mock_vertex_element = MagicMock()
    mock_vertex_element.properties = mock_prop_list
    mock_vertex_element.__getitem__.side_effect = lambda k: mock_vertex[k]
    mock_vertex_element.__len__.return_value = n_points

    mock_ply = MagicMock()
    mock_ply.__getitem__.return_value = mock_vertex_element
    mock_ply_read.return_value = mock_ply

    log_ply_file(fake_ply, scale_mult=1.0)

    assert mock_rr.log.called
    call_args = mock_rr.log.call_args_list[0]
    entity_path = call_args[0][0]
    assert entity_path == "world/pointcloud"
    assert call_args[1]["static"] is True


@patch("src.viz.viewer.rr")
@patch("src.viz.viewer.log_ply_file")
def test_visualize_workspace_with_cameras(mock_log_ply, mock_rr, tmp_path: Path):
    """Verify visualize logs coordinate axes, PLY, and camera frames from transforms.json."""
    ws = tmp_path / "scene_ws"
    ws.mkdir()
    ply = ws / "scene_3dgs.ply"
    ply.touch()

    # Create camera image
    img_dir = ws / "images"
    img_dir.mkdir()
    (img_dir / "frame_0.png").write_bytes(b"dummy_png")

    # Create transforms.json
    transforms_data = {
        "camera_model": "OPENCV",
        "fl_x": 800.0,
        "fl_y": 800.0,
        "cx": 400.0,
        "cy": 300.0,
        "w": 800,
        "h": 600,
        "frames": [
            {
                "file_path": "images/frame_0.png",
                "transform_matrix": np.eye(4).tolist(),
            }
        ],
    }
    (ws / "transforms.json").write_text(json.dumps(transforms_data))

    visualize(ws, opacity_mult=3.0, scale_mult=1.0)

    mock_log_ply.assert_called_once_with(ply, opacity_mult=3.0, scale_mult=1.0)
    assert mock_rr.init.called
    # Check that world coordinates and camera transforms/pinholes were logged
    logged_entities = [call[0][0] for call in mock_rr.log.call_args_list]
    assert "world" in logged_entities
    assert "world/cameras/camera_0" in logged_entities
    assert "world/cameras/camera_0/pinhole" in logged_entities


@patch("src.viz.viewer.rr")
@patch("src.viz.viewer.log_ply_file")
def test_visualize_direct_ply_path(mock_log_ply, mock_rr, tmp_path: Path):
    """Verify visualize accepts a direct path to a .ply file."""
    ply_file = tmp_path / "standalone.ply"
    ply_file.touch()

    visualize(ply_file, opacity_mult=2.5, scale_mult=0.8)

    mock_log_ply.assert_called_once_with(ply_file, opacity_mult=2.5, scale_mult=0.8)
    assert mock_rr.init.called


@patch("src.viz.viewer.rr")
def test_log_cameras_flips_opengl_poses(mock_rr, tmp_path: Path):
    """Verify OPENGL-tagged transforms.json flips Y and Z axes back to OpenCV RDF for Rerun."""
    ws = tmp_path / "gl_ws"
    ws.mkdir()
    transforms_data = {
        "camera_convention": "OPENGL",
        "fl_x": 500.0, "fl_y": 500.0, "cx": 256.0, "cy": 256.0, "w": 512, "h": 512,
        "frames": [{"file_path": "images/missing.png", "transform_matrix": np.eye(4).tolist()}],
    }
    (ws / "transforms.json").write_text(json.dumps(transforms_data))

    log_cameras(ws, static=False)

    mock_rr.Transform3D.assert_called_once()
    mat = mock_rr.Transform3D.call_args.kwargs["mat3x3"]
    assert np.allclose(mat, np.diag([1.0, -1.0, -1.0]))


@patch("src.viz.viewer.rr")
@patch("src.viz.viewer.log_ply_file")
def test_visualize_timeline_logs_each_year_in_order(mock_log_ply, mock_rr, tmp_path: Path):
    """Verify visualize_timeline logs sorted years on the 'year' timeline with static=False."""
    ws_2021 = tmp_path / "ws_2021"
    ws_2016 = tmp_path / "ws_2016"
    for ws in (ws_2021, ws_2016):
        ws.mkdir()
        (ws / "scene_3dgs.ply").touch()

    rrd_out = tmp_path / "out.rrd"
    visualize_timeline([(2021, ws_2021), (2016, ws_2016)], opacity_mult=2.0, scale_mult=1.5, save_rrd=rrd_out)

    mock_rr.init.assert_called_once_with("4d_time_machine_visualizer", spawn=False)
    mock_rr.save.assert_called_once_with(str(rrd_out.resolve()))
    assert [c.kwargs["sequence"] for c in mock_rr.set_time.call_args_list] == [2016, 2021]
    assert mock_log_ply.call_args_list[0].args[0] == (ws_2016 / "scene_3dgs.ply").resolve()
    assert mock_log_ply.call_args_list[1].args[0] == (ws_2021 / "scene_3dgs.ply").resolve()
    assert all(c.kwargs["static"] is False for c in mock_log_ply.call_args_list)


def test_filter_streak_mask_drops_oversized_and_needle_splats():
    """Verify _filter_streak_mask drops oversized beams, extreme needles, and haze while keeping valid splats."""
    rng = np.random.default_rng(0)
    n = 200
    centers = rng.uniform(-1.0, 1.0, size=(n, 3)).astype(np.float32)
    scales = np.full((n, 3), 0.005, dtype=np.float32)
    opa = np.full(n, 0.8, dtype=np.float32)

    # Index 0: oversized beam (>3.5% of extent)
    scales[0] = [0.5, 0.005, 0.005]
    # Index 1: extreme needle (>30x ratio and >5x median)
    scales[1] = [0.04, 0.0005, 0.0005]
    # Index 2: transparent haze (opacity <= 0.02)
    opa[2] = 0.005

    keep = _filter_streak_mask(centers, scales, opa)
    assert not keep[0]
    assert not keep[1]
    assert not keep[2]
    assert keep[3:].all()


def test_compute_temporal_diff_detects_added_and_removed():
    """Verify compute_temporal_diff isolates displaced/added/removed geometry and ignores identical anchors."""
    shared = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]], dtype=np.float32)
    spire_2016 = np.array([[0.5, -2.0, 0.5]], dtype=np.float32)
    scaffold_2021 = np.array([[0.5, 0.2, 2.5], [0.6, 0.2, 2.6]], dtype=np.float32)
    haze_2016 = np.array([[5.0, 5.0, 5.0]], dtype=np.float32)

    prev_centers = np.vstack([shared, spire_2016, haze_2016])
    curr_centers = np.vstack([shared, scaffold_2021])

    prev_scene = {
        "is_3dgs": True,
        "centers": prev_centers,
        "scales": np.full_like(prev_centers, 0.01),
        "quats": np.broadcast_to(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (len(prev_centers), 4)).copy(),
        "raw_opacity": np.array([0.8, 0.8, 0.8, 0.8, 0.9, 0.01], dtype=np.float32),
    }
    curr_scene = {
        "is_3dgs": True,
        "centers": curr_centers,
        "scales": np.full_like(curr_centers, 0.01),
        "quats": np.broadcast_to(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (len(curr_centers), 4)).copy(),
        "raw_opacity": np.full(len(curr_centers), 0.8, dtype=np.float32),
    }

    diff = compute_temporal_diff(prev_scene, curr_scene, diff_threshold=0.25, min_opacity=0.05)
    assert diff["stats"]["n_prev"] == 5  # low-opacity haze filtered out
    assert diff["stats"]["n_curr"] == 6
    assert diff["stats"]["n_removed"] == 1
    assert diff["stats"]["n_added"] == 2
    assert np.allclose(diff["removed"]["centers"], spire_2016)
    assert np.allclose(diff["added"]["centers"], scaffold_2021)
    assert np.isclose(diff["stats"]["median_chamfer"], 0.0)


@patch("src.viz.viewer.rr")
@patch("src.viz.viewer.log_ply_file")
def test_visualize_timeline_with_show_diff(mock_log_ply, mock_rr, tmp_path: Path):
    """Verify show_diff clears world/diff at year 0 and logs removed/added/summary on year 1."""
    ws_2016 = tmp_path / "ws_2016"
    ws_2021 = tmp_path / "ws_2021"
    for ws in (ws_2016, ws_2021):
        ws.mkdir()
        (ws / "scene_3dgs.ply").touch()

    s_2016 = {
        "is_3dgs": False,
        "centers": np.array([[0.0, 0.0, 0.0], [0.0, 5.0, 0.0]], dtype=np.float32),
        "scales": np.full((2, 3), 0.01, dtype=np.float32),
        "quats": np.broadcast_to(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (2, 4)).copy(),
        "raw_opacity": np.ones(2, dtype=np.float32),
        "radius": 0.01,
    }
    s_2021 = {
        "is_3dgs": False,
        "centers": np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float32),
        "scales": np.full((2, 3), 0.01, dtype=np.float32),
        "quats": np.broadcast_to(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (2, 4)).copy(),
        "raw_opacity": np.ones(2, dtype=np.float32),
        "radius": 0.01,
    }
    mock_log_ply.side_effect = [s_2016, s_2021]

    visualize_timeline(
        [(2016, ws_2016), (2021, ws_2021)],
        save_rrd=tmp_path / "diff.rrd",
        show_diff=True,
        diff_threshold=0.5,
    )

    logged = [call.args[0] for call in mock_rr.log.call_args_list]
    assert "world/diff" in logged
    assert "world/diff/removed" in logged
    assert "world/diff/added" in logged
    assert "world/diff/summary" in logged


def test_parse_timeline_arg_supports_int_and_float():
    """Verify timeline parser handles integer and decimal years cleanly."""
    y_int, p_int = _parse_timeline_arg("2016:ws_2016")
    y_flt, p_flt = _parse_timeline_arg("2019.5:ws_mid")
    assert y_int == 2016 and isinstance(y_int, int) and p_int == Path("ws_2016")
    assert y_flt == 2019.5 and isinstance(y_flt, float) and p_flt == Path("ws_mid")


@patch("src.viz.viewer.cv2.imread")
@patch("src.viz.viewer.rr")
def test_log_cameras_ignores_empty_file_path(mock_rr, mock_imread, tmp_path: Path):
    """Verify empty file_path does not pass workspace directory into cv2.imread."""
    ws = tmp_path / "cam_ws"
    ws.mkdir()
    (ws / "transforms.json").write_text(json.dumps({
        "frames": [{"file_path": "", "transform_matrix": np.eye(4).tolist()}],
    }))
    log_cameras(ws)
    mock_imread.assert_not_called()
