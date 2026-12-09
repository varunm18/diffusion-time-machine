"""Unit tests for scripts/recon/anysplat_path.py camera-path helpers."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.recon.anysplat_path import along_path


def _make_poses(xs: list[float]) -> np.ndarray:
    """Create identity-oriented camera-to-world matrices along the X axis."""
    poses = np.repeat(np.eye(4, dtype=np.float64)[None], len(xs), axis=0)
    poses[:, 0, 3] = xs
    return poses


def test_along_path_interpolates_overshoot_and_lift() -> None:
    """Verify interpolation, endpoint overshoot extrapolation, and vertical lift."""
    c2w = _make_poses([0.0, 2.0])
    out = along_path(c2w, n=3, overshoot=0.5, sway=0.0, lift=0.25)

    assert out.shape == (3, 4, 4)
    # t spans [-0.5, 0.5, 1.5] on a path of length 2 -> x spans [-1.0, 1.0, 3.0].
    np.testing.assert_allclose(out[:, 0, 3], [-1.0, 1.0, 3.0], atol=1e-6)
    # up = -c2w[:, :3, 1].mean(0) = [0, -1, 0]; lift=0.25 * length(2) shifts y by -0.5.
    np.testing.assert_allclose(out[:, 1, 3], [-0.5, -0.5, -0.5], atol=1e-6)


def test_along_path_single_output_frame_no_div_zero() -> None:
    """n=1 must not divide by zero when computing sway phase."""
    c2w = _make_poses([0.0, 1.0, 2.0])
    out = along_path(c2w, n=1, overshoot=0.0, sway=0.1)

    assert out.shape == (1, 4, 4)
    np.testing.assert_allclose(out[0, :3, 3], [0.0, 0.0, 0.0], atol=1e-6)


def test_along_path_single_input_pose_supported() -> None:
    """A single input camera pose must not crash Slerp or overshoot indexing."""
    c2w = _make_poses([1.5])
    out = along_path(c2w, n=2, overshoot=0.2, sway=0.0)

    assert out.shape == (2, 4, 4)
    np.testing.assert_allclose(out[:, :3, 3], [[1.5, 0.0, 0.0], [1.5, 0.0, 0.0]], atol=1e-6)


def test_along_path_degenerate_up_vector_falls_back_cleanly() -> None:
    """Opposing camera orientations yielding zero mean up must not produce NaNs."""
    c2w = _make_poses([0.0, 1.0])
    c2w[1, 1, 1] = -1.0
    c2w[1, 2, 2] = -1.0  # 180-deg roll flips camera Y while keeping det(R)=+1.

    out = along_path(c2w, n=4, overshoot=0.0, sway=0.1, lift=0.2)
    assert np.isfinite(out).all()
