"""
Unit tests for src.viz.anysplat (Sim(3) alignment, opacity conversion,
Colab/T4 shims, and 3DGS workspace export).
"""

import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from src.viz.anysplat import (
    estimate_sim3_from_poses,
    export_anysplat_workspace,
    install_anysplat_shims,
    patch_anysplat_for_t4,
    prob_opacity_to_logit,
    transform_gaussians_sim3,
)


def _make_poses(rot_mats: np.ndarray, translations: np.ndarray) -> np.ndarray:
    n = len(rot_mats)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n, axis=0)
    poses[:, :3, :3] = rot_mats
    poses[:, :3, 3] = translations
    return poses


def test_prob_opacity_to_logit_numpy_and_torch():
    """Verify probability-to-logit conversion clamps bounds and round-trips through sigmoid."""
    probs_np = np.array([0.0, 0.25, 0.5, 0.8, 1.0], dtype=np.float32)
    logits_np = prob_opacity_to_logit(probs_np, eps=1e-4)
    assert np.all(np.isfinite(logits_np))
    assert np.isclose(logits_np[2], 0.0, atol=1e-6)
    sigmoid_np = 1.0 / (1.0 + np.exp(-logits_np))
    assert np.allclose(sigmoid_np[1:4], probs_np[1:4], atol=1e-5)

    probs_t = torch.tensor([0.1, 0.5, 0.9], dtype=torch.float32)
    logits_t = prob_opacity_to_logit(probs_t)
    assert isinstance(logits_t, torch.Tensor)
    assert torch.allclose(torch.sigmoid(logits_t), probs_t, atol=1e-5)

    with pytest.raises(ValueError, match="eps"):
        prob_opacity_to_logit(probs_np, eps=0.5)


def test_estimate_sim3_from_poses_recovers_exact_transform():
    """Verify exact recovery of known Sim(3) rotation, scale, and translation."""
    rng = np.random.default_rng(42)
    src_rots = Rotation.random(8, random_state=rng).as_matrix().astype(np.float32)
    src_pos = rng.normal(size=(8, 3)).astype(np.float32)
    c2w_src = _make_poses(src_rots, src_pos)

    true_R = Rotation.from_euler("xyz", [25.0, -40.0, 70.0], degrees=True).as_matrix().astype(np.float32)
    true_s = 2.35
    true_t = np.array([1.5, -2.0, 0.75], dtype=np.float32)

    dst_rots = np.einsum("ij,vjk->vik", true_R, src_rots)
    dst_pos = true_s * (src_pos @ true_R.T) + true_t
    c2w_dst = _make_poses(dst_rots, dst_pos)

    R_est, s_est, t_est = estimate_sim3_from_poses(c2w_src, c2w_dst)
    assert np.allclose(R_est, true_R, atol=1e-5)
    assert np.isclose(s_est, true_s, atol=1e-5)
    assert np.allclose(t_est, true_t, atol=1e-5)


def test_estimate_sim3_validation_and_degenerate_scale():
    """Verify shape errors and fallback scale=1.0 when camera centers coincide."""
    with pytest.raises(ValueError, match="shape"):
        estimate_sim3_from_poses(np.eye(4), np.eye(4)[None])
    with pytest.raises(ValueError, match="Shape mismatch"):
        estimate_sim3_from_poses(np.zeros((2, 4, 4)), np.zeros((3, 4, 4)))
    with pytest.raises(ValueError, match="empty"):
        estimate_sim3_from_poses(np.zeros((0, 4, 4)), np.zeros((0, 4, 4)))

    rots = Rotation.random(3, random_state=0).as_matrix().astype(np.float32)
    same_pos = np.ones((3, 3), dtype=np.float32)
    R_est, s_est, t_est = estimate_sim3_from_poses(
        _make_poses(rots, same_pos), _make_poses(rots, same_pos + 2.0)
    )
    assert np.isclose(s_est, 1.0)
    assert np.allclose(R_est, np.eye(3), atol=1e-5)
    assert np.allclose(t_est, np.full(3, 2.0), atol=1e-5)


def test_transform_gaussians_sim3_preserves_type_and_geometry():
    """Verify Sim(3) transforms centers, scales, and quaternions for NumPy and Torch."""
    R = Rotation.from_euler("z", 90.0, degrees=True).as_matrix().astype(np.float32)
    s = 2.0
    t = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    means = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float32)
    scales = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)
    q0 = Rotation.from_euler("z", 30.0, degrees=True).as_quat().astype(np.float32)
    quats = torch.from_numpy(q0[None, :])

    m_out, s_out, q_out = transform_gaussians_sim3(means, scales, quats, R, s, t)
    assert isinstance(m_out, torch.Tensor)
    # (1,0,0) rotated +90deg around z -> (0,1,0), scaled *2 -> (0,2,0), + (1,2,3) -> (1,4,3)
    assert torch.allclose(m_out, torch.tensor([[1.0, 4.0, 3.0]]), atol=1e-5)
    assert torch.allclose(s_out, scales * 2.0, atol=1e-5)

    expected_rot = Rotation.from_euler("z", 120.0, degrees=True).as_matrix()
    actual_rot = Rotation.from_quat(q_out[0].numpy()).as_matrix()
    assert np.allclose(actual_rot, expected_rot, atol=1e-5)

    m_np, _, _ = transform_gaussians_sim3(means.numpy(), scales.numpy(), quats.numpy(), R, s, t)
    assert isinstance(m_np, np.ndarray)
    assert np.allclose(m_np, [[1.0, 4.0, 3.0]], atol=1e-5)


def test_install_anysplat_shims_behavior(monkeypatch):
    """Verify xformers SDPA shim, torch_scatter shim, and idempotent SDPA guard."""
    for mod in ("xformers", "xformers.ops", "xformers.ops.fmha", "xformers.ops.fmha.flash", "torch_scatter"):
        monkeypatch.delitem(sys.modules, mod, raising=False)

    # Ensure torch_scatter import triggers shim even if installed in site-packages
    real_import = __import__

    def _mock_import(name, *args, **kwargs):
        if name == "torch_scatter":
            raise ImportError("mocked missing torch_scatter")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_mock_import):
        install_anysplat_shims()

    assert getattr(F.scaled_dot_product_attention, "_anysplat_safe", False)
    import xformers.ops as xops
    import torch_scatter

    q = torch.randn(1, 5, 2, 8)
    k = torch.randn(1, 5, 2, 8)
    v = torch.randn(1, 5, 2, 8)
    out = xops.memory_efficient_attention(q, k, v)
    ref = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
    assert torch.allclose(out, ref, atol=1e-5)

    src = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    idx = torch.tensor([0, 1, 0])
    assert torch.allclose(torch_scatter.scatter_add(src, idx, dim=0), torch.tensor([[6.0, 8.0], [3.0, 4.0]]))
    vals, _ = torch_scatter.scatter_max(src, idx, dim=0)
    assert torch.allclose(vals, torch.tensor([[5.0, 6.0], [3.0, 4.0]]))


def test_patch_anysplat_for_t4(tmp_path: Path):
    """Verify T4 patching rewrites bfloat16 on < sm_80 and skips >= sm_80."""
    enc_file = tmp_path / "src" / "model" / "encoder" / "anysplat.py"
    enc_file.parent.mkdir(parents=True)
    enc_file.write_text("self.agg = m.to(torch.bfloat16)\n", encoding="utf-8")

    class _DummyAgg(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4).to(torch.bfloat16)

        def forward(self, x):
            return [x], 0

    dummy_model = types.SimpleNamespace(
        encoder=types.SimpleNamespace(aggregator=_DummyAgg())
    )

    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_capability", return_value=(8, 0)
    ):
        assert patch_anysplat_for_t4(tmp_path, model=dummy_model) is False
        assert "torch.bfloat16" in enc_file.read_text()

    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_capability", return_value=(7, 5)
    ), patch("torch.cuda.empty_cache"):
        assert patch_anysplat_for_t4(tmp_path, model=dummy_model) is True
        assert "torch.float16" in enc_file.read_text()
        assert next(dummy_model.encoder.aggregator.parameters()).dtype == torch.float16
        assert getattr(dummy_model.encoder.aggregator.forward, "_t4_fp16_wrapped", False)


def test_export_anysplat_workspace_aligns_and_writes_files(tmp_path: Path):
    """Verify aligned PLY export, image copy, logit opacity, and OPENCV transforms.json."""
    src_imgs = tmp_path / "frames"
    src_imgs.mkdir()
    frame_paths = []
    for i in range(2):
        p = src_imgs / f"frame_{i:02d}.png"
        p.write_bytes(b"png-stub")
        frame_paths.append(p)

    gaussians = types.SimpleNamespace(
        means=torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]]),
        scales=torch.tensor([[[0.5, 0.5, 0.5], [0.2, 0.2, 0.2]]]),
        rotations=torch.tensor([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]]),
        harmonics=torch.ones(1, 2, 3, 1),
        opacities=torch.tensor([[0.5, 0.9]]),
    )

    c2w_src = _make_poses(np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0), np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32))
    c2w_dst = _make_poses(np.repeat(np.eye(3, dtype=np.float32)[None], 2, axis=0), np.array([[10.0, 0.0, 0.0], [12.0, 0.0, 0.0]], dtype=np.float32))
    K_norm = np.repeat(np.array([[[0.8, 0.0, 0.5], [0.0, 0.8, 0.5], [0.0, 0.0, 1.0]]], dtype=np.float32), 2, axis=0)

    captured = {}

    def _fake_export_ply(means, scales, quats, harmonics, opacities_logit, path, save_sh_dc_only=True):
        captured["means"] = means
        captured["scales"] = scales
        captured["opacities_logit"] = opacities_logit
        captured["save_sh_dc_only"] = save_sh_dc_only
        Path(path).write_bytes(b"ply-stub")

    ws_out = tmp_path / "mvgen_2021"
    ply_path = export_anysplat_workspace(
        ws_out,
        gaussians,
        c2w_src,
        K_norm,
        frame_paths,
        _fake_export_ply,
        align_to_c2w=c2w_dst,
        image_size=(512, 512),
    )

    assert ply_path == ws_out / "scene_3dgs.ply"
    assert ply_path.exists()
    assert captured["save_sh_dc_only"] is True
    # scale=2, tx=10 -> (1,0,0)*2 + (10,0,0) = (12,0,0)
    assert torch.allclose(captured["means"][0], torch.tensor([12.0, 0.0, 0.0]), atol=1e-5)
    assert torch.allclose(captured["scales"][0], torch.tensor([1.0, 1.0, 1.0]), atol=1e-5)
    assert torch.isclose(captured["opacities_logit"][0], torch.tensor(0.0), atol=1e-5)
    assert (ws_out / "images" / "frame_00.png").exists()

    meta = json.loads((ws_out / "transforms.json").read_text())
    assert meta["camera_model"] == "OPENCV"
    assert len(meta["frames"]) == 2
    assert np.isclose(meta["frames"][0]["fl_x"], 0.8 * 512)
    assert np.allclose(meta["frames"][1]["transform_matrix"], c2w_dst[1])


def test_import_anysplat_isolates_namespace(tmp_path: Path, monkeypatch):
    """Verify import_anysplat avoids PEP 420 collision with repo's regular src package."""
    import os
    from src.viz.anysplat import import_anysplat

    fake_root = tmp_path / "AnySplat"
    (fake_root / "src" / "model" / "model").mkdir(parents=True)
    (fake_root / "src" / "utils").mkdir(parents=True)
    (fake_root / "src" / "model" / "model" / "__init__.py").write_text("")
    (fake_root / "src" / "model" / "model" / "anysplat.py").write_text("class AnySplat:\n    pass\n")
    (fake_root / "src" / "model" / "ply_export.py").write_text("def export_ply(*a, **k):\n    pass\n")
    (fake_root / "src" / "utils" / "image.py").write_text("def process_image(p):\n    return p\n")

    orig_cwd = os.getcwd()
    orig_sys_path = list(sys.path)
    orig_src_mods = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    try:
        AnySplat, export_ply, process_image = import_anysplat(fake_root)
        assert AnySplat.__name__ == "AnySplat"
        assert callable(export_ply)
        assert process_image("ok") == "ok"
    finally:
        os.chdir(orig_cwd)
        sys.path[:] = orig_sys_path
        for k in list(sys.modules):
            if k == "src" or k.startswith("src."):
                del sys.modules[k]
        sys.modules.update(orig_src_mods)

