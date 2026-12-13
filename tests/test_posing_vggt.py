"""Unit tests for ``timemachine.posing.vggt``: the thin wrapper around VGGT-Omega.

No VGGT-Omega checkout or checkpoint is needed: a tiny fake ``vggt_omega`` package is written to ``tmp_path``
for the import tests, and the runner tests swap ``_import_vggt_omega`` for fakes. Covered:

* ``default_checkpoint``: found under ``$HF_HOME`` (latest snapshot wins), under ``~/.cache/huggingface``
  when ``HF_HOME`` is unset, and ``None`` when absent;
* ``_import_vggt_omega``: imports from ``VGGT_OMEGA_ROOT`` without writing ``__pycache__`` into the checkout,
  restores ``sys.dont_write_bytecode`` (also on failure), does not add the root to ``sys.path`` twice, and
  raises a helpful ``ImportError`` when the package is missing;
* ``VGGTOmegaRunner``: refuses to start without a checkpoint, loads the given state dict onto the model,
  ``_resize_factor`` mirrors VGGT-Omega's preprocessing (it passes height / width), and ``predict`` returns
  camera-to-world matrices (inverse of the predicted world-to-camera) and focals in original pixels.

Runs in the core environment (``.venv``: torch, numpy, PIL) on CPU.
"""
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from timemachine.posing import vggt
from timemachine.posing.vggt import CHECKPOINT_NAME, VGGTOmegaRunner, _import_vggt_omega, default_checkpoint


# ----------------------------------------------------------------------------- default_checkpoint
def make_snapshot(hub: Path, snapshot: str) -> Path:
    path = hub / "models--facebook--VGGT-Omega" / "snapshots" / snapshot / CHECKPOINT_NAME
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    return path


def test_default_checkpoint_is_the_last_snapshot_under_hf_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    make_snapshot(tmp_path / "hub", "aaa")
    latest = make_snapshot(tmp_path / "hub", "bbb")
    assert default_checkpoint() == latest


def test_default_checkpoint_falls_back_to_the_home_cache_without_hf_home(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    expected = make_snapshot(tmp_path / ".cache" / "huggingface" / "hub", "abc")
    assert default_checkpoint() == expected


def test_default_checkpoint_is_none_when_no_snapshot_holds_the_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    (tmp_path / "hub" / "models--facebook--VGGT-Omega" / "snapshots" / "abc").mkdir(parents=True)
    assert default_checkpoint() is None


# ----------------------------------------------------------------------------- _import_vggt_omega
FAKE_PACKAGE = {
    "vggt_omega/__init__.py": "",
    "vggt_omega/models.py": "class VGGTOmega:\n    pass\n",
    "vggt_omega/utils/__init__.py": "from . import load_fn\n",
    "vggt_omega/utils/load_fn.py": "def load_and_preprocess_images(paths, image_resolution):\n    return paths\n",
    "vggt_omega/utils/pose_enc.py": "def encoding_to_camera(pose_enc, shape):\n    return pose_enc, shape\n",
}


@pytest.fixture
def isolated_imports(monkeypatch):
    """Undo any change to ``sys.path`` / ``sys.modules`` made while importing the fake package."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delenv("VGGT_OMEGA_ROOT", raising=False)
    yield
    for name in [m for m in sys.modules if m == "vggt_omega" or m.startswith("vggt_omega.")]:
        del sys.modules[name]


@pytest.fixture
def checkout(tmp_path, isolated_imports, monkeypatch):
    root = tmp_path / "VGGT-Omega"
    for rel, code in FAKE_PACKAGE.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(code)
    monkeypatch.setenv("VGGT_OMEGA_ROOT", str(root))
    return root


def test_import_vggt_omega_returns_the_model_class_the_loader_and_the_pose_decoder(checkout):
    VGGTOmega, load_fn, encoding_to_camera = _import_vggt_omega()
    assert VGGTOmega.__name__ == "VGGTOmega" and VGGTOmega.__module__ == "vggt_omega.models"
    assert load_fn.__name__ == "vggt_omega.utils.load_fn"
    assert encoding_to_camera("enc", (2, 3)) == ("enc", (2, 3))
    assert Path(sys.modules["vggt_omega"].__file__).is_relative_to(checkout)


def test_import_vggt_omega_writes_no_bytecode_into_the_checkout_and_restores_the_flag(checkout, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    _import_vggt_omega()
    assert sys.dont_write_bytecode is False
    assert not list(checkout.rglob("__pycache__"))


def test_import_vggt_omega_does_not_put_the_root_on_the_path_twice(checkout):
    sys.path.insert(0, str(checkout))
    _import_vggt_omega()
    assert sys.path.count(str(checkout)) == 1


def test_import_vggt_omega_without_a_checkout_explains_how_to_point_at_one(isolated_imports, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.setitem(sys.modules, "vggt_omega", None)    # make sure no installed copy is found
    with pytest.raises(ImportError, match="set VGGT_OMEGA_ROOT to the VGGT-Omega checkout"):
        _import_vggt_omega()
    assert sys.dont_write_bytecode is False


# ----------------------------------------------------------------------------- VGGTOmegaRunner
NET_RES = 512           # fake network resolution: images are resized so their width is 512 net pixels


class FakeVGGTOmega(torch.nn.Module):
    """Predicts fixed cameras: world-to-camera ``[I | (i, 0, 0)]`` and focal ``100 * (i + 1)`` net pixels."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(2))

    def forward(self, images):
        self.seen = images
        return {"pose_enc": torch.zeros(1, len(images), 9), "images": images[None]}


class FakeLoadFn:
    """Stands in for ``vggt_omega.utils.load_fn``: square crop and width-512 target, recording its inputs."""

    def __init__(self):
        self.ratios = []

    @staticmethod
    def _crop_to_supported_aspect_ratio(image):
        side = min(image.size)
        return image.crop((0, 0, side, side)) if image.width > 2 * image.height else image

    def _balanced_target_shape(self, ratio, resolution, patch):
        self.ratios.append((ratio, resolution, patch))
        return int(round(NET_RES * ratio)), NET_RES

    @staticmethod
    def load_and_preprocess_images(paths, image_resolution):
        return torch.zeros(len(paths), 3, 32, 32)


def fake_encoding_to_camera(pose_enc, hw):
    n = pose_enc.shape[1]
    extrinsics = torch.zeros(1, n, 3, 4, dtype=torch.float32)
    intrinsics = torch.zeros(1, n, 3, 3, dtype=torch.float32)
    for i in range(n):
        extrinsics[0, i, :, :3] = torch.eye(3)
        extrinsics[0, i, 0, 3] = float(i)
        intrinsics[0, i, 0, 0] = intrinsics[0, i, 1, 1] = 100.0 * (i + 1)
    return extrinsics, intrinsics


@pytest.fixture
def runner_parts(monkeypatch, tmp_path):
    load_fn = FakeLoadFn()
    monkeypatch.setattr(vggt, "_import_vggt_omega", lambda: (FakeVGGTOmega, load_fn, fake_encoding_to_camera))
    checkpoint = tmp_path / CHECKPOINT_NAME
    torch.save({"weight": torch.tensor([3.0, 4.0])}, checkpoint)
    return load_fn, checkpoint


def test_runner_without_any_checkpoint_refuses_to_start(runner_parts, monkeypatch):
    monkeypatch.setattr(vggt, "default_checkpoint", lambda: None)
    with pytest.raises(FileNotFoundError, match=f"No {CHECKPOINT_NAME} found"):
        VGGTOmegaRunner(device="cpu")


def test_runner_loads_the_checkpoint_weights_in_eval_mode(runner_parts):
    _, checkpoint = runner_parts
    runner = VGGTOmegaRunner(checkpoint=checkpoint, device="cpu", resolution=256)
    assert torch.equal(runner.model.weight.detach(), torch.tensor([3.0, 4.0]))
    assert not runner.model.training and runner.resolution == 256 and runner.device == "cpu"


def test_runner_uses_the_cached_default_checkpoint_when_none_is_given(runner_parts, monkeypatch):
    _, checkpoint = runner_parts
    monkeypatch.setattr(vggt, "default_checkpoint", lambda: checkpoint)
    assert torch.equal(VGGTOmegaRunner(device="cpu").model.weight.detach(), torch.tensor([3.0, 4.0]))


def test_resize_factor_maps_original_pixels_to_network_pixels(runner_parts, tmp_path):
    load_fn, checkpoint = runner_parts
    runner = VGGTOmegaRunner(checkpoint=checkpoint, device="cpu")
    path = tmp_path / "wide.png"
    Image.new("RGB", (1024, 768)).save(path)
    assert runner._resize_factor(str(path)) == pytest.approx(NET_RES / 1024)
    assert load_fn.ratios == [(768 / 1024, 512, 16)]           # height / width, as VGGT-Omega's load_fn expects


def test_resize_factor_measures_the_cropped_image(runner_parts, tmp_path):
    _, checkpoint = runner_parts
    runner = VGGTOmegaRunner(checkpoint=checkpoint, device="cpu")
    path = tmp_path / "panorama.png"
    Image.new("RGB", (1200, 400)).save(path)                    # the fake loader crops it to 400 x 400
    assert runner._resize_factor(str(path)) == pytest.approx(NET_RES / 400)


def test_predict_returns_camera_to_world_matrices_and_focals_in_original_pixels(runner_parts, tmp_path):
    _, checkpoint = runner_parts
    runner = VGGTOmegaRunner(checkpoint=checkpoint, device="cpu")
    paths = []
    for i, size in enumerate(((1024, 768), (256, 192))):     # not wide enough for the fake loader to crop
        paths.append(str(tmp_path / f"im{i}.png"))
        Image.new("RGB", size).save(paths[-1])
    out = runner.predict(paths)
    assert set(out) == {"c2w", "focal"}
    assert out["c2w"].shape == (2, 4, 4) and out["c2w"].dtype == np.float64
    expected = np.tile(np.eye(4), (2, 1, 1))
    expected[1, 0, 3] = -1.0                                    # inverse of the translation (1, 0, 0)
    np.testing.assert_allclose(out["c2w"], expected, atol=1e-12)
    # net focal 100 and 200, net width 512 for originals 1024 and 256 px wide
    np.testing.assert_allclose(out["focal"], [100.0 * 1024 / 512, 200.0 * 256 / 512])


def test_predict_runs_in_inference_mode(runner_parts, tmp_path):
    _, checkpoint = runner_parts
    runner = VGGTOmegaRunner(checkpoint=checkpoint, device="cpu")
    path = tmp_path / "im.png"
    Image.new("RGB", (64, 64)).save(path)
    runner.predict([str(path)])
    assert runner.model.seen.is_inference()
