"""Unit tests for ``timemachine.posing.retrieval``: the DINOv2 global descriptor used to pick anchors.

The Hugging Face processor and model are replaced by small fakes: a stand-in ``transformers`` module holding
fake ``AutoImageProcessor`` / ``AutoModel`` is put in ``sys.modules`` for each test, so the real Hub loaders
are never reached, nothing is downloaded and nothing touches the HF cache. Covered:

* construction: the model name reaches both loaders, the model is moved to the device and put in eval mode;
* ``embed``: the descriptor is [CLS token, mean of patch tokens], unit-norm, float32, one row per image in
  input order; images are read from disk and converted to RGB; paths are processed in ``batch_size`` chunks;
  no gradients are tracked.

Runs in the core environment (``.venv``: torch, PIL) on CPU; ``transformers`` itself is not needed.
"""
import sys
from types import ModuleType

import numpy as np
import pytest
import torch
from PIL import Image

from timemachine.posing import retrieval
from timemachine.posing.retrieval import DEFAULT_MODEL, GlobalDescriptor

D = 4          # fake hidden size: descriptors have 2 * D values
PATCHES = 3


class FakeInputs(dict):
    """What a HF processor returns: a mapping of tensors with ``.to(device)``."""

    def to(self, device):
        self.device = device
        return self


class FakeProcessor:
    loaded: list[str] = []

    def __init__(self):
        self.calls = []

    @classmethod
    def from_pretrained(cls, name):
        cls.loaded.append(name)
        return cls()

    def __call__(self, images, return_tensors):
        assert return_tensors == "pt"
        self.calls.append([(im.mode, im.size) for im in images])
        # One "pixel" value per image: its mean red value, so outputs can be traced back to inputs.
        reds = torch.tensor([float(np.asarray(im)[..., 0].mean()) for im in images])
        return FakeInputs(pixel_values=reds)


class FakeModel(torch.nn.Module):
    """Tokens of image b: CLS = (b-th red value) * e_0, patch p = (p + 1) * e_1, in float16 like a half model."""

    loaded: list[str] = []

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))
        self.device_name = None

    @classmethod
    def from_pretrained(cls, name):
        cls.loaded.append(name)
        return cls()

    def to(self, device):
        self.device_name = device
        return super().to(device)

    def forward(self, pixel_values):
        b = len(pixel_values)
        tokens = torch.zeros(b, 1 + PATCHES, D)
        tokens[:, 0, 0] = pixel_values * self.weight
        tokens[:, 1:, 1] = torch.arange(1, PATCHES + 1, dtype=torch.float32)
        self.grad_enabled = torch.is_grad_enabled()
        return type("Output", (), {"last_hidden_state": tokens.half()})()


@pytest.fixture
def descriptor(monkeypatch):
    FakeProcessor.loaded, FakeModel.loaded = [], []
    # A whole stand-in module rather than patched attributes: transformers is a lazy module that can replace
    # its own sys.modules entry on first use, which would bring the real Hub loaders back.
    fake = ModuleType("transformers")
    fake.AutoImageProcessor, fake.AutoModel = FakeProcessor, FakeModel
    monkeypatch.setitem(sys.modules, "transformers", fake)
    return GlobalDescriptor(model_name="some/dinov2", device="cpu")


def write_images(tmp_path, reds: list[int], mode: str = "RGB") -> list[str]:
    paths = []
    for i, red in enumerate(reds):
        path = tmp_path / f"im{i}.png"
        color = (red, 10, 20) if mode == "RGB" else red
        Image.new(mode, (8 + i, 6), color).save(path)
        paths.append(str(path))
    return paths


def test_the_default_model_is_dinov2_base():
    assert DEFAULT_MODEL == "facebook/dinov2-base"


def test_construction_loads_the_named_processor_and_model_in_eval_mode_on_the_device(descriptor):
    assert FakeProcessor.loaded == FakeModel.loaded == ["some/dinov2"]
    assert descriptor.model.device_name == "cpu" and not descriptor.model.training
    assert descriptor.device == "cpu"


def test_embed_concatenates_the_cls_token_and_the_mean_patch_token(descriptor, tmp_path):
    (feat,) = descriptor.embed(write_images(tmp_path, [200]))
    raw = np.array([200.0, 0, 0, 0, 0, 2.0, 0, 0])            # CLS = 200 e_0; mean patch = mean(1, 2, 3) e_1
    np.testing.assert_allclose(feat, raw / np.linalg.norm(raw), rtol=1e-3)


def test_embed_returns_one_unit_norm_float32_row_per_image_in_input_order(descriptor, tmp_path):
    feats = descriptor.embed(write_images(tmp_path, [50, 250, 0]))
    assert feats.shape == (3, 2 * D) and feats.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(feats, axis=1), 1.0, rtol=1e-3)
    assert feats[1, 0] > feats[0, 0] > feats[2, 0] == 0.0       # traces the red values 250 > 50 > 0


def test_embed_processes_the_paths_in_batches_of_batch_size(descriptor, tmp_path):
    paths = write_images(tmp_path, [10, 20, 30, 40, 50])
    feats = descriptor.embed(paths, batch_size=2)
    calls = descriptor.processor.calls
    assert [len(c) for c in calls] == [2, 2, 1] and feats.shape == (5, 2 * D)
    assert [size for call in calls for _, size in call] == [(8 + i, 6) for i in range(5)]


def test_embed_gives_the_same_descriptors_whatever_the_batch_size(descriptor, tmp_path):
    paths = write_images(tmp_path, [10, 20, 30, 40, 50])
    np.testing.assert_allclose(descriptor.embed(paths, batch_size=2), descriptor.embed(paths, batch_size=32))


def test_embed_converts_grayscale_images_to_rgb_before_processing(descriptor, tmp_path):
    descriptor.embed(write_images(tmp_path, [128], mode="L"))
    assert descriptor.processor.calls[0][0][0] == "RGB"


def test_embed_runs_without_tracking_gradients(descriptor, tmp_path):
    descriptor.embed(write_images(tmp_path, [1]))
    assert descriptor.model.grad_enabled is False


def test_embed_moves_the_processed_inputs_to_the_descriptor_device(descriptor, tmp_path, monkeypatch):
    seen = []
    real_call = FakeProcessor.__call__

    def call(self, images, return_tensors):
        inputs = real_call(self, images, return_tensors)
        seen.append(inputs)
        return inputs

    monkeypatch.setattr(FakeProcessor, "__call__", call)
    descriptor.embed(write_images(tmp_path, [1]))
    assert seen[0].device == "cpu"


def test_the_module_imports_transformers_only_when_a_descriptor_is_built():
    assert "AutoModel" not in vars(retrieval) and "AutoImageProcessor" not in vars(retrieval)
