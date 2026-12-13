"""Unit tests of ``timemachine.seva.model.loading``: SEVA and its helper networks from local Hugging Face snapshots.

Covered, one behaviour per test: finding a repository's snapshot folder in a hub cache (the latest of several,
``org/name`` spelled ``models--org--name``, a missing repository or an empty snapshot folder refused); the hub
folder from ``TIMEMACHINE_HF_HUB``, else ``HF_HOME/hub``, else ``~/.cache/huggingface/hub``; un-pinning SEVA's
flash-attention kernel; the local VAE and CLIP wrappers (loaded from the given folder / file, frozen, in eval
mode, SEVA's CLIP normalisation as non-persistent buffers); ``load_components`` (weights file by version, each
snapshot looked up in the hub, SEVA loaded on the CPU in eval mode, fp32 attention allowed, plain or dated
wrapper, VAE chunk size 1, the CLIP weights file, the denoiser, everything moved to the device).

No weights are read: SEVA's loader, diffusers' ``AutoencoderKL.from_pretrained`` and OpenCLIP's
``create_model_and_transforms`` are replaced by recorders returning tiny modules. Runs in the core environment
(SEVA installed)::

    .venv/bin/python -m pytest tests/test_seva_loading.py
"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("seva.model", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

import seva.modules.transformer as seva_transformer  # noqa: E402
from seva.model import SGMWrapper  # noqa: E402
from seva.modules.autoencoder import AutoEncoder  # noqa: E402
from seva.modules.conditioner import CLIPConditioner  # noqa: E402
from seva.sampling import DiscreteDenoiser  # noqa: E402

from tests.scripts.seva_stand_ins import TinySeva  # noqa: E402
from timemachine.seva.model import loading  # noqa: E402
from timemachine.seva.model.dated_seva import DatedSGMWrapper  # noqa: E402


def make_hub(root: Path, repos=(loading.SEVA_REPO, loading.VAE_REPO, loading.CLIP_REPO), snapshots=("abc",)) -> Path:
    for repo in repos:
        for name in snapshots:
            (root / f"models--{repo.replace('/', '--')}" / "snapshots" / name).mkdir(parents=True)
    return root


# ----------------------------------------------------------------------------- the hub cache
def test_the_snapshot_folder_of_a_repository_is_found_in_the_hub(tmp_path):
    hub = make_hub(tmp_path, repos=("org/model",))
    assert loading.snapshot_dir(hub, "org/model") == hub / "models--org--model" / "snapshots" / "abc"


def test_with_several_snapshots_the_last_in_sorted_order_is_taken(tmp_path):
    hub = make_hub(tmp_path, repos=("org/model",), snapshots=("b2", "a1", "c3"))
    assert loading.snapshot_dir(hub, "org/model").name == "c3"


def test_the_hub_may_be_given_as_a_string(tmp_path):
    hub = make_hub(tmp_path, repos=("org/model",))
    assert loading.snapshot_dir(str(hub), "org/model").name == "abc"


def test_a_repository_missing_from_the_hub_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="org/model not found in"):
        loading.snapshot_dir(tmp_path, "org/model")


def test_a_repository_without_snapshots_is_refused(tmp_path):
    (tmp_path / "models--org--model" / "snapshots").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="org/model"):
        loading.snapshot_dir(tmp_path, "org/model")


def test_the_hub_is_timemachine_hf_hub_when_set(monkeypatch, tmp_path):
    monkeypatch.setenv("TIMEMACHINE_HF_HUB", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert loading.default_hub() == tmp_path / "hub"


def test_otherwise_the_hub_is_the_hub_folder_of_hf_home(monkeypatch, tmp_path):
    monkeypatch.delenv("TIMEMACHINE_HF_HUB", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert loading.default_hub() == tmp_path / "hf" / "hub"


def test_an_empty_timemachine_hf_hub_counts_as_unset(monkeypatch, tmp_path):
    monkeypatch.setenv("TIMEMACHINE_HF_HUB", "")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    assert loading.default_hub() == tmp_path / "hf" / "hub"


def test_without_either_variable_the_hub_is_huggingfaces_default_cache(monkeypatch, tmp_path):
    monkeypatch.delenv("TIMEMACHINE_HF_HUB", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert loading.default_hub() == tmp_path / ".cache" / "huggingface" / "hub"


# ----------------------------------------------------------------------------- full-precision attention
def test_seva_attention_is_no_longer_pinned_to_the_flash_kernel(monkeypatch):
    monkeypatch.setattr(seva_transformer, "sdpa_kernel", seva_transformer.sdpa_kernel)   # restored after the test
    loading.allow_full_precision_attention()
    context = seva_transformer.sdpa_kernel("FLASH_ATTENTION", any_keyword=True)
    with context as entered:
        assert entered is None                                     # a do-nothing context, whatever it is given


def test_seva_attention_runs_in_fp32_once_unpinned(monkeypatch):
    monkeypatch.setattr(seva_transformer, "sdpa_kernel", seva_transformer.sdpa_kernel)
    loading.allow_full_precision_attention()
    attention = seva_transformer.Attention(query_dim=8, heads=2, dim_head=4)
    out = attention(torch.randn(1, 3, 8))
    assert out.dtype == torch.float32 and out.shape == (1, 3, 8)


# ----------------------------------------------------------------------------- the VAE and CLIP wrappers
@pytest.fixture
def vae_loader(monkeypatch):
    calls = []

    def from_pretrained(path, **kwargs):
        calls.append((path, kwargs))
        return nn.Linear(2, 2)

    monkeypatch.setattr(loading.AutoencoderKL, "from_pretrained", from_pretrained)
    return calls


def test_the_vae_is_loaded_from_the_vae_subfolder_of_the_local_snapshot(tmp_path, vae_loader):
    loading.LocalAutoEncoder(tmp_path / "snap")
    assert vae_loader == [(str(tmp_path / "snap"), {"subfolder": "vae", "low_cpu_mem_usage": False})]


def test_the_vae_is_sevas_wrapper_frozen_in_eval_mode_with_its_chunk_size(tmp_path, vae_loader):
    vae = loading.LocalAutoEncoder(tmp_path, chunk_size=1)
    assert isinstance(vae, AutoEncoder) and vae.chunk_size == 1
    assert not vae.module.training and not any(p.requires_grad for p in vae.module.parameters())


def test_the_vae_chunk_size_defaults_to_none(tmp_path, vae_loader):
    assert loading.LocalAutoEncoder(tmp_path).chunk_size is None


@pytest.fixture
def clip_loader(monkeypatch):
    calls = []

    def create_model_and_transforms(name, pretrained):
        calls.append((name, pretrained))
        return nn.Linear(2, 2), "train transform", "eval transform"

    monkeypatch.setattr(loading.open_clip, "create_model_and_transforms", create_model_and_transforms)
    return calls


def test_clip_is_vit_h_14_with_weights_from_the_local_file(tmp_path, clip_loader):
    loading.LocalCLIPConditioner(tmp_path / "open_clip_model.safetensors")
    assert clip_loader == [("ViT-H-14", str(tmp_path / "open_clip_model.safetensors"))]


def test_clip_is_sevas_conditioner_frozen_in_eval_mode(tmp_path, clip_loader):
    clip = loading.LocalCLIPConditioner(tmp_path / "w.safetensors")
    assert isinstance(clip, CLIPConditioner)
    assert not clip.module.training and not any(p.requires_grad for p in clip.module.parameters())


def test_clip_normalises_with_openclips_mean_and_std_kept_out_of_the_state_dict(tmp_path, clip_loader):
    clip = loading.LocalCLIPConditioner(tmp_path / "w.safetensors")
    torch.testing.assert_close(clip.mean, torch.tensor([0.48145466, 0.4578275, 0.40821073]))
    torch.testing.assert_close(clip.std, torch.tensor([0.26862954, 0.26130258, 0.27577711]))
    assert not any(k in clip.state_dict() for k in ("mean", "std"))


# ----------------------------------------------------------------------------- load_components
@pytest.fixture
def loaders(monkeypatch, tmp_path):
    """SEVA's weight loader, the VAE / CLIP wrappers and the fp32-attention switch replaced by recorders."""
    rec = SimpleNamespace(hub=make_hub(tmp_path / "hub", snapshots=("s1",)), seva=[], vae=[], clip=[], attention=[],
                          order=[])

    def load_seva_weights(pretrained_model_name_or_path, weight_name, device):
        rec.seva.append(dict(path=pretrained_model_name_or_path, weight_name=weight_name, device=device))
        rec.order.append("weights")
        return TinySeva().train()

    class FakeVAE(nn.Linear):
        def __init__(self, vae_dir, chunk_size=None):
            super().__init__(2, 2)
            rec.vae.append(dict(vae_dir=vae_dir, chunk_size=chunk_size))

    class FakeCLIP(nn.Linear):
        def __init__(self, weights):
            super().__init__(2, 2)
            rec.clip.append(weights)

    def allow():
        rec.attention.append(True)
        rec.order.append("attention")

    monkeypatch.setattr(loading, "load_seva_weights", load_seva_weights)
    monkeypatch.setattr(loading, "LocalAutoEncoder", FakeVAE)
    monkeypatch.setattr(loading, "LocalCLIPConditioner", FakeCLIP)
    monkeypatch.setattr(loading, "allow_full_precision_attention", allow)
    return rec


def snapshot(hub, repo):
    return hub / f"models--{repo.replace('/', '--')}" / "snapshots" / "s1"


def test_seva_1_1_weights_are_loaded_from_the_seva_snapshot_on_the_cpu(loaders):
    loading.load_components(loaders.hub, device="cpu")
    assert loaders.seva == [dict(path=str(snapshot(loaders.hub, loading.SEVA_REPO)),
                                 weight_name="modelv1.1.safetensors", device="cpu")]


def test_version_1_0_reads_the_original_weights_file(loaders):
    loading.load_components(loaders.hub, version=1.0, device="cpu")
    assert loaders.seva[0]["weight_name"] == "model.safetensors"


def test_without_a_hub_the_default_hub_is_used(loaders, monkeypatch):
    monkeypatch.setenv("TIMEMACHINE_HF_HUB", str(loaders.hub))
    loading.load_components(device="cpu")
    assert loaders.seva[0]["path"] == str(snapshot(loaders.hub, loading.SEVA_REPO))


def test_fp32_attention_is_allowed_after_seva_is_loaded(loaders):
    loading.load_components(loaders.hub, device="cpu")
    assert loaders.order == ["weights", "attention"]


def test_the_plain_model_is_sevas_wrapper_in_eval_mode(loaders):
    components = loading.load_components(loaders.hub, device="cpu")
    assert type(components.model) is SGMWrapper
    assert isinstance(components.model.module, TinySeva) and not components.model.module.training


def test_dated_true_wraps_seva_with_the_zero_initialised_date_module(loaders):
    components = loading.load_components(loaders.hub, device="cpu", dated=True)
    assert isinstance(components.model, DatedSGMWrapper)
    last = components.model.date_module.date_embedding.mlp[-1]
    assert not last.weight.any() and not last.bias.any()


def test_the_vae_comes_from_its_snapshot_with_chunks_of_one(loaders):
    loading.load_components(loaders.hub, device="cpu")
    assert loaders.vae == [dict(vae_dir=snapshot(loaders.hub, loading.VAE_REPO), chunk_size=1)]


def test_clip_weights_are_the_open_clip_file_of_the_clip_snapshot(loaders):
    loading.load_components(loaders.hub, device="cpu")
    assert loaders.clip == [snapshot(loaders.hub, loading.CLIP_REPO) / "open_clip_model.safetensors"]


def test_the_denoiser_has_sevas_1000_noise_levels_on_the_device(loaders):
    denoiser = loading.load_components(loaders.hub, device="cpu").denoiser
    assert isinstance(denoiser, DiscreteDenoiser)
    assert denoiser.num_idx == 1000 and denoiser.device == "cpu" and len(denoiser.sigmas) == 1000


def test_every_network_is_moved_to_the_device(loaders, monkeypatch):
    moved = []
    real_to = nn.Module.to

    def to(self, *args, **kwargs):
        moved.append((type(self).__name__, args, kwargs))
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(nn.Module, "to", to)
    loading.load_components(loaders.hub, device="cpu")
    assert [(name, args) for name, args, _ in moved] == [("SGMWrapper", ("cpu",)), ("FakeVAE", ("cpu",)),
                                                         ("FakeCLIP", ("cpu",))]


def test_a_missing_vae_snapshot_is_refused_before_the_vae_or_clip_is_built(loaders, tmp_path):
    hub = make_hub(tmp_path / "partial_hub", repos=(loading.SEVA_REPO, loading.CLIP_REPO))
    with pytest.raises(FileNotFoundError, match=loading.VAE_REPO):
        loading.load_components(hub, device="cpu")
    assert loaders.vae == [] and loaders.clip == []


def test_the_components_are_returned_as_a_dataclass_of_four_parts(loaders):
    components = loading.load_components(loaders.hub, device="cpu")
    assert isinstance(components, loading.SevaComponents)
    assert [f for f in loading.SevaComponents.__dataclass_fields__] == ["model", "ae", "conditioner", "denoiser"]
