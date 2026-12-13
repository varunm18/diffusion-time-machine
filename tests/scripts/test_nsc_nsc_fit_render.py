"""Unit tests for ``scripts/nsc/nsc_fit_render.py`` (render NSC targets, each with its own fitted embedding).

``main`` is the whole script. It normally runs in NSC's environment on a GPU; here NSC's modules (``lib.config``,
``lib.datasets.nsc.colmap``, ``lib.networks``, ``lib.utils``) are fake modules in ``sys.modules``, the network is
a tiny model whose colour is ``sigmoid(appearance + environment embedding + bias)`` of each ray's image index,
and the script's CUDA calls are redirected to the CPU (``Tensor.cuda`` returns the tensor, ``device=`` is dropped
from ``torch.arange`` / ``torch.randint``). Covered:

* argument handling: the arguments after ``--`` (or the unknown ones) become NSC's ``sys.argv``, NSC's folder goes
  on ``sys.path`` and becomes the working directory, ``--out`` is resolved before that;
* loading: the checkpoint folder and ``--epoch``, the test split of the configured dataset at full resolution;
* the fit: every network weight frozen, each target's embedding row ``n_ref + j`` started at the mean of the
  input photos' rows (the uncertainty-mask table too, which is not fitted), the appearance and sky rows fitted
  to the LEFT half of the target only (a target whose halves differ renders in its left half's colour), the input
  photos' rows untouched, the embedding tables' own ``forward`` restored;
* output: one ``t<j>.png`` per target at the target's size.

Runs in the project environment (``.venv``: torch, numpy, Pillow), on the CPU.
"""
from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tests.helpers import load_script

fit_render = load_script("nsc/nsc_fit_render")

N_REF, H, W, N_EMB, DIM = 2, 4, 6, 8, 3
LEFT = [(0.8, 0.3, 0.6), (0.2, 0.7, 0.4)]                # left-half colour of target 0 and 1
RIGHT = [(0.1, 0.9, 0.1), (0.9, 0.1, 0.9)]


class FakeNetwork(torch.nn.Module):
    """colour = sigmoid(app[i] + env[i] + bias) for the image index i in column 9 of each ray."""

    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.app_embeddings = torch.nn.Embedding(N_EMB, DIM)
        self.env_net, self.mask_net = torch.nn.Module(), torch.nn.Module()
        self.env_net.embeddings = torch.nn.Embedding(N_EMB, DIM)
        self.mask_net.embeddings = torch.nn.Embedding(N_EMB, DIM)
        self.bias = torch.nn.Parameter(torch.tensor([0.1, -0.1, 0.0]))
        with torch.no_grad():
            for table in self.tables():
                table.weight.copy_(torch.randn(N_EMB, DIM, generator=generator) * 3)
        self.initial = {name: p.detach().clone() for name, p in self.named_parameters()}

    def tables(self):
        return [self.app_embeddings, self.env_net.embeddings, self.mask_net.embeddings]

    def cuda(self):
        return self

    def forward(self, batch):
        ids = batch["rays"][..., 9].long()
        return {"rgb_1": torch.sigmoid(self.app_embeddings(ids) + self.env_net.embeddings(ids) + self.bias)}

    def colour(self, row):
        with torch.no_grad():
            return torch.sigmoid(self.app_embeddings.weight[row] + self.env_net.embeddings.weight[row] + self.bias)


class FakeDataset:
    """Two targets of H x W pixels: left half LEFT[j], right half RIGHT[j]; rays name a stale image index."""
    created = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeDataset.created.append(self)

    def __len__(self):
        return 2

    def __getitem__(self, j):
        rgb = np.empty((H, W, 3), dtype=np.float32)
        rgb[:, : W // 2], rgb[:, W // 2:] = LEFT[j], RIGHT[j]
        rays = np.zeros((H * W, 11), dtype=np.float32)
        rays[:, 9] = 99                                   # not a valid row: the script must set its own
        return {"rays": rays, "rgb": rgb.reshape(-1, 3), "meta": {"h": H, "w": W, "name": f"target{j}"}}


def _without_device(fn):
    def wrapped(*args, device=None, **kwargs):
        return fn(*args, **kwargs)
    return wrapped


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Install the fake NSC modules and the CPU redirections; returns a runner of ``main``."""
    nsc = tmp_path / "NeuSC"
    nsc.mkdir()
    monkeypatch.setattr(fit_render, "NSC", nsc)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self)
    monkeypatch.setattr(torch, "arange", _without_device(torch.arange))
    monkeypatch.setattr(torch, "randint", _without_device(torch.randint))

    state = SimpleNamespace(network=FakeNetwork(), loads=[], tmp=tmp_path, nsc=nsc)
    cfg = SimpleNamespace(trained_model_dir="trained_model/nsc/scene", test_dataset=SimpleNamespace(
        data_root="chronology/scene", ann_file="test.txt"))
    modules = {name: ModuleType(name) for name in (
        "lib", "lib.config", "lib.datasets", "lib.datasets.nsc", "lib.datasets.nsc.colmap", "lib.networks",
        "lib.utils")}
    modules["lib.config"].cfg = cfg
    modules["lib.datasets.nsc.colmap"].Dataset = FakeDataset
    modules["lib.networks"].make_network = lambda c: state.network if c is cfg else None
    modules["lib.utils"].net_utils = SimpleNamespace(
        load_network=lambda net, model_dir, resume, epoch: state.loads.append((net, model_dir, resume, epoch)))
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    FakeDataset.created.clear()

    def _run(*argv: str):
        torch.manual_seed(0)
        monkeypatch.setattr(sys, "argv", ["nsc_fit_render.py", *argv])
        fit_render.main()
        return state

    return _run


FIT = ("--fit-iters", "300", "--fit-rays", "12", "--lr", "0.1", "--n-ref", str(N_REF))
QUICK = ("--fit-iters", "1", "--fit-rays", "4", "--n-ref", str(N_REF))


def test_main_hands_the_arguments_after_the_separator_to_nscs_config_parser(run, tmp_path):
    run("--out", str(tmp_path / "out"), *QUICK, "--", "--cfg_file", "configs/scene.yaml", "exp_name", "x")
    assert sys.argv == ["nsc_fit_render.py", "--cfg_file", "configs/scene.yaml", "exp_name", "x"]


def test_main_hands_unknown_arguments_to_nsc_also_without_a_separator(run, tmp_path):
    run("--out", str(tmp_path / "out"), *QUICK, "--cfg_file", "configs/scene.yaml")
    assert sys.argv == ["nsc_fit_render.py", "--cfg_file", "configs/scene.yaml"]


def test_main_runs_from_nscs_folder_with_it_on_the_import_path(run, tmp_path):
    state = run("--out", str(tmp_path / "out"), *QUICK)
    assert os.getcwd() == str(state.nsc) and sys.path[0] == str(state.nsc)


def test_main_resolves_a_relative_output_folder_before_moving_to_nscs_folder(run, tmp_path):
    run("--out", "renders", *QUICK)
    assert (tmp_path / "renders" / "t0.png").is_file()


def test_main_loads_the_latest_checkpoint_by_default_and_the_given_epoch_otherwise(run, tmp_path):
    state = run("--out", str(tmp_path / "out"), *QUICK)
    run("--out", str(tmp_path / "out"), *QUICK, "--epoch", "7")
    assert [(m, r, e) for _, m, r, e in state.loads] == [("trained_model/nsc/scene", True, -1),
                                                          ("trained_model/nsc/scene", True, 7)]
    assert state.loads[0][0] is state.network


def test_main_renders_the_configured_test_split_at_full_resolution(run, tmp_path):
    run("--out", str(tmp_path / "out"), *QUICK)
    assert FakeDataset.created[0].kwargs == {"data_root": "chronology/scene", "split": "test", "ann_file": "test.txt",
                                             "input_ratio": 1.0, "input_sample": [0, -1, 1]}


def test_main_freezes_every_network_weight(run, tmp_path):
    state = run("--out", str(tmp_path / "out"), *QUICK)
    assert not any(p.requires_grad for p in state.network.parameters())
    torch.testing.assert_close(state.network.bias.detach(), state.network.initial["bias"])


def test_main_leaves_the_input_photos_embedding_rows_untouched(run, tmp_path):
    state = run("--out", str(tmp_path / "out"), *FIT)
    for name, p in state.network.named_parameters():
        if "embeddings" in name:
            torch.testing.assert_close(p.detach()[:N_REF], state.network.initial[name][:N_REF])


def test_main_starts_each_targets_rows_at_the_mean_of_the_input_photos_rows(run, tmp_path):
    state = run("--out", str(tmp_path / "out"), *QUICK)
    mask = state.network.mask_net.embeddings.weight.detach()   # the mask table is set but never fitted
    expected = state.network.initial["mask_net.embeddings.weight"][:N_REF].mean(0)
    torch.testing.assert_close(mask[N_REF], expected)
    torch.testing.assert_close(mask[N_REF + 1], expected)
    torch.testing.assert_close(mask[N_REF + 2:], state.network.initial["mask_net.embeddings.weight"][N_REF + 2:])


def test_main_fits_each_target_into_its_own_embedding_row(run, tmp_path):
    state = run("--out", str(tmp_path / "out"), *FIT)
    for j in range(2):
        torch.testing.assert_close(state.network.colour(N_REF + j), torch.tensor(LEFT[j]), atol=0.02, rtol=0)


def test_main_fits_the_appearance_to_the_left_half_of_the_target_only(run, tmp_path):
    run("--out", str(tmp_path / "out"), *FIT)
    for j in range(2):
        image = np.asarray(Image.open(tmp_path / "out" / f"t{j}.png"), dtype=float) / 255
        np.testing.assert_allclose(image[:, W // 2:].reshape(-1, 3).mean(0), LEFT[j], atol=0.02)


def test_main_writes_one_png_per_target_at_its_size(run, tmp_path):
    run("--out", str(tmp_path / "out"), *QUICK)
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["t0.png", "t1.png"]
    assert Image.open(tmp_path / "out" / "t1.png").size == (W, H)


def test_main_restores_the_embedding_tables_own_lookup_after_fitting(run, tmp_path):
    state = run("--out", str(tmp_path / "out"), *QUICK)
    ids = torch.tensor([0, N_REF, N_REF + 1])
    torch.testing.assert_close(state.network.app_embeddings(ids), state.network.app_embeddings.weight[ids])
    torch.testing.assert_close(state.network.env_net.embeddings(ids), state.network.env_net.embeddings.weight[ids])
