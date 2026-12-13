"""Unit tests for ``scripts/mvgen/rife_path.py``: RIFE frame interpolation of a camera-path render, for display.

Covered: ``load_rife`` (imports ``IFNet`` from the RIFE folder, builds the 4.7 architecture, loads its weights with
the ``module.`` prefixes of a DataParallel checkpoint stripped, eval mode) and ``main``: the output layout (the
generated frames kept unchanged at every ``--factor``-th place, ``factor - 1`` in-between frames asked of RIFE at
``j / factor``, consecutive three-digit names), RIFE's output cropped to the frame and clamped to [0, 1] whether it
comes as a tensor or a tuple, the references copied, ``cameras.json`` copied with a ``rife`` record (none without
one), the date folders found by default (those with frames) or given by ``--dates``, and the edge cases of one
frame and of ``--factor 1``.

RIFE itself is never loaded: ``load_rife`` is tested on a tiny stand-in ``rife_arch.py`` written to ``tmp_path``, and
``main`` gets a stand-in network that blends the two frames linearly. Needs torch, numpy and PIL: runs in
MVGenMaster's environment (from its checkout) or the core one (``.venv``), on the CPU.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from tests.helpers import load_script

script = load_script("mvgen/rife_path")
SIDE = 8


class BlendNet:
    """RIFE's call: ``net(a, b, timestep=t, ...)``; returns the linear blend, padded to a multiple of 16 like RIFE
    pads its input, optionally inside a tuple, optionally scaled (to test the clamp). Records every call."""

    def __init__(self, as_tuple: bool = False, gain: float = 1.0):
        self.as_tuple, self.gain, self.calls = as_tuple, gain, []

    def __call__(self, a, b, *, timestep, scale_list, training, fastmode, ensemble):
        self.calls.append(dict(timestep=timestep, scale_list=scale_list, training=training, fastmode=fastmode,
                               ensemble=ensemble, shape=tuple(a.shape)))
        blend = self.gain * ((1 - timestep) * a + timestep * b)
        padded = torch.full((1, 3, 16, 16), 0.5)
        padded[:, :, :a.shape[2], :a.shape[3]] = blend
        return (padded, "flow") if self.as_tuple else padded


@pytest.fixture
def net(monkeypatch) -> BlendNet:
    blend = BlendNet()
    monkeypatch.setattr(script, "load_rife", lambda device: blend)
    return blend


def grey(value: int) -> Image.Image:
    return Image.new("RGB", (SIDE, SIDE), (value, value, value))


def write_render(root: Path, dates=("2016", "2021"), values=(0, 80, 240), cameras: bool = True) -> Path:
    """A render_path.py output: frames of the given grey values and two references per date, cameras.json."""
    for date in dates:
        (root / date).mkdir(parents=True)
        for j, value in enumerate(values):
            grey(value).save(root / date / f"frame_{j:02d}.png")
        for j in range(2):
            Image.new("RGB", (SIDE, SIDE), (255, 0, 10 * j)).save(root / date / f"ref_{j}.png")
    if cameras:
        (root / "cameras.json").write_text(json.dumps({"dates": [float(d) for d in dates], "seed": 3}))
    return root


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["rife_path.py", *map(str, argv)])
    script.main()


def frame_values(folder: Path) -> list[int]:
    """The grey value of every output frame, in name order."""
    return [int(np.asarray(Image.open(f))[0, 0, 0]) for f in sorted(folder.glob("frame_*.png"))]


# ----------------------------------------------------------------------------- load_rife
def test_load_rife_builds_rife_4_7_with_the_prefixes_of_its_checkpoint_stripped(tmp_path, monkeypatch):
    rife = tmp_path / "rife"
    rife.mkdir()
    (rife / "rife_arch.py").write_text(
        "import torch\n"
        "class IFNet(torch.nn.Module):\n"
        "    def __init__(self, arch_ver):\n"
        "        super().__init__()\n"
        "        self.arch_ver = arch_ver\n"
        "        self.head = torch.nn.Linear(2, 1)\n")
    weights = {"module.head.weight": torch.tensor([[1.5, -2.0]]), "module.head.bias": torch.tensor([0.25])}
    torch.save(weights, rife / "rife47.pth")
    monkeypatch.setattr(script, "RIFE", rife)
    monkeypatch.setattr(sys, "path", list(sys.path))            # load_rife puts the RIFE folder first
    try:
        net = script.load_rife(torch.device("cpu"))
    finally:
        sys.modules.pop("rife_arch", None)
    assert type(net).__name__ == "IFNet" and net.arch_ver == "4.7" and not net.training
    torch.testing.assert_close(net.head.weight.data, weights["module.head.weight"])
    torch.testing.assert_close(net.head.bias.data, weights["module.head.bias"])
    assert sys.path[0] == str(rife)


# ----------------------------------------------------------------------------- main: layout
def test_factor_minus_one_frames_go_between_each_pair_of_generated_frames(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render"), "--out", out, "--factor", 4)
    names = sorted(p.name for p in (out / "2016").glob("frame_*.png"))
    assert names == [f"frame_{k:03d}.png" for k in range(2 * 4 + 1)]


def test_the_generated_frames_are_kept_unchanged_at_every_factor_th_place(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render"), "--out", out, "--factor", 4)
    values = frame_values(out / "2016")
    assert values[::4] == [0, 80, 240]


def test_the_in_between_frames_are_rifes_at_evenly_spaced_times(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render", dates=("2016",)), "--out", out, "--factor", 4)
    assert [c["timestep"] for c in net.calls] == [0.25, 0.5, 0.75] * 2
    assert frame_values(out / "2016") == [0, 20, 40, 60, 80, 120, 160, 200, 240]
    assert all(c["scale_list"] == [8, 4, 2, 1] and not c["training"] and c["fastmode"] and not c["ensemble"]
               for c in net.calls)


def test_rife_gets_the_frames_as_unit_range_tensors_of_one_image(tmp_path, monkeypatch, net):
    run(monkeypatch, "--path", write_render(tmp_path / "render", dates=("2016",)), "--out", tmp_path / "out",
        "--factor", 2)
    assert {c["shape"] for c in net.calls} == {(1, 3, SIDE, SIDE)}


def test_rifes_padded_output_is_cropped_to_the_frame(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render", dates=("2016",)), "--out", out, "--factor", 2)
    assert {Image.open(f).size for f in (out / "2016").glob("frame_*.png")} == {(SIDE, SIDE)}


def test_a_tuple_from_rife_is_read_as_its_first_element(tmp_path, monkeypatch):
    monkeypatch.setattr(script, "load_rife", lambda device: BlendNet(as_tuple=True))
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render", dates=("2016",)), "--out", out, "--factor", 2)
    assert frame_values(out / "2016") == [0, 40, 80, 160, 240]


def test_rifes_output_is_clamped_to_the_unit_range(tmp_path, monkeypatch):
    monkeypatch.setattr(script, "load_rife", lambda device: BlendNet(gain=3.0))
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render", dates=("2016",)), "--out", out, "--factor", 2)
    assert frame_values(out / "2016") == [0, 120, 80, 255, 240]


def test_a_factor_of_one_renumbers_the_generated_frames_and_asks_rife_nothing(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render"), "--out", out, "--factor", 1)
    assert frame_values(out / "2016") == [0, 80, 240] and net.calls == []


def test_a_single_generated_frame_is_written_alone(tmp_path, monkeypatch, net, capsys):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render", values=(80,)), "--out", out, "--factor", 8)
    assert frame_values(out / "2021") == [80] and net.calls == []
    assert "2021: 1 generated frames -> 1" in capsys.readouterr().out


def test_main_reports_the_frame_counts_per_date(tmp_path, monkeypatch, net, capsys):
    run(monkeypatch, "--path", write_render(tmp_path / "render"), "--out", tmp_path / "out", "--factor", 8)
    printed = capsys.readouterr().out
    assert "2016: 3 generated frames -> 17" in printed and "2021: 3 generated frames -> 17" in printed


# ----------------------------------------------------------------------------- main: references, cameras, dates
def test_the_references_are_copied_unchanged(tmp_path, monkeypatch, net):
    render, out = write_render(tmp_path / "render"), tmp_path / "out"
    run(monkeypatch, "--path", render, "--out", out, "--factor", 2)
    for date in ("2016", "2021"):
        for j in range(2):
            assert (out / date / f"ref_{j}.png").read_bytes() == (render / date / f"ref_{j}.png").read_bytes()


def test_cameras_json_is_copied_with_a_record_of_the_interpolation(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render"), "--out", out, "--factor", 6)
    meta = json.loads((out / "cameras.json").read_text())
    assert meta["seed"] == 3 and meta["dates"] == [2016.0, 2021.0]
    assert meta["rife"] == {"factor": 6, "model": "RIFE 4.7", "note": "in-between frames interpolated for display"}


def test_without_cameras_json_none_is_written(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render", cameras=False), "--out", out, "--factor", 2)
    assert not (out / "cameras.json").exists() and (out / "2016" / "frame_000.png").exists()


def test_by_default_every_folder_with_frames_is_a_date(tmp_path, monkeypatch, net):
    render = write_render(tmp_path / "render", dates=("2021", "1890"))
    (render / "empty").mkdir()
    (render / "notes").mkdir()
    (render / "notes" / "ref_0.png").write_bytes((render / "2021" / "ref_0.png").read_bytes())
    out = tmp_path / "out"
    run(monkeypatch, "--path", render, "--out", out, "--factor", 2)
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["1890", "2021"]


def test_dates_option_interpolates_only_the_named_folders(tmp_path, monkeypatch, net):
    out = tmp_path / "out"
    run(monkeypatch, "--path", write_render(tmp_path / "render"), "--out", out, "--factor", 2, "--dates", "2021")
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["2021"]
