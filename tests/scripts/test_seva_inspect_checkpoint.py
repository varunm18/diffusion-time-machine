"""Unit tests of ``scripts/seva/inspect_checkpoint.py``: how big a checkpoint's date embedding, date FiLM and LoRA
updates are relative to SEVA, read on the CPU from the checkpoint and SEVA's weights file.

Covered, one behaviour per test:

* ``_FiLMLayer``: the per-block linear layer rebuilt from a stored weight and bias (shapes, half-precision
  tensors read as fp32), its output split into scale and shift;
* ``film_stats``: nothing for a checkpoint without FiLM; for one with FiLM, the same numbers
  ``date_film_stats`` gives on the real ``DateFiLMConv`` layers; zero layers give zero scale and shift; one
  layer per ``<name>.weight`` / ``<name>.bias`` pair; a layer missing its bias refused;
* ``main``: SEVA's weights file found in the hub (``--hub`` or the default); the timestep MLP read from its
  ``time_embed.*`` tensors; per checkpoint the step, timestep RMS, date-embedding RMS (with its ``date_max_abs``),
  FiLM sizes (with its ``film_dim``) and the LoRA updates relative to SEVA's base weights, with the LoRA scale
  ``alpha / rank`` (``rank`` when alpha is unset); a date-only checkpoint (rank 0) has no LoRA numbers; floats
  rounded to 4 decimals; one JSON block per checkpoint.

SEVA's safetensors file is replaced by an in-memory reader of hand-made tensors and the hub lookup by a
recorder; checkpoints are tiny ``torch.save`` files in ``tmp_path``. Runs in the core environment (SEVA
installed for ``timestep_embedding``; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_inspect_checkpoint.py
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("seva.modules.layers", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from timemachine.conditioning.date_embedding import DateEmbedding  # noqa: E402
from timemachine.seva.model.date_film import DateEncoder, DateFiLMConv, DateState  # noqa: E402
from timemachine.seva.model.diagnostics import date_embedding_rms, date_film_stats, timestep_embedding_rms  # noqa: E402

script = load_script("seva/inspect_checkpoint")

DIM = 16                                    # FiLM feature width in these tests


def film_state(channels=(3, 2), dim=DIM, zero=False) -> dict:
    """A checkpoint's ``trainable["film"]``: a date encoder and one FiLM linear layer per block."""
    torch.manual_seed(0)
    encoder = DateEncoder(dim, n_freqs=8, hidden_dim=256)
    layers = {}
    for i, c in enumerate(channels):
        layer = nn.Linear(dim, 2 * c)
        if zero:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        layers[f"input_blocks.{i}.0.in_layers.2.film.weight"] = layer.weight.detach().clone()
        layers[f"input_blocks.{i}.0.in_layers.2.film.bias"] = layer.bias.detach().clone()
    return {"encoder": encoder.state_dict(), "layers": layers}


# ----------------------------------------------------------------------------- _FiLMLayer
def test_a_film_layer_is_rebuilt_from_its_stored_weight_and_bias():
    weight, bias = torch.randn(6, 4), torch.randn(6)
    layer = script._FiLMLayer(weight, bias)
    assert (layer.film.in_features, layer.film.out_features) == (4, 6)
    assert torch.equal(layer.film.weight, weight) and torch.equal(layer.film.bias, bias)


def test_half_precision_film_weights_are_read_as_fp32():
    layer = script._FiLMLayer(torch.randn(4, 3).half(), torch.randn(4).bfloat16())
    assert layer.film.weight.dtype == torch.float32 and layer.film.bias.dtype == torch.float32


def test_the_film_output_is_split_into_scale_then_shift():
    weight, bias = torch.zeros(4, 2), torch.tensor([1.0, 2.0, 3.0, 4.0])
    scale, shift = script._FiLMLayer(weight, bias).scale_shift(torch.zeros(5, 2))
    assert torch.equal(scale, torch.tensor([[1.0, 2.0]] * 5)) and torch.equal(shift, torch.tensor([[3.0, 4.0]] * 5))


# ----------------------------------------------------------------------------- film_stats
@pytest.mark.parametrize("state", [None, {}])
def test_a_checkpoint_without_film_has_no_film_numbers(state):
    assert script.film_stats(state, DIM) == {}


def test_film_numbers_match_those_of_the_real_film_layers():
    state = film_state()
    encoder = DateEncoder(DIM)
    encoder.load_state_dict(state["encoder"])
    real = {}
    for i, c in enumerate((3, 2)):
        conv = DateFiLMConv(nn.Conv2d(c, c, 1), DateState(), DIM)
        prefix = f"input_blocks.{i}.0.in_layers.2.film"
        conv.film.load_state_dict({"weight": state["layers"][f"{prefix}.weight"],
                                   "bias": state["layers"][f"{prefix}.bias"]})
        real[prefix] = conv
    stats = script.film_stats(state, DIM)
    assert stats == pytest.approx(date_film_stats(encoder, real))
    assert set(stats) == {"film_scale_rms_max", "film_shift_rms_max", "film_spread_max"}


def test_zero_film_layers_have_zero_scale_shift_and_spread():
    assert script.film_stats(film_state(zero=True), DIM) == {"film_scale_rms_max": 0.0, "film_shift_rms_max": 0.0,
                                                            "film_spread_max": 0.0}


def test_the_largest_block_sets_the_film_numbers():
    small = film_state(channels=(3,))
    big = film_state(channels=(3,))
    for key in big["layers"]:
        big["layers"][key] = 10 * big["layers"][key]
    both = {"encoder": small["encoder"],
            "layers": {**small["layers"], **{k.replace("input_blocks.0", "input_blocks.9"): v
                                             for k, v in big["layers"].items()}}}
    alone = script.film_stats({"encoder": small["encoder"],
                               "layers": {k.replace("input_blocks.0", "input_blocks.9"): v
                                          for k, v in big["layers"].items()}}, DIM)
    assert script.film_stats(both, DIM) == pytest.approx(alone)


def test_a_film_layer_missing_its_bias_is_refused():
    state = film_state(channels=(3,))
    state["layers"] = {k: v for k, v in state["layers"].items() if k.endswith("weight")}
    with pytest.raises(KeyError, match="film.bias"):
        script.film_stats(state, DIM)


def test_an_encoder_of_another_width_is_refused():
    with pytest.raises(RuntimeError, match="size mismatch"):
        script.film_stats(film_state(dim=DIM), 2 * DIM)


# ----------------------------------------------------------------------------- main
class FakeWeights:
    """``safe_open(path, "pt")`` on SEVA's weights: ``keys()`` and ``get_tensor(key)`` of in-memory tensors."""

    def __init__(self, tensors: dict):
        self.tensors = tensors

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def keys(self):
        return list(self.tensors)

    def get_tensor(self, key):
        return self.tensors[key]


def seva_tensors() -> dict:
    """SEVA's timestep MLP (320 -> 1280 -> 1280), stored in fp16, and two base weights the LoRA layers adapt."""
    torch.manual_seed(1)
    time_embed = nn.Sequential(nn.Linear(320, 1280), nn.SiLU(), nn.Linear(1280, 1280))
    tensors = {f"time_embed.{k}": v.detach().half() for k, v in time_embed.state_dict().items()}
    tensors["blocks.0.attn1.to_q.weight"] = 2 * torch.eye(2)                     # norm sqrt(8)
    tensors["time_mix_blocks.0.ff.net.2.weight"] = torch.full((2, 2), 0.5)       # norm 1
    tensors["output.weight"] = torch.ones(3)                                    # neither time_embed nor adapted
    return tensors


LORA = {  # rank 1: up @ down = [[1, 0], [0, 0]] (norm 1) for to_q; [[1, 1], [1, 1]] (norm 2) for ff.net.2
    "blocks.0.attn1.to_q.down": torch.tensor([[1.0, 0.0]]), "blocks.0.attn1.to_q.up": torch.tensor([[1.0], [0.0]]),
    "time_mix_blocks.0.ff.net.2.down": torch.tensor([[1.0, 1.0]]),
    "time_mix_blocks.0.ff.net.2.up": torch.tensor([[1.0], [1.0]]),
}


def write_checkpoint(path: Path, step=2500, lora=LORA, rank=1, alpha=None, film=None, date_max_abs=None,
                     film_dim=None) -> Path:
    torch.manual_seed(2)
    date = DateEmbedding(max_abs=date_max_abs)
    nn.init.normal_(date.mlp[-1].weight, std=0.01)
    cfg = {"lora_rank": rank, "lora_alpha": alpha, "date_max_abs": date_max_abs}
    if film_dim is not None:
        cfg["film_dim"] = film_dim
    trainable = {"date": date.state_dict(), "lora": lora}
    if film is not None:
        trainable["film"] = film
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"finetune_config": cfg, "step": step, "trainable": trainable}, path)
    return path


@pytest.fixture
def seva(monkeypatch, tmp_path) -> SimpleNamespace:
    """SEVA's weights file replaced by :class:`FakeWeights`; records which file is opened and which hub is searched."""
    rec = SimpleNamespace(opened=[], hubs=[], default_hub=tmp_path / "default_hub", tensors=seva_tensors())

    def safe_open(path, framework):
        rec.opened.append((path, framework))
        return FakeWeights(rec.tensors)

    def snapshot_dir(hub, repo):
        rec.hubs.append((hub, repo))
        return Path(hub) / "snapshot"

    monkeypatch.setattr(script, "safe_open", safe_open)
    monkeypatch.setattr(script, "snapshot_dir", snapshot_dir)
    monkeypatch.setattr(script, "default_hub", lambda: rec.default_hub)
    return rec


def run_main(monkeypatch, capsys, *args) -> list[dict]:
    """Run ``main``; returns the JSON blocks it printed."""
    monkeypatch.setattr(sys, "argv", ["inspect_checkpoint.py", *map(str, args)])
    script.main()
    out, decoder, blocks, i = capsys.readouterr().out, json.JSONDecoder(), [], 0
    while i < len(out):
        if out[i].isspace():
            i += 1
            continue
        block, i = decoder.raw_decode(out, i)
        blocks.append(block)
    return blocks


def test_seva_1_1_weights_are_read_from_the_default_hub(monkeypatch, capsys, seva, tmp_path):
    run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt"))
    assert seva.hubs == [(seva.default_hub, "stabilityai/stable-virtual-camera")]
    assert seva.opened == [(str(seva.default_hub / "snapshot" / "modelv1.1.safetensors"), "pt")]


def test_hub_chooses_the_hub_cache(monkeypatch, capsys, seva, tmp_path):
    run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt"), "--hub", tmp_path / "hub")
    assert seva.hubs[0][0] == tmp_path / "hub"


def test_the_report_names_the_checkpoint_and_its_step(monkeypatch, capsys, seva, tmp_path):
    path = write_checkpoint(tmp_path / "step_002500.pt", step=2500)
    stats, = run_main(monkeypatch, capsys, path)
    assert (stats["checkpoint"], stats["step"]) == (str(path), 2500)


def test_the_timestep_rms_comes_from_sevas_stored_timestep_mlp(monkeypatch, capsys, seva, tmp_path):
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt"))
    time_embed = nn.Sequential(nn.Linear(320, 1280), nn.SiLU(), nn.Linear(1280, 1280))
    time_embed.load_state_dict({k.removeprefix("time_embed."): v.float() for k, v in seva.tensors.items()
                                if k.startswith("time_embed.")})
    assert stats["timestep_rms"] == round(timestep_embedding_rms(time_embed), 4)


def test_the_date_embedding_rms_is_that_of_the_checkpoints_date_embedding(monkeypatch, capsys, seva, tmp_path):
    path = write_checkpoint(tmp_path / "a.pt")
    stats, = run_main(monkeypatch, capsys, path)
    date = DateEmbedding()
    date.load_state_dict(torch.load(path, weights_only=False)["trainable"]["date"])
    expected = date_embedding_rms(date)
    assert {k: stats[k] for k in expected} == {k: round(v, 4) for k, v in expected.items()}
    assert set(expected) == {"date_rms_1850", "date_rms_1900", "date_rms_1960", "date_rms_2015", "date_rms_2021",
                             "date_rms_unknown", "date_rms_spread"}


def test_the_date_embeddings_bound_is_taken_from_the_checkpoint(monkeypatch, capsys, seva, tmp_path):
    path = write_checkpoint(tmp_path / "a.pt", date_max_abs=1e-4)
    stats, = run_main(monkeypatch, capsys, path)
    assert all(stats[k] <= 1e-4 for k in stats if k.startswith("date_rms_"))


def test_lora_updates_are_relative_to_sevas_base_weights_and_grouped_by_layer_kind(monkeypatch, capsys, seva,
                                                                                    tmp_path):
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt", rank=1, alpha=None))
    # scale 1: to_q 1 / sqrt(8), ff.net.2 2 / 1
    assert stats["lora_rel_spatial.attn1_mean"] == stats["lora_rel_spatial.attn1_max"] == round(1 / math.sqrt(8), 4)
    assert stats["lora_rel_timemix.ff_mean"] == stats["lora_rel_timemix.ff_max"] == 2.0
    assert stats["lora_rel_max"] == 2.0


def test_the_lora_scale_is_alpha_over_rank(monkeypatch, capsys, seva, tmp_path):
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt", rank=1, alpha=0.5))
    assert stats["lora_rel_spatial.attn1_max"] == round(0.5 / math.sqrt(8), 4)
    assert stats["lora_rel_max"] == 1.0


def test_a_date_only_checkpoint_has_no_lora_numbers(monkeypatch, capsys, seva, tmp_path):
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt", lora={}, rank=0))
    assert not any(k.startswith("lora_") for k in stats)


def test_film_numbers_are_added_for_a_film_checkpoint_with_its_feature_width(monkeypatch, capsys, seva, tmp_path):
    film = film_state(dim=DIM)
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt", film=film, film_dim=DIM))
    assert {k: stats[k] for k in ("film_scale_rms_max", "film_shift_rms_max", "film_spread_max")} == {
        k: round(v, 4) for k, v in script.film_stats(film, DIM).items()}


def test_a_checkpoint_from_before_date_film_has_no_film_numbers(monkeypatch, capsys, seva, tmp_path):
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt"))
    assert not any(k.startswith("film_") for k in stats)


def test_without_a_stored_film_width_the_encoder_is_read_as_256_wide(monkeypatch, capsys, seva, tmp_path):
    film = film_state(dim=256)
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt", film=film))
    assert stats["film_scale_rms_max"] == round(script.film_stats(film, 256)["film_scale_rms_max"], 4)


def test_floats_are_rounded_to_four_decimals(monkeypatch, capsys, seva, tmp_path):
    stats, = run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt"))
    assert all(round(v, 4) == v for v in stats.values() if isinstance(v, float))


def test_each_checkpoint_gets_its_own_report_from_one_read_of_sevas_weights(monkeypatch, capsys, seva, tmp_path):
    paths = [write_checkpoint(tmp_path / "a.pt", step=1), write_checkpoint(tmp_path / "b.pt", step=2, rank=1,
                                                                            alpha=2.0)]
    reports = run_main(monkeypatch, capsys, *paths)
    assert [(r["checkpoint"], r["step"]) for r in reports] == [(str(paths[0]), 1), (str(paths[1]), 2)]
    assert reports[1]["lora_rel_max"] == 2 * reports[0]["lora_rel_max"]
    assert len(seva.opened) == 1


def test_a_lora_layer_missing_from_sevas_weights_is_refused(monkeypatch, capsys, seva, tmp_path):
    lora = {**LORA, "blocks.7.attn2.to_v.down": torch.ones(1, 2), "blocks.7.attn2.to_v.up": torch.ones(2, 1)}
    with pytest.raises(KeyError, match="blocks.7.attn2.to_v.weight"):
        run_main(monkeypatch, capsys, write_checkpoint(tmp_path / "a.pt", lora=lora))


def test_at_least_one_checkpoint_is_required(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["inspect_checkpoint.py"])
    with pytest.raises(SystemExit):
        script.main()
    assert "checkpoints" in capsys.readouterr().err
