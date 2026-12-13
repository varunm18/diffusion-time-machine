"""Unit tests of ``scripts/seva/ablate_checkpoint.py``: the date-gap probe with parts of a checkpoint switched off.

Covered, one behaviour per test:

* ``settings``: the four settings in order (plain SEVA, date only, LoRA only, full), only the LoRA-free ones for a
  checkpoint without LoRA, the shrunk-date settings appended with LoRA off and named ``date x<factor>``;
* ``scaled``: inside the block every LoRA scale and the last layer of the date embedding and of every date-FiLM
  layer (weight and bias) are multiplied by the factors, so the date embedding's output is scaled exactly; on
  leaving, everything is restored bit for bit, also after an error; a model without LoRA or FiLM;
* ``main``: the run's ``config.json`` (next to ``checkpoints/``) builds the dataset and the probe, the probe runs
  once per setting inside the scaled model, the results are written next to the checkpoint and printed, the
  model is restored afterwards, ``--render`` renders;
* ``render_ablation``: the named probe at ``--years``, one folder per setting (spaces as underscores) with
  guidance 2, plus the full model without guidance, ``--render-steps``; an unknown probe name.

The model is hand-built from the real ``LoRALinear`` / ``DateFiLMConv`` / ``DateEmbedding`` layers (a few weights
each); the checkpoint loader, the dataset and the probes are recorders. Runs in the core environment (SEVA
installed; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_ablate_checkpoint.py
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("seva.model", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from timemachine.conditioning.date_embedding import DateEmbedding  # noqa: E402
from timemachine.conditioning.lora import LoRALinear  # noqa: E402
from timemachine.data.sampling import SamplingConfig  # noqa: E402
from timemachine.seva.model.date_film import DateFiLMConv, DateState  # noqa: E402
from timemachine.seva.training.probes import RenderProbeSpec  # noqa: E402

script = load_script("seva/ablate_checkpoint")

LORA_SCALE = 2.0


def tiny_model(lora: bool = True, film: bool = True) -> SimpleNamespace:
    """What ``scaled`` touches: ``model.module`` with two LoRA layers and two date-FiLM layers (non-zero, as after
    training), and ``model.date_module.date_embedding`` with a non-zero last layer."""
    torch.manual_seed(0)
    module = nn.Module()
    if lora:
        module.attn = LoRALinear(nn.Linear(4, 4), rank=2, alpha=2 * LORA_SCALE)
        module.ff = LoRALinear(nn.Linear(4, 3), rank=2, alpha=2 * LORA_SCALE)
    if film:
        state = DateState()
        module.block0 = DateFiLMConv(nn.Conv2d(3, 3, 1), state, feature_dim=5)
        module.block1 = DateFiLMConv(nn.Conv2d(2, 2, 1), state, feature_dim=5)
        for block in (module.block0, module.block1):
            nn.init.normal_(block.film.weight)
            nn.init.normal_(block.film.bias)
    date = DateEmbedding(out_dim=6, n_freqs=2, hidden_dim=4)
    nn.init.normal_(date.mlp[-1].weight)
    nn.init.normal_(date.mlp[-1].bias)
    return SimpleNamespace(module=module, date_module=SimpleNamespace(date_embedding=date))


def snapshot(model) -> dict:
    state = {f"module.{k}": v.clone() for k, v in model.module.state_dict().items()}
    state.update({f"date.{k}": v.clone() for k, v in model.date_module.date_embedding.state_dict().items()})
    return state


def lora_scales(model) -> list[float]:
    return [m.scale for m in model.module.modules() if isinstance(m, LoRALinear)]


def film_linears(model) -> list[nn.Linear]:
    return [m.film for m in model.module.modules() if isinstance(m, DateFiLMConv)]


# ----------------------------------------------------------------------------- settings
def test_the_four_settings_switch_lora_and_date_on_and_off_in_order():
    assert script.settings([]) == [("plain SEVA", 0.0, 0.0), ("date only", 0.0, 1.0), ("LoRA only", 1.0, 0.0),
                                   ("full", 1.0, 1.0)]


def test_without_lora_only_the_settings_with_lora_off_are_kept():
    assert script.settings([], has_lora=False) == [("plain SEVA", 0.0, 0.0), ("date only", 0.0, 1.0)]


def test_shrunk_date_settings_are_appended_with_lora_off():
    assert script.settings([0.5, 0.25])[4:] == [("date x0.5", 0.0, 0.5), ("date x0.25", 0.0, 0.25)]


def test_shrunk_date_settings_are_added_without_lora_too():
    assert [name for name, _, _ in script.settings([2.0], has_lora=False)] == ["plain SEVA", "date only", "date x2"]


def test_settings_returns_a_new_list_each_time():
    first = script.settings([])
    first.append(("extra", 0.0, 0.0))
    assert len(script.settings([])) == 4 and len(script.SETTINGS) == 4


# ----------------------------------------------------------------------------- scaled
def test_inside_the_block_every_lora_scale_is_multiplied_by_the_lora_factor():
    model = tiny_model()
    with script.scaled(model, lora=0.5, date=1.0):
        assert lora_scales(model) == [LORA_SCALE * 0.5] * 2
    assert lora_scales(model) == [LORA_SCALE] * 2


def test_inside_the_block_the_date_embeddings_last_layer_is_multiplied_by_the_date_factor():
    model = tiny_model()
    last = model.date_module.date_embedding.mlp[-1]
    weight, bias = last.weight.clone(), last.bias.clone()
    with script.scaled(model, lora=1.0, date=0.25):
        torch.testing.assert_close(last.weight, 0.25 * weight)
        torch.testing.assert_close(last.bias, 0.25 * bias)


def test_without_a_bound_the_date_embeddings_output_is_scaled_exactly():
    model = tiny_model()
    years = torch.tensor([1880.0, 2015.0])
    before = model.date_module.date_embedding(years)
    with script.scaled(model, lora=1.0, date=0.5):
        torch.testing.assert_close(model.date_module.date_embedding(years), 0.5 * before)


def test_inside_the_block_every_date_film_layer_is_multiplied_by_the_date_factor():
    model = tiny_model()
    saved = [(m.weight.clone(), m.bias.clone()) for m in film_linears(model)]
    with script.scaled(model, lora=1.0, date=0.0):
        for m in film_linears(model):
            assert not m.weight.any() and not m.bias.any()
    for m, (w, b) in zip(film_linears(model), saved):
        assert torch.equal(m.weight, w) and torch.equal(m.bias, b)


def test_switching_everything_off_leaves_the_lora_layers_as_their_base_layer():
    model = tiny_model()
    x = torch.randn(2, 4)
    with script.scaled(model, lora=0.0, date=0.0):
        torch.testing.assert_close(model.module.attn(x), model.module.attn.base(x))


def test_on_leaving_every_weight_is_restored_bit_for_bit():
    model = tiny_model()
    before = snapshot(model)
    with script.scaled(model, lora=0.3, date=0.7):
        pass
    after = snapshot(model)
    assert all(torch.equal(before[k], after[k]) for k in before)
    assert lora_scales(model) == [LORA_SCALE] * 2


def test_weights_are_restored_even_when_the_block_raises():
    model = tiny_model()
    before = snapshot(model)
    with pytest.raises(RuntimeError, match="probe failed"):
        with script.scaled(model, lora=0.0, date=0.0):
            raise RuntimeError("probe failed")
    after = snapshot(model)
    assert all(torch.equal(before[k], after[k]) for k in before) and lora_scales(model) == [LORA_SCALE] * 2


def test_a_model_without_lora_or_film_only_has_its_date_embedding_scaled():
    model = tiny_model(lora=False, film=False)
    bias = model.date_module.date_embedding.mlp[-1].bias.clone()
    with script.scaled(model, lora=0.0, date=3.0):
        torch.testing.assert_close(model.date_module.date_embedding.mlp[-1].bias, 3.0 * bias)


def test_scaling_does_not_record_gradients():
    model = tiny_model()
    for p in model.date_module.date_embedding.parameters():
        p.requires_grad_(True)
    with script.scaled(model, lora=1.0, date=0.5):
        assert model.date_module.date_embedding.mlp[-1].weight.grad_fn is None


# ----------------------------------------------------------------------------- main
# As ``Trainer`` writes ``config.json`` (through JSON, so tuples come back as lists).
RUN_CONFIG = {"dataset": "data/datasets/25512_model0",
              "sampling": json.loads(json.dumps(asdict(SamplingConfig(n_inputs=3, n_targets=5)))),
              "resolution": 64, "seed": 4, "camera_scale": 1.5, "gap_samples": 8}


@pytest.fixture
def run(tmp_path, monkeypatch) -> SimpleNamespace:
    """A run folder with a checkpoint path; the loader, view table, dataset and date-gap probe as recorders.

    The probe reports what it sees: ``loss_true`` = the first LoRA scale, ``loss_unknown`` = the first bias of the
    date embedding's last layer, so each result shows the setting it was measured in."""
    run_dir = tmp_path / "run"
    (run_dir / "checkpoints").mkdir(parents=True)
    (run_dir / "config.json").write_text(json.dumps(RUN_CONFIG))
    ckpt = run_dir / "checkpoints" / "step_002500.pt"
    rec = SimpleNamespace(checkpoint=ckpt, loaded=[], views=[], datasets=[], probes=[], renders=[], model=None)

    def load_finetuned(path):
        rec.loaded.append(path)
        rec.model = tiny_model()
        with torch.no_grad():
            rec.model.date_module.date_embedding.mlp[-1].bias[0] = 1.0
        rec.components = SimpleNamespace(model=rec.model, denoiser=SimpleNamespace(sigmas="sigmas"))
        return rec.components, {"step": 2500}

    def load_views(dataset):
        rec.views.append(dataset)
        return "views"

    def dataset(views, sampling, **kwargs):
        rec.datasets.append(dict(views=views, sampling=sampling, **kwargs))
        return "dataset"

    class GapProbe:
        def __init__(self, components, dataset, n_samples):
            rec.probes.append(dict(components=components, dataset=dataset, n_samples=n_samples, calls=[]))

        def __call__(self, model, sigmas):
            rec.probes[-1]["calls"].append((model, sigmas))
            return {"loss_true": lora_scales(model)[0],
                    "loss_unknown": float(model.date_module.date_embedding.mlp[-1].bias[0].detach()),
                    "rel_gap_swapped": 0.0}

    monkeypatch.setattr(script, "load_finetuned", load_finetuned)
    monkeypatch.setattr(script, "load_views", load_views)
    monkeypatch.setattr(script, "DatedViewsDataset", dataset)
    monkeypatch.setattr(script, "DateGapProbe", GapProbe)
    monkeypatch.setattr(script, "render_ablation", lambda *args: rec.renders.append(args))
    return rec


def run_main(monkeypatch, run, *args):
    monkeypatch.setattr(sys, "argv", ["ablate_checkpoint.py", str(run.checkpoint), *map(str, args)])
    script.main()


def test_the_checkpoint_is_loaded_with_its_trained_parts(monkeypatch, run):
    run_main(monkeypatch, run)
    assert run.loaded == [run.checkpoint]


def test_the_runs_config_next_to_the_checkpoints_folder_builds_the_dataset(monkeypatch, run):
    run_main(monkeypatch, run)
    assert run.views == ["data/datasets/25512_model0"]
    assert run.datasets == [dict(views="views", sampling=SamplingConfig(**RUN_CONFIG["sampling"]), resolution=64,
                                 samples_per_epoch=1000, seed=4, camera_scale=1.5)]


def test_one_date_gap_probe_with_the_runs_sample_count_is_built(monkeypatch, run):
    run_main(monkeypatch, run)
    probe, = run.probes
    assert (probe["components"], probe["dataset"], probe["n_samples"]) == (run.components, "dataset", 8)


def test_the_probe_runs_once_per_setting_inside_the_scaled_model(monkeypatch, run):
    run_main(monkeypatch, run, "--date-scales", "0.5")
    results = json.loads(run.checkpoint.with_suffix(".ablation.json").read_text())
    seen = {name: (r["loss_true"], r["loss_unknown"]) for name, r in results.items()}
    assert seen == {"plain SEVA": (0.0, 0.0), "date only": (0.0, 1.0), "LoRA only": (LORA_SCALE, 0.0),
                    "full": (LORA_SCALE, 1.0), "date x0.5": (0.0, 0.5)}
    assert all(sigmas == "sigmas" for _, sigmas in run.probes[0]["calls"])


def test_the_results_are_written_next_to_the_checkpoint_in_setting_order(monkeypatch, run, capsys):
    run_main(monkeypatch, run)
    out = run.checkpoint.parent / "step_002500.ablation.json"
    assert list(json.loads(out.read_text())) == ["plain SEVA", "date only", "LoRA only", "full"]
    assert f"wrote {out}" in capsys.readouterr().out


def test_each_setting_is_printed_with_a_zero_high_noise_error_when_the_probe_has_none(monkeypatch, run, capsys):
    run_main(monkeypatch, run)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"checkpoint {run.checkpoint} (step 2500)"
    assert lines[4] == ("      full: loss_true 2.0000  unknown 1.0000  rel_gap_swapped +0.0000  "
                        "x0_mse_high_noise 0.0000")


def test_the_model_is_left_as_trained_after_the_ablation(monkeypatch, run):
    run_main(monkeypatch, run, "--date-scales", "0.1")
    assert lora_scales(run.model) == [LORA_SCALE] * 2
    assert float(run.model.date_module.date_embedding.mlp[-1].bias[0].detach()) == 1.0


def test_a_checkpoint_without_lora_is_probed_only_in_the_lora_free_settings(monkeypatch, run):
    def without_lora(path):
        run.model = tiny_model(lora=False)
        return SimpleNamespace(model=run.model, denoiser=SimpleNamespace(sigmas="sigmas")), {"step": 1}

    monkeypatch.setattr(script, "load_finetuned", without_lora)
    monkeypatch.setattr(script, "DateGapProbe", lambda *a: (lambda model, sigmas: {
        "loss_true": 1.0, "loss_unknown": 1.0, "rel_gap_swapped": 0.0, "x0_mse_high_noise": 0.5}))
    run_main(monkeypatch, run)
    assert list(json.loads(run.checkpoint.with_suffix(".ablation.json").read_text())) == ["plain SEVA", "date only"]


def test_without_render_nothing_is_rendered(monkeypatch, run):
    run_main(monkeypatch, run)
    assert run.renders == []


def test_render_renders_after_the_probe_with_the_lora_flag(monkeypatch, run):
    run_main(monkeypatch, run, "--render", "fire", "--probes", "p.json", "--years", "1900", "--render-steps", "5")
    (args, components, dataset, has_lora), = run.renders
    assert (args.render, args.probes, args.years, args.render_steps) == ("fire", Path("p.json"), [1900.0], 5)
    assert (components, dataset, has_lora) == (run.components, "dataset", True)


def test_render_defaults_are_1880_and_2015_with_25_steps(monkeypatch, run):
    run_main(monkeypatch, run, "--render", "fire")
    args = run.renders[0][0]
    assert (args.years, args.render_steps, args.date_scales) == ([1880.0, 2015.0], 25, [])


# ----------------------------------------------------------------------------- render_ablation
SPECS = [RenderProbeSpec("dawn", (1850, 1900), (2000, 2020), (1880.0,)),
         RenderProbeSpec("fire", (2019.3, 2030), (2000, 2019.2), (None, 1880.0), seed=3)]


@pytest.fixture
def render(tmp_path, monkeypatch) -> SimpleNamespace:
    """``load_probe_specs`` and ``RenderProbe`` recorded; the probe reports the LoRA scale it rendered with."""
    rec = SimpleNamespace(spec_files=[], probes=[], calls=[], model=tiny_model())
    rec.components = SimpleNamespace(model=rec.model)

    def load_probe_specs(path):
        rec.spec_files.append(path)
        return SPECS

    class Probe:
        def __init__(self, dataset, spec):
            rec.probes.append((dataset, spec))

        def __call__(self, components, out_dir, num_steps, cfg):
            scales = lora_scales(components.model)
            date_weight = components.model.date_module.date_embedding.mlp[-1].weight.detach()
            rec.calls.append(dict(out_dir=out_dir, num_steps=num_steps, cfg=cfg, lora=scales[0] if scales else None,
                                  date=float(date_weight.abs().sum())))
            return {"per_year": [{"year": 1880.0, "saturation": 0.25, "psnr_vs_real": 12.5}]}

    monkeypatch.setattr(script, "load_probe_specs", load_probe_specs)
    monkeypatch.setattr(script, "RenderProbe", Probe)
    rec.args = SimpleNamespace(probes=tmp_path / "probes.json", render="fire", years=[1900.0, 2015.0],
                               checkpoint=tmp_path / "run" / "checkpoints" / "step_002500.pt", date_scales=[0.5],
                               render_steps=7)
    return rec


def test_the_named_probe_is_rendered_at_the_years_asked_for(render):
    script.render_ablation(render.args, render.components, "dataset", True)
    assert render.spec_files == [render.args.probes]
    (dataset, spec), = render.probes
    assert dataset == "dataset" and spec.name == "fire" and spec.render_years == (1900.0, 2015.0)
    assert spec.seed == 3 and spec.target_range == (2019.3, 2030)                  # the rest of the spec is kept


def test_every_setting_renders_into_its_own_folder_next_to_the_checkpoint(render):
    script.render_ablation(render.args, render.components, "dataset", True)
    root = render.args.checkpoint.parent / "step_002500_ablation"
    assert [c["out_dir"] for c in render.calls] == [root / n for n in (
        "plain_SEVA", "date_only", "LoRA_only", "full", "date_x0.5", "full_cfg_1")]


def test_the_settings_render_with_guidance_2_and_the_full_model_once_more_without(render):
    script.render_ablation(render.args, render.components, "dataset", True)
    assert [c["cfg"] for c in render.calls] == [2.0] * 5 + [1.0]
    assert [c["lora"] for c in render.calls] == [0.0, 0.0, LORA_SCALE, LORA_SCALE, 0.0, LORA_SCALE]
    assert all(c["num_steps"] == 7 for c in render.calls)


def test_each_render_happens_inside_its_scaled_model(render):
    full = float(render.model.date_module.date_embedding.mlp[-1].weight.detach().abs().sum())
    script.render_ablation(render.args, render.components, "dataset", True)
    assert [c["date"] for c in render.calls] == pytest.approx([0.0, full, 0.0, full, 0.5 * full, full])


def test_without_lora_the_lora_settings_are_not_rendered(render):
    render.components.model = tiny_model(lora=False)
    render.args.date_scales = []
    script.render_ablation(render.args, render.components, "dataset", False)
    assert [c["out_dir"].name for c in render.calls] == ["plain_SEVA", "date_only", "full_cfg_1"]


def test_each_render_is_summarised_per_year(render, capsys):
    script.render_ablation(render.args, render.components, "dataset", True)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "plain SEVA: 1880: sat 0.25 psnr 12.5"
    assert lines[-1] == f"renders in {render.args.checkpoint.parent / 'step_002500_ablation'}"


def test_an_unknown_probe_name_stops_the_render(render):
    render.args.render = "nonexistent"
    with pytest.raises(StopIteration):
        script.render_ablation(render.args, render.components, "dataset", True)
    assert render.calls == []
