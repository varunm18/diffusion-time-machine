"""Unit tests of ``scripts/seva/render_probes.py``, rendering the date probes after training (or with plain SEVA).

``RenderProbe`` itself is tested in ``tests/test_training.py``; here the model loaders, the view-table reader, the
dataset and the probe are recorders, and the script's choices are checked, one behaviour per test: with a
checkpoint, the run's ``config.json`` gives the dataset(s), sampling, resolution, camera scale, probes and which
views see a date, and the default output folder is named after the checkpoint, the CFG mode and the frame count;
without one, plain dated SEVA with ``--dataset`` and ``--probes`` (both required) and the library's defaults;
``--dataset`` / ``--probes`` override the run's, ``--only`` keeps the named probes; ``--frames 0`` unpadded;
every probe rendered at every seed into ``seed<s>/`` with the steps and guidance asked for; ``summary.json``;
the model in eval mode; a refused CFG mode.

Runs in the core environment (SEVA installed; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_render_probes.py
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("seva.model", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from tests.scripts.seva_stand_ins import EvalRecorder  # noqa: E402
from timemachine.data.sampling import SamplingConfig  # noqa: E402
from timemachine.seva.training.probes import RenderProbeSpec  # noqa: E402

script = load_script("seva/render_probes")

RUN_PROBES = [{"name": "fire", "target_range": [2019.3, 2030], "input_range": [2000, 2019.2],
               "render_years": [1880, None]},
              {"name": "old", "target_range": [1850, 1900], "input_range": [2000, 2020], "render_years": [2015]}]
# The sampling settings as ``config.json`` stores them (through JSON, so tuples come back as lists).
RUN_SAMPLING_JSON = json.loads(json.dumps(asdict(SamplingConfig(n_inputs=2, n_targets=4, max_neighbors=12))))
RUN_SAMPLING = SamplingConfig(**RUN_SAMPLING_JSON)


@pytest.fixture
def rec(monkeypatch) -> SimpleNamespace:
    """``load_finetuned``, ``load_components``, ``load_views``, ``DatedViewsDataset`` and ``RenderProbe`` recorded."""
    r = SimpleNamespace(finetuned=[], plain=[], views=[], datasets=[], probes=[], model=EvalRecorder())
    components = SimpleNamespace(model=r.model)
    r.components = components

    def load_finetuned(path):
        r.finetuned.append(path)
        return components, {"step": 100}

    def load_components(dated):
        r.plain.append(dated)
        return components

    def load_views(dataset):
        r.views.append(dataset)
        return f"views of {dataset}"

    def dataset(views, sampling, resolution, camera_scale):
        r.datasets.append(dict(views=views, sampling=sampling, resolution=resolution, camera_scale=camera_scale))
        return r.datasets[-1]

    class Probe:
        def __init__(self, dataset, spec, date_views, uncond_dates, frames):
            self.dataset, self.spec, self.date_views, self.uncond_dates, self.frames = (
                dataset, spec, date_views, uncond_dates, frames)
            self.calls = []
            r.probes.append(self)

        def __call__(self, components, out_dir, num_steps, seed, cfg):
            self.calls.append(dict(components=components, out_dir=out_dir, num_steps=num_steps, seed=seed, cfg=cfg))
            return {"probe": self.spec.name, "per_year": [{"year": 1880.0, "saturation": 0.1 * seed}]}

    monkeypatch.setattr(script, "load_finetuned", load_finetuned)
    monkeypatch.setattr(script, "load_components", load_components)
    monkeypatch.setattr(script, "load_views", load_views)
    monkeypatch.setattr(script, "DatedViewsDataset", dataset)
    monkeypatch.setattr(script, "RenderProbe", Probe)
    return r


@pytest.fixture
def checkpoint(tmp_path) -> Path:
    """``<run>/checkpoints/step_000100.pt`` and the run's ``config.json`` (as ``Trainer`` writes it)."""
    run = tmp_path / "run"
    (run / "checkpoints").mkdir(parents=True)
    config = {"dataset": ["d/a", "d/b"], "sampling": RUN_SAMPLING_JSON, "resolution": 64, "camera_scale": 1.5,
              "render_probes": RUN_PROBES, "loss": {"date_views": "targets"}}
    (run / "config.json").write_text(json.dumps(config))
    path = run / "checkpoints" / "step_000100.pt"
    path.write_bytes(b"not read: load_finetuned is a recorder")
    return path


@pytest.fixture
def probes_file(tmp_path) -> Path:
    path = tmp_path / "probes.json"
    path.write_text(json.dumps([{"name": "dawn", "target_range": [1900, 1950], "input_range": [2000, 2020],
                                 "render_years": [1900, 2000]}]))
    return path


def run_main(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["render_probes.py", *map(str, args)])
    script.main()


# ----------------------------------------------------------------------------- with a checkpoint
def test_a_checkpoint_is_loaded_with_its_trained_date_module(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--out", tmp_path / "out")
    assert rec.finetuned == [checkpoint] and rec.plain == []


def test_the_runs_config_gives_the_dataset_sampling_resolution_and_camera_scale(monkeypatch, rec, checkpoint,
                                                                                tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--out", tmp_path / "out")
    assert rec.views == [["d/a", "d/b"]]
    assert rec.datasets == [dict(views="views of ['d/a', 'd/b']", sampling=RUN_SAMPLING, resolution=64,
                                 camera_scale=1.5)]


def test_the_runs_config_gives_the_probes_and_which_views_see_a_date(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--out", tmp_path / "out")
    assert [p.spec for p in rec.probes] == [RenderProbeSpec.from_dict(d) for d in RUN_PROBES]
    assert {p.date_views for p in rec.probes} == {"targets"}


def test_the_default_output_is_named_after_the_checkpoint_cfg_mode_and_frames(monkeypatch, rec, checkpoint):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--uncond-dates", "same", "--frames", "8")
    out = checkpoint.parent.parent / "renders_offline" / "step_000100_uncond-same_frames8"
    assert rec.probes[0].calls[0]["out_dir"] == out / "seed0"
    assert (out / "summary.json").is_file()


def test_dataset_and_probes_given_on_the_command_line_override_the_runs(monkeypatch, rec, checkpoint, probes_file,
                                                                         tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--dataset", "x/one", "x/two.parquet", "--probes", probes_file,
             "--out", tmp_path / "out")
    assert rec.views == [["x/one", "x/two.parquet"]]
    assert [p.spec.name for p in rec.probes] == ["dawn"]
    assert rec.datasets[0]["sampling"] == RUN_SAMPLING                   # the rest still comes from the run


def test_a_run_from_before_the_date_views_option_shows_every_view_its_date(monkeypatch, rec, checkpoint, tmp_path):
    config = json.loads((checkpoint.parent.parent / "config.json").read_text())
    del config["loss"]
    (checkpoint.parent.parent / "config.json").write_text(json.dumps(config))
    run_main(monkeypatch, "--checkpoint", checkpoint, "--out", tmp_path / "out")
    assert {p.date_views for p in rec.probes} == {"all"}


# ----------------------------------------------------------------------------- plain SEVA
def test_without_a_checkpoint_the_dataset_and_probes_are_required(monkeypatch, rec, capsys):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, "--dataset", "d")
    assert exit_info.value.code == 2
    assert "without --checkpoint, give --dataset and --probes" in capsys.readouterr().err
    assert rec.plain == [] and rec.probes == []


def test_without_a_checkpoint_plain_seva_with_a_zero_date_module_is_used(monkeypatch, rec, probes_file, tmp_path):
    run_main(monkeypatch, "--dataset", "d", "--probes", probes_file, "--out", tmp_path / "out")
    assert rec.plain == [True] and rec.finetuned == []


def test_plain_seva_uses_the_default_sampling_576_pixels_camera_scale_2_and_dates_on_all_views(
        monkeypatch, rec, probes_file, tmp_path):
    run_main(monkeypatch, "--dataset", "d", "--probes", probes_file, "--out", tmp_path / "out")
    assert rec.datasets == [dict(views="views of ['d']", sampling=SamplingConfig(), resolution=576, camera_scale=2.0)]
    assert rec.probes[0].date_views == "all"


def test_plain_seva_writes_to_data_experiments_probes_seva_by_default(monkeypatch, rec, probes_file, tmp_path):
    monkeypatch.chdir(tmp_path)
    run_main(monkeypatch, "--dataset", "d", "--probes", probes_file)
    assert (tmp_path / "data" / "experiments" / "probes_seva" / "summary.json").is_file()


# ----------------------------------------------------------------------------- rendering
def test_only_keeps_the_named_probes(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--only", "old", "--out", tmp_path / "out")
    assert [p.spec.name for p in rec.probes] == ["old"]


def test_the_cfg_mode_and_frame_padding_are_given_to_every_probe(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--uncond-dates", "same", "--frames", "8",
             "--out", tmp_path / "out")
    assert [(p.uncond_dates, p.frames) for p in rec.probes] == [("same", 8), ("same", 8)]


def test_by_default_the_unconditional_branch_is_undated_and_padded_to_21_frames(monkeypatch, rec, checkpoint,
                                                                                tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--out", tmp_path / "out")
    assert (rec.probes[0].uncond_dates, rec.probes[0].frames) == ("unknown", 21)


def test_zero_frames_renders_unpadded(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--frames", "0", "--out", tmp_path / "out")
    assert rec.probes[0].frames is None


def test_every_probe_is_rendered_at_every_seed_into_a_folder_per_seed(monkeypatch, rec, checkpoint, tmp_path):
    out = tmp_path / "out"
    run_main(monkeypatch, "--checkpoint", checkpoint, "--seeds", "0", "3", "--steps", "10", "--cfg", "1.5",
             "--out", out)
    for probe in rec.probes:
        assert probe.calls == [dict(components=rec.components, out_dir=out / f"seed{s}", num_steps=10, seed=s, cfg=1.5)
                               for s in (0, 3)]


def test_the_default_render_is_seed_0_with_25_steps_and_guidance_2(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--out", tmp_path / "out")
    call, = rec.probes[0].calls
    assert (call["seed"], call["num_steps"], call["cfg"]) == (0, 25, 2.0)


def test_the_summary_lists_every_result_with_its_seed_in_render_order(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--seeds", "1", "2", "--out", tmp_path / "out")
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert [(r["probe"], r["seed"]) for r in summary] == [("fire", 1), ("fire", 2), ("old", 1), ("old", 2)]
    assert summary[1]["per_year"] == [{"year": 1880.0, "saturation": 0.2}]


def test_the_model_is_put_in_eval_mode_once(monkeypatch, rec, checkpoint, tmp_path):
    run_main(monkeypatch, "--checkpoint", checkpoint, "--out", tmp_path / "out")
    assert rec.model.eval_calls == 1


def test_an_unknown_cfg_mode_is_refused(monkeypatch, rec, checkpoint, capsys):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, "--checkpoint", checkpoint, "--uncond-dates", "sometimes")
    assert "invalid choice" in capsys.readouterr().err
