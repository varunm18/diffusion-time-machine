"""Unit tests of ``scripts/seva/eval_heldout.py``: scoring checkpoints (and plain SEVA) on a run's held-out views.

Covered, one behaviour per test:

* ``build_dataset``: the run's dataset rebuilt from its ``config.json`` (view tables, sampling, resolution, seed,
  camera scale, scene weighting with its 0.5 default), the hold-out config (a run from before held-out scenes
  has none), the render probes' rows, the hold-out rebuilt exactly and checked against ``heldout.json`` (a
  difference refused), the held-out views kept out of the samples;
* ``main``: plain SEVA (``seva``) or a checkpoint per model, each in eval mode; one probe built with the first
  model (the reference) after a stale baseline file is removed, with the pair count, which views see a date and
  the run's era edges; every model scored on it with its per-sample losses; the output file (default
  ``<run>/eval_heldout.json``) with the reference, the pairs and the results; the summary table.

``build_dataset`` runs on a real tiny view table (``tmp_path``); in ``main`` the dataset, model loaders and the
probe are recorders. Runs in the core environment (SEVA installed; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_eval_heldout.py
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("seva.model", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from tests.scripts.seva_stand_ins import EvalRecorder, write_dataset  # noqa: E402
from timemachine.data.dataset import DatedViewsDataset  # noqa: E402
from timemachine.data.holdout import HoldoutConfig  # noqa: E402
from timemachine.data.sampling import SamplingConfig  # noqa: E402
from timemachine.seva.training.probes import RenderProbeSpec, select_probe_rows  # noqa: E402
from timemachine.seva.training.trainer import load_views, run_heldout_rows  # noqa: E402

script = load_script("seva/eval_heldout")

# 20 old views in two date clusters, 40 modern views in two clusters (as in tests/test_holdout.py).
DATES = np.concatenate([np.full(10, 1890.0), np.full(10, 1935.0), np.full(20, 2012.0), np.full(20, 2020.0)])
SAMPLING = SamplingConfig(n_inputs=3, n_targets=5)
PROBE = {"name": "old", "target_range": [1880, 1900], "input_range": [2010, 2030], "render_years": [1890, 2015],
         "file_keys": ["1_40.jpg", "1_41.jpg", "1_42.jpg", "1_0.jpg", "1_1.jpg", "1_2.jpg", "1_3.jpg", "1_4.jpg"]}


def run_config(dataset: Path, **changes) -> dict:
    """A run's ``config.json`` as ``Trainer`` writes it (through JSON: tuples as lists)."""
    config = {"dataset": str(dataset), "sampling": asdict(SAMPLING), "resolution": 16, "seed": 2, "camera_scale": 1.5,
              "group_weight_power": 0.25,
              "holdout": asdict(HoldoutConfig(fraction=0.1, probe_targets=False, scenes=(), seed=3)),
              "render_probes": [], "loss": {"date_views": "targets"}}
    config.update(changes)
    return json.loads(json.dumps(config))


def write_run(run_dir: Path, config: dict) -> Path:
    """The run folder: ``config.json`` and ``heldout.json``, the latter written as the trainer does."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(config))
    dataset = DatedViewsDataset(load_views(config["dataset"]), SamplingConfig(**config["sampling"]),
                                resolution=config["resolution"], seed=config["seed"])
    h = config["holdout"]
    holdout = HoldoutConfig(fraction=h["fraction"], probe_targets=h["probe_targets"], scenes=tuple(h.get("scenes", ())),
                            seed=h["seed"], era_edges=tuple(h["era_edges"]))
    probes = [SimpleNamespace(spec=s, rows=select_probe_rows(dataset, s))
              for s in (RenderProbeSpec.from_dict(d) for d in config["render_probes"])]
    rows = run_heldout_rows(dataset, holdout, probes)
    (run_dir / "heldout.json").write_text(json.dumps(
        {"views": [{"file_key": dataset.views.file_key[r], "year": float(dataset.dates[r])} for r in rows]}))
    return run_dir


@pytest.fixture
def dataset_dir(tmp_path) -> Path:
    return write_dataset(tmp_path / "dataset", DATES)


def recorded_keys(run_dir: Path) -> set:
    return {v["file_key"] for v in json.loads((run_dir / "heldout.json").read_text())["views"]}


# ----------------------------------------------------------------------------- build_dataset
def test_the_runs_dataset_is_rebuilt_from_its_config(tmp_path, dataset_dir):
    run_dir = write_run(tmp_path / "run", run_config(dataset_dir))
    dataset, cfg, _ = script.build_dataset(run_dir)
    assert cfg == json.loads((run_dir / "config.json").read_text())
    assert list(dataset.views.file_key) == [f"1_{i}.jpg" for i in range(len(DATES))]
    assert dataset.config == SamplingConfig(**cfg["sampling"])
    assert (dataset.resolution, dataset.seed, dataset.camera_scale, dataset.group_weight_power) == (16, 2, 1.5, 0.25)


def test_a_run_without_a_scene_weighting_gets_the_default_of_one_half(tmp_path, dataset_dir):
    config = run_config(dataset_dir)
    del config["group_weight_power"]
    dataset, _, _ = script.build_dataset(write_run(tmp_path / "run", config))
    assert dataset.group_weight_power == 0.5


def test_the_runs_holdout_is_rebuilt_and_kept_out_of_the_samples(tmp_path, dataset_dir):
    run_dir = write_run(tmp_path / "run", run_config(dataset_dir))
    dataset, _, _ = script.build_dataset(run_dir)
    assert set(dataset.views.file_key[dataset.heldout]) == recorded_keys(run_dir)
    assert dataset.heldout.sum() > 0 and not np.isin(dataset.anchors, np.flatnonzero(dataset.heldout)).any()


def test_the_holdout_config_is_read_from_the_run(tmp_path, dataset_dir):
    config = run_config(dataset_dir, holdout=asdict(HoldoutConfig(fraction=0.2, seed=5, era_edges=(1900.0, 2000.0))))
    _, _, holdout = script.build_dataset(write_run(tmp_path / "run", config))
    assert holdout == HoldoutConfig(fraction=0.2, probe_targets=False, scenes=(), seed=5, era_edges=(1900.0, 2000.0))


def test_a_run_from_before_held_out_scenes_holds_out_no_scene(tmp_path, dataset_dir):
    config = run_config(dataset_dir)
    del config["holdout"]["scenes"]
    _, _, holdout = script.build_dataset(write_run(tmp_path / "run", config))
    assert holdout.scenes == ()


def test_the_render_probes_targets_are_held_out_when_the_run_held_them_out(tmp_path, dataset_dir):
    config = run_config(dataset_dir, render_probes=[PROBE],
                        holdout=asdict(HoldoutConfig(fraction=0.1, probe_targets=True, seed=3)))
    dataset, _, _ = script.build_dataset(write_run(tmp_path / "run", config))
    held = set(dataset.views.file_key[dataset.heldout])
    assert set(PROBE["file_keys"][3:]) <= held and not set(PROBE["file_keys"][:3]) & held


def test_a_holdout_that_differs_from_the_recorded_one_is_refused(tmp_path, dataset_dir):
    run_dir = write_run(tmp_path / "run", run_config(dataset_dir))
    recorded = json.loads((run_dir / "heldout.json").read_text())
    recorded["views"] = recorded["views"][1:]
    (run_dir / "heldout.json").write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match="Rebuilt hold-out differs from .*heldout.json"):
        script.build_dataset(run_dir)


def test_a_run_without_a_recorded_holdout_is_refused(tmp_path, dataset_dir):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "config.json").write_text(json.dumps(run_config(dataset_dir)))
    with pytest.raises(FileNotFoundError, match="heldout.json"):
        script.build_dataset(run_dir)


# ----------------------------------------------------------------------------- main
@pytest.fixture
def rec(monkeypatch, tmp_path) -> SimpleNamespace:
    """``build_dataset``, the model loaders and ``HeldoutProbe`` as recorders. Each model's probe result is its
    ``value``: plain SEVA 1, checkpoint ``.../step_<n>.pt`` n."""
    r = SimpleNamespace(run=tmp_path / "run", loaded=[], probes=[], scored=[], models=[], dataset=object())
    r.run.mkdir()
    r.cfg = {"loss": {"date_views": "targets"}}
    r.holdout = HoldoutConfig(era_edges=(1900.0, 1950.0))
    monkeypatch.setattr(script, "build_dataset", lambda run: (r.dataset, r.cfg, r.holdout))

    def components(value):
        model = EvalRecorder()
        model.value = value
        r.models.append(model)
        return SimpleNamespace(model=model, denoiser=SimpleNamespace(sigmas=f"sigmas{value}"))

    def load_components(dated):
        r.loaded.append(("seva", dated))
        return components(1.0)

    def load_finetuned(path):
        r.loaded.append(("checkpoint", path))
        return components(float(path.stem.split("_")[1])), {"step": 0}

    class Probe:
        def __init__(self, components, dataset, baseline, n_pairs, date_views, era_edges):
            r.probes.append(dict(components=components, dataset=dataset, baseline=baseline, n_pairs=n_pairs,
                                 date_views=date_views, era_edges=era_edges, baseline_existed=baseline.exists()))
            self.items = [{"old": True}, {"old": False}, {"old": True}]

        def __call__(self, model, sigmas):
            r.scored.append((model.value, sigmas))
            self.last_per_sample = {"heldout": [model.value] * 3}
            return {"heldout_change_of_mean": model.value / 100, "heldout_rel_swapped": -model.value / 1000}

        def describe(self):
            return [{"level": 100}, {"level": 500}, {"level": 900}]

    monkeypatch.setattr(script, "load_components", load_components)
    monkeypatch.setattr(script, "load_finetuned", load_finetuned)
    monkeypatch.setattr(script, "HeldoutProbe", Probe)
    monkeypatch.setattr(script.torch.cuda, "empty_cache", lambda: None)
    return r


def run_main(monkeypatch, rec, *args):
    monkeypatch.setattr(sys, "argv", ["eval_heldout.py", "--run", str(rec.run), *map(str, args)])
    script.main()


def test_seva_is_plain_dated_seva_and_other_names_are_checkpoints(monkeypatch, rec):
    run_main(monkeypatch, rec, "--models", "seva", "runs/a/checkpoints/step_5000.pt")
    assert rec.loaded == [("seva", True), ("checkpoint", Path("runs/a/checkpoints/step_5000.pt"))]


def test_every_model_is_put_in_eval_mode(monkeypatch, rec):
    run_main(monkeypatch, rec, "--models", "seva", "c/step_5.pt")
    assert [m.eval_calls for m in rec.models] == [1, 1]


def test_one_probe_is_built_with_the_first_model_as_the_reference(monkeypatch, rec):
    run_main(monkeypatch, rec, "--models", "seva", "c/step_5.pt", "c/step_9.pt", "--pairs", "12")
    probe, = rec.probes
    assert probe["components"].model is rec.models[0]
    assert (probe["dataset"], probe["n_pairs"], probe["date_views"]) == (rec.dataset, 12, "targets")
    assert probe["era_edges"] == (1900.0, 1950.0)


def test_the_probe_uses_64_pairs_by_default(monkeypatch, rec):
    run_main(monkeypatch, rec, "--models", "seva")
    assert rec.probes[0]["n_pairs"] == 64


def test_a_stale_baseline_is_removed_so_the_first_model_of_this_call_is_the_reference(monkeypatch, rec):
    stale = rec.run / "eval_heldout.baseline.json"
    stale.write_text("{}")
    run_main(monkeypatch, rec, "--models", "c/step_5.pt", "seva")
    assert rec.probes[0]["baseline"] == stale and rec.probes[0]["baseline_existed"] is False


def test_every_model_is_scored_on_the_same_probe_with_its_own_noise_levels(monkeypatch, rec):
    run_main(monkeypatch, rec, "--models", "seva", "c/step_5.pt", "c/step_9.pt")
    assert rec.scored == [(1.0, "sigmas1.0"), (5.0, "sigmas5.0"), (9.0, "sigmas9.0")]


def test_the_results_name_the_reference_the_pairs_and_each_models_numbers(monkeypatch, rec):
    run_main(monkeypatch, rec, "--models", "seva", "c/step_5.pt")
    out = json.loads((rec.run / "eval_heldout.json").read_text())
    assert out["reference"] == "seva"
    assert out["pairs"] == [{"level": 100}, {"level": 500}, {"level": 900}]
    assert out["results"]["c/step_5.pt"] == {"heldout_change_of_mean": 0.05, "heldout_rel_swapped": -0.005,
                                             "per_sample": {"heldout": [5.0] * 3}}
    assert list(out["results"]) == ["seva", "c/step_5.pt"]


def test_out_chooses_the_results_file_and_its_baseline_lives_next_to_it(monkeypatch, rec, tmp_path):
    run_main(monkeypatch, rec, "--models", "seva", "--out", tmp_path / "elsewhere.json")
    assert (tmp_path / "elsewhere.json").is_file() and not (rec.run / "eval_heldout.json").exists()
    assert rec.probes[0]["baseline"] == tmp_path / "elsewhere.baseline.json"


def test_the_pair_count_and_the_summary_table_are_printed(monkeypatch, rec, capsys):
    run_main(monkeypatch, rec, "--models", "seva", "c/step_5.pt")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "3 pairs (2 old)"
    assert lines[1] == "seva {'heldout_change_of_mean': 0.01, 'heldout_rel_swapped': -0.001}"
    table = lines[lines.index(next(line for line in lines if line.startswith("model "))):]
    assert table[0].split()[1:] == [k.replace("heldout_", "h_").replace("train_", "t_") for k in script.SUMMARY]
    assert [row.split()[0] for row in table[1:3]] == ["seva", "c/step_5.pt"]
    assert table[2].split()[1:4] == ["+0.0500", "+nan", "+nan"]   # numbers a probe does not report show as nan
    assert lines[-1] == f"wrote {rec.run / 'eval_heldout.json'}"


def test_run_and_models_are_required(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["eval_heldout.py", "--run", "r"])
    with pytest.raises(SystemExit):
        script.main()
    assert "--models" in capsys.readouterr().err
