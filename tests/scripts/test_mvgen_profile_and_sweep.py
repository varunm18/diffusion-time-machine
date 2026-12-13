"""Unit tests of the command-line wrappers ``scripts/mvgen/profile_step.py`` and ``scripts/mvgen/sweep_settings.py``.

Their libraries are tested in ``tests/test_mvgen_profiling.py`` and ``tests/test_mvgen_sweep.py``. Tested here are
the scripts' own parts, one behaviour per test: splitting their options from ``train.py``'s; the advice under the
profile table; ``profile_step.main`` (a short run with probes, renders and checkpoints off, a refused step count,
the JSON summary); ``sweep_settings.main`` (an unknown knob refused, the baseline's view counts handed to the sweep,
the JSON results, the exit code when no variant ran). The trainer, the profiler and the sweep runner are stand-ins.
Runs in MVGenMaster's environment, from its checkout:

    cd external/MVGenMaster && .venv/bin/python -m pytest ../../tests/scripts/test_mvgen_profile_and_sweep.py
"""
import json
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

import tests.test_mvgen_trainer  # noqa: E402, F401  (lets the ``src`` package find MVGenMaster's modules)
from tests.helpers import load_script  # noqa: E402

profile_step = load_script("mvgen/profile_step")
sweep_settings = load_script("mvgen/sweep_settings")


@dataclass
class FakeConfig:
    steps: int = 1000
    probe_every: int = 100
    render_every: int = 100
    save_every: int = 100
    latest_every: int = 100
    log_every: int = 10
    grad_accum: int = 2
    num_workers: int = 4
    resolution: int = 512
    sampling: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(n_ref=3, n_targets=5))
    loss: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(precision="bf16"))
    finetune: SimpleNamespace = field(default_factory=lambda: SimpleNamespace(grad_checkpointing=True))


class FakeTrainScript:
    """``train.py``'s parser and config builder; records the arguments it was given."""

    def __init__(self):
        self.parsed = []

    def parse_args(self, argv):
        self.parsed.append(list(argv))
        return argv

    def build_config(self, args):
        return FakeConfig()


# ----------------------------------------------------------------------------- profile_step
def test_profile_options_are_split_from_the_training_options():
    rest, mine = profile_step.split_args(["--dataset", "d", "--profile-steps", "5", "--no-sync", "--lr", "1e-4"])
    assert rest == ["--dataset", "d", "--lr", "1e-4"]
    assert (mine.profile_steps, mine.profile_warmup, mine.no_sync, mine.no_memory) == (5, 3, True, False)


def test_the_advice_says_when_nothing_was_measured():
    assert profile_step._advice({}) == "[profile] no steps were measured."


def test_the_advice_points_at_data_waits_vae_encodes_and_unattributed_time():
    advice = profile_step._advice({"phases": {"sample_wait": {"share": 0.2}, "vae_encode": {"share": 0.1},
                                              "unattributed": {"share": 0.12}, "forward": {"share": 0.58}}})
    assert "20% of the step waits for data" in advice
    assert "VAE encode is 10%" in advice and "12% is unattributed" in advice
    assert advice.splitlines()[-1] == "[profile] largest phase: forward at 58% of the step."


def test_the_advice_stays_quiet_about_small_shares():
    advice = profile_step._advice({"phases": {"sample_wait": {"share": 0.1}, "forward": {"share": 0.9}}})
    assert advice == "[profile] largest phase: forward at 90% of the step."


@pytest.fixture
def profiled(monkeypatch):
    """profile_step with stand-ins for train.py, the trainer and the profiler; returns what they saw."""
    seen = SimpleNamespace(train=FakeTrainScript(), configs=[], profilers=[])

    class FakeTrainer:
        def __init__(self, cfg):
            seen.configs.append(cfg)
            self.started = False

        def train(self):
            seen.started = self.started

    class FakeProfiler:
        def __init__(self, warmup, sync, memory):
            seen.profilers.append((warmup, sync, memory))

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def render(self):
            return "TABLE"

        def summary(self):
            return {"phases": {"forward": {"share": 1.0}}}

    monkeypatch.setattr(profile_step, "load_train_script", lambda: seen.train)
    monkeypatch.setattr(profile_step, "Trainer", FakeTrainer)
    monkeypatch.setattr(profile_step, "StepProfiler", FakeProfiler)
    monkeypatch.setattr(profile_step, "assert_exact_matmul", lambda: None)
    return seen


def test_a_profile_run_is_short_with_probes_renders_and_checkpoints_off(profiled, capsys):
    assert profile_step.main(["--dataset", "d", "--profile-steps", "4", "--profile-warmup", "2"]) == 0
    cfg = profiled.configs[0]
    assert (cfg.steps, cfg.probe_every, cfg.render_every, cfg.save_every, cfg.latest_every) == (6, 0, 0, 0, 0)
    assert cfg.log_every == 6 and profiled.started is True
    assert profiled.profilers == [(2, None, True)]
    assert profiled.train.parsed[0][:2] == ["--dataset", "d"] and "--run-name" in profiled.train.parsed[0]
    assert "TABLE" in capsys.readouterr().out


def test_a_profile_run_keeps_a_run_name_it_was_given(profiled):
    profile_step.main(["--run-name", "mine", "--no-sync", "--no-memory"])
    assert profiled.train.parsed[0] == ["--run-name", "mine"]
    assert profiled.profilers == [(3, False, False)]


def test_a_profile_of_no_steps_is_refused(profiled):
    with pytest.raises(SystemExit, match="at least 1"):
        profile_step.main(["--profile-steps", "0"])


def test_a_profile_writes_its_summary_as_json(profiled, tmp_path):
    out = tmp_path / "deep" / "profile.json"
    profile_step.main(["--profile-out", str(out)])
    written = json.loads(out.read_text())
    assert written["summary"] == {"phases": {"forward": {"share": 1.0}}}
    assert (written["grad_accum"], written["num_workers"], written["precision"]) == (2, 4, "bf16")


# ----------------------------------------------------------------------------- sweep_settings
def test_sweep_options_are_split_from_the_training_options():
    rest, mine = sweep_settings.split_args(["--vary", "grad-checkpointing", "num-workers", "--lr", "1e-4"])
    assert rest == ["--lr", "1e-4"] and mine.vary == ["grad-checkpointing", "num-workers"]
    assert (mine.sweep_steps, mine.sweep_warmup, mine.compare) == (12, 3, None)


def test_an_unknown_knob_is_refused():
    with pytest.raises(SystemExit):
        sweep_settings.main(["--vary", "no-such-knob"])


@pytest.fixture
def swept(monkeypatch):
    """sweep_settings with stand-ins for train.py and the sweep runner; returns what the runner saw."""
    seen = SimpleNamespace(train=FakeTrainScript(), ok=True)

    def run_sweep(variants, rest, script, steps, warmup, defaults, timeout):
        seen.run = dict(variants=variants, rest=rest, steps=steps, warmup=warmup, defaults=defaults)
        return ["result"]

    monkeypatch.setattr(sweep_settings, "load_train_script", lambda: seen.train)
    monkeypatch.setattr(sweep_settings, "run_sweep", run_sweep)
    monkeypatch.setattr(sweep_settings, "summarise",
                        lambda results, job_hours: {"variants": [{"ok": seen.ok}], "job_hours": job_hours})
    monkeypatch.setattr(sweep_settings, "render", lambda summary: "SWEEP TABLE")
    monkeypatch.setattr(sweep_settings, "recommend", lambda summary, memory: "RECOMMENDATION")
    return seen


def test_the_sweep_gets_the_baselines_view_counts_and_the_training_options(swept, capsys):
    assert sweep_settings.main(["--dataset", "d", "--sweep-steps", "4"]) == 0
    assert swept.run["defaults"] == {"n_ref": 3, "n_targets": 5, "grad_accum": 2}
    assert swept.run["rest"] == ["--dataset", "d"] and swept.run["steps"] == 4
    out = capsys.readouterr().out
    assert "3 + 5 views x 2 accum = 16 views/step" in out and "SWEEP TABLE" in out and "RECOMMENDATION" in out


def test_the_sweep_writes_its_results_as_json(swept, tmp_path):
    out = tmp_path / "sweep.json"
    sweep_settings.main(["--sweep-out", str(out), "--memory-gib", "44"])
    written = json.loads(out.read_text())
    assert written["memory_gib"] == 44.0 and written["variants"] == [{"ok": True}]


def test_the_sweep_fails_when_no_variant_ran(swept):
    swept.ok = False
    assert sweep_settings.main([]) == 1


def test_a_comparison_file_that_cannot_be_read_is_reported_not_fatal(swept, tmp_path, capsys):
    assert sweep_settings.main(["--compare", str(tmp_path / "missing.json")]) == 0
    assert "cannot compare" in capsys.readouterr().out
