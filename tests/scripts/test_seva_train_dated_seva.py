"""Unit tests of ``scripts/seva/train_dated_seva.py``, the command line that fine-tunes date-conditioned SEVA.

The script turns its arguments into a ``TrainConfig`` and hands it to the ``Trainer`` (tested in
``tests/test_training.py``); here the trainer is a recorder, so the tests check the translation, one behaviour
per test: one dataset as a string and several as a tuple; the run folder; every default equal to the library's
own defaults (or the script's documented ones); "0 means off" for the optional limits; change events parsed from
``SCENE_ID:YEAR``; the negated switches; the hold-out; render probes from a JSON file; a ranking loss without a
detached reference refused by the loss config; resuming from a given checkpoint, from ``latest.pt`` with ``auto``
(or a fresh start without one); the trainer built, resumed, then trained; refused choices and missing arguments.

Runs in the core environment (SEVA installed; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_train_dated_seva.py
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("seva.model", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from timemachine.data.holdout import HoldoutConfig  # noqa: E402
from timemachine.data.sampling import SamplingConfig  # noqa: E402
from timemachine.seva.model.finetune import FinetuneConfig  # noqa: E402
from timemachine.seva.training.loss import LossConfig  # noqa: E402
from timemachine.seva.training.probes import RenderProbeSpec  # noqa: E402
from timemachine.seva.training.trainer import TrainConfig  # noqa: E402

script = load_script("seva/train_dated_seva")


class TrainerRecorder:
    """Stands in for ``Trainer``: records its config and the calls made on it, in order."""

    made: list = []

    def __init__(self, cfg):
        self.cfg = cfg
        self.calls = [("init",)]
        TrainerRecorder.made.append(self)

    def resume(self, path):
        self.calls.append(("resume", path))

    def train(self):
        self.calls.append(("train",))


@pytest.fixture(autouse=True)
def trainer(monkeypatch):
    TrainerRecorder.made = []
    monkeypatch.setattr(script, "Trainer", TrainerRecorder)
    return TrainerRecorder


def run_main(monkeypatch, tmp_path, *args, dataset=("data/datasets/25512_model0",)) -> TrainerRecorder:
    monkeypatch.setattr(sys, "argv", ["train_dated_seva.py", "--dataset", *dataset, "--run-name", "overfit",
                                      "--runs-root", str(tmp_path / "train"), *args])
    script.main()
    trainer, = TrainerRecorder.made
    return trainer


# ----------------------------------------------------------------------------- datasets and run folder
def test_one_dataset_is_passed_as_a_string(monkeypatch, tmp_path):
    assert run_main(monkeypatch, tmp_path).cfg.dataset == "data/datasets/25512_model0"


def test_several_datasets_make_a_multi_scene_tuple(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path, dataset=("a", "b/views_clean.parquet")).cfg
    assert cfg.dataset == ("a", "b/views_clean.parquet")


def test_the_run_folder_is_the_run_name_under_the_runs_root(monkeypatch, tmp_path):
    assert run_main(monkeypatch, tmp_path).cfg.run_dir == str(tmp_path / "train" / "overfit")


def test_the_runs_root_defaults_to_data_experiments_train(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_dated_seva.py", "--dataset", "d", "--run-name", "r"])
    script.main()
    assert TrainerRecorder.made[0].cfg.run_dir == str(Path("data/experiments/train/r"))


# ----------------------------------------------------------------------------- defaults
def test_without_options_the_config_is_the_librarys_default_with_the_scripts_sampling(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path).cfg
    expected = TrainConfig(dataset="data/datasets/25512_model0", run_dir=str(tmp_path / "train" / "overfit"),
                           sampling=SamplingConfig(n_inputs=3, n_targets=5, old_target_fraction=0.5, max_neighbors=24))
    assert cfg == expected


def test_the_default_loss_finetune_and_holdout_configs_are_the_librarys(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path).cfg
    assert (cfg.loss, cfg.finetune, cfg.holdout) == (LossConfig(), FinetuneConfig(), HoldoutConfig())
    assert cfg.render_probes == ()


# ----------------------------------------------------------------------------- 0 means off
@pytest.mark.parametrize("flag, read", [
    ("--grad-clip", lambda c: c.grad_clip),
    ("--grad-clip-factor", lambda c: c.grad_clip_factor),
    ("--abort-loss-ratio", lambda c: c.abort_loss_ratio),
    ("--abort-x0-ratio", lambda c: c.abort_x0_ratio),
    ("--render-frames", lambda c: c.render_frames),
    ("--old-target-fraction", lambda c: c.sampling.old_target_fraction),
    ("--event-window", lambda c: c.sampling.event_window),
    ("--max-neighbors", lambda c: c.sampling.max_neighbors),
])
def test_zero_switches_an_optional_limit_off(monkeypatch, tmp_path, flag, read):
    assert read(run_main(monkeypatch, tmp_path, flag, "0").cfg) is None


@pytest.mark.parametrize("flag, value, read", [
    ("--grad-clip", "0.5", lambda c: c.grad_clip),
    ("--grad-clip-factor", "4", lambda c: c.grad_clip_factor),
    ("--abort-loss-ratio", "2.5", lambda c: c.abort_loss_ratio),
    ("--render-frames", "8", lambda c: c.render_frames),
    ("--old-target-fraction", "0.25", lambda c: c.sampling.old_target_fraction),
    ("--max-neighbors", "16", lambda c: c.sampling.max_neighbors),
])
def test_a_non_zero_limit_is_passed_through(monkeypatch, tmp_path, flag, value, read):
    assert read(run_main(monkeypatch, tmp_path, flag, value).cfg) == float(value)


# ----------------------------------------------------------------------------- sampling, loss, fine-tuning
def test_change_events_are_parsed_from_scene_id_and_year_and_may_repeat(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path, "--event", "25512:2019.29", "--event", "7:1944", "--event-prob", "0.3").cfg
    assert cfg.sampling.events == ((25512, 2019.29), (7, 1944.0))
    assert cfg.sampling.event_prob == 0.3


def test_a_malformed_event_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        run_main(monkeypatch, tmp_path, "--event", "25512-2019")


def test_the_input_gap_options_reach_the_sampling_config(monkeypatch, tmp_path):
    sampling = run_main(monkeypatch, tmp_path, "--min-input-gap", "30", "--input-gap-fraction", "0.5",
                        "--gap-old-targets-only", "--n-inputs", "2", "--n-targets", "4").cfg.sampling
    assert (sampling.min_input_gap, sampling.input_gap_fraction, sampling.gap_old_targets_only) == (30.0, 0.5, True)
    assert (sampling.n_inputs, sampling.n_targets) == (2, 4)


def test_negated_switches_turn_date_jitter_and_gradient_checkpointing_off(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path, "--no-date-jitter", "--no-grad-checkpointing").cfg
    assert cfg.loss.date_jitter is False and cfg.finetune.grad_checkpointing is False


def test_the_loss_options_reach_the_loss_config(monkeypatch, tmp_path):
    loss = run_main(monkeypatch, tmp_path, "--uncond-prob", "0.2", "--date-dropout", "0.3", "--weighting", "min_snr",
                    "--date-views", "targets", "--uncond-dates", "unknown").cfg.loss
    assert loss == replace(LossConfig(), uncond_prob=0.2, date_dropout=0.3, weighting="min_snr", date_views="targets",
                           uncond_dates="unknown")


def test_the_ranking_options_reach_the_loss_config(monkeypatch, tmp_path):
    loss = run_main(monkeypatch, tmp_path, "--rank-weight", "0.5", "--rank-detach", "--rank-margin", "0.1",
                    "--rank-prob", "0.5", "--rank-min-sigma", "2", "--rank-reference", "unknown").cfg.loss
    assert (loss.rank_weight, loss.rank_detach, loss.rank_margin) == (0.5, True, 0.1)
    assert (loss.rank_prob, loss.rank_min_sigma, loss.rank_reference) == (0.5, 2.0, "unknown")


def test_a_ranking_loss_without_a_detached_reference_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="rank_detach"):
        run_main(monkeypatch, tmp_path, "--rank-weight", "0.5")
    assert TrainerRecorder.made == []


def test_the_fine_tuning_options_reach_the_finetune_config(monkeypatch, tmp_path):
    finetune = run_main(monkeypatch, tmp_path, "--lora-rank", "0", "--date-max-abs", "0.3", "--date-injection",
                        "timestep", "--film-dim", "64", "--film-freqs", "4").cfg.finetune
    assert finetune == FinetuneConfig(lora_rank=0, date_max_abs=0.3, date_injection="timestep", film_dim=64,
                                      film_freqs=4)


def test_the_schedule_and_precision_options_reach_the_train_config(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path, "--steps", "50", "--lr-lora", "2e-5", "--lr-date", "3e-4", "--lr-film",
                   "4e-5", "--warmup", "10", "--lr-schedule", "cosine", "--lr-min-ratio", "0.1", "--grad-accum", "2",
                   "--autocast", "bf16", "--seed", "7", "--group-weight-power", "1").cfg
    assert (cfg.steps, cfg.lr_lora, cfg.lr_date, cfg.lr_film) == (50, 2e-5, 3e-4, 4e-5)
    assert (cfg.warmup_steps, cfg.lr_schedule, cfg.lr_min_ratio, cfg.grad_accum) == (10, "cosine", 0.1, 2)
    assert (cfg.autocast, cfg.seed, cfg.group_weight_power) == ("bf16", 7, 1.0)


def test_the_probe_and_logging_intervals_reach_the_train_config(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path, "--log-every", "5", "--gap-every", "50", "--gap-samples", "32",
                   "--render-every", "100", "--save-every", "200", "--latest-every", "20", "--render-steps", "10",
                   "--render-uncond-dates", "unknown", "--num-workers", "0", "--heldout-every", "300",
                   "--heldout-pairs", "8").cfg
    assert (cfg.log_every, cfg.gap_every, cfg.gap_samples, cfg.render_every) == (5, 50, 32, 100)
    assert (cfg.save_every, cfg.latest_every, cfg.render_steps, cfg.render_uncond_dates) == (200, 20, 10, "unknown")
    assert (cfg.num_workers, cfg.heldout_every, cfg.heldout_pairs) == (0, 300, 8)


# ----------------------------------------------------------------------------- hold-out and probes
def test_the_holdout_options_make_the_holdout_config(monkeypatch, tmp_path):
    cfg = run_main(monkeypatch, tmp_path, "--holdout-fraction", "0.1", "--holdout-probe-targets",
                   "--holdout-scenes", "5", "7", "--holdout-seed", "3").cfg
    assert cfg.holdout == HoldoutConfig(fraction=0.1, probe_targets=True, scenes=(5, 7), seed=3)


def test_render_probes_are_read_from_the_json_file(monkeypatch, tmp_path):
    specs = [{"name": "fire", "target_range": [2019.3, 2030], "input_range": [2000, 2019.2],
              "render_years": [1880, None, 2015]}, {"name": "old", "target_range": [1850, 1900],
                                                    "input_range": [2000, 2020], "render_years": [1880]}]
    (tmp_path / "probes.json").write_text(json.dumps(specs))
    cfg = run_main(monkeypatch, tmp_path, "--probes", str(tmp_path / "probes.json")).cfg
    assert cfg.render_probes == tuple(RenderProbeSpec.from_dict(d) for d in specs)
    assert cfg.render_probes[0].render_years == (1880, None, 2015)


# ----------------------------------------------------------------------------- resuming and training
def test_without_resume_the_trainer_is_built_and_trains_from_scratch(monkeypatch, tmp_path):
    assert run_main(monkeypatch, tmp_path).calls == [("init",), ("train",)]


def test_a_given_checkpoint_is_resumed_before_training(monkeypatch, tmp_path):
    trainer = run_main(monkeypatch, tmp_path, "--resume", "runs/x/checkpoints/step_002500.pt")
    assert trainer.calls == [("init",), ("resume", Path("runs/x/checkpoints/step_002500.pt")), ("train",)]


def test_resume_auto_continues_from_the_runs_latest_checkpoint(monkeypatch, tmp_path):
    latest = tmp_path / "train" / "overfit" / "checkpoints" / "latest.pt"
    latest.parent.mkdir(parents=True)
    latest.write_bytes(b"checkpoint")
    assert run_main(monkeypatch, tmp_path, "--resume", "auto").calls == [("init",), ("resume", latest), ("train",)]


def test_resume_auto_without_a_latest_checkpoint_starts_fresh(monkeypatch, tmp_path):
    assert run_main(monkeypatch, tmp_path, "--resume", "auto").calls == [("init",), ("train",)]


# ----------------------------------------------------------------------------- refused command lines
@pytest.mark.parametrize("flag, value", [("--date-injection", "cross"), ("--lr-schedule", "step"),
                                         ("--autocast", "fp8"), ("--weighting", "snr"), ("--date-views", "some"),
                                         ("--rank-reference", "random"), ("--uncond-dates", "never")])
def test_a_value_outside_the_choices_is_refused(monkeypatch, tmp_path, capsys, flag, value):
    with pytest.raises(SystemExit) as exit_info:
        run_main(monkeypatch, tmp_path, flag, value)
    assert exit_info.value.code == 2 and "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("argv, missing", [(["--run-name", "r"], "--dataset"), (["--dataset", "d"], "--run-name")])
def test_the_dataset_and_run_name_are_required(monkeypatch, capsys, argv, missing):
    monkeypatch.setattr(sys, "argv", ["train_dated_seva.py", *argv])
    with pytest.raises(SystemExit):
        script.main()
    assert missing in capsys.readouterr().err
