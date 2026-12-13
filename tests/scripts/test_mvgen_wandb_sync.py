"""Unit tests for ``scripts/mvgen/wandb_sync.py``: mirroring a multi-scene run's files to Weights & Biases.

Covered: ``step_of`` (the step in a file or folder name) and ``entry`` (a read-out's mean in the nested results);
``Sync`` start-up (the wandb run's settings, its config from the run's ``config.json``, the two step axes, a new or
resumed state file); ``Sync.lines`` (training lines as ``train/*`` with a smoothed loss, probe lines as
``probe/<probe>/*``, only the known keys, a line still being written left for later, bad lines skipped, steps
trained again after a resume skipped, only new lines on the next call); ``Sync.evals`` (look1 read-outs by step,
in step order, only for the ``--eval-prefix``, not while the file may still be written, not before R2 and R6 are
there, once each); ``Sync.sweeps`` (one image per scene once its results exist, captioned with the look); ``once``
saving the state; and ``main`` (one pass, or polling with ``--follow``).

wandb is never contacted: the script's ``wandb`` is replaced by a recording stand-in in every test. The script
imports wandb at the top, which only the core environment has; elsewhere it is loaded with an empty stand-in module
(removed again at once). Runs in the core environment (``.venv``, from the repository root) and in MVGenMaster's.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers import load_script


def _load_script():
    """The script as a module; without wandb installed, with an empty ``wandb`` module in its place while it loads."""
    if importlib.util.find_spec("wandb") is not None:
        return load_script("mvgen/wandb_sync")
    stub = types.ModuleType("wandb")
    sys.modules["wandb"] = stub
    try:
        return load_script("mvgen/wandb_sync")
    finally:
        if sys.modules.get("wandb") is stub:
            del sys.modules["wandb"]


script = _load_script()
OLD = 600.0                 # seconds: an evaluation file this old is no longer being written


class FakeWandb:
    """What the script calls of wandb, recorded."""

    def __init__(self):
        self.inits, self.metrics, self.logged, self.finished = [], [], [], 0

    def init(self, **kwargs):
        self.inits.append(kwargs)
        return SimpleNamespace(url="https://wandb.invalid/runs/x")

    def define_metric(self, name, **kwargs):
        self.metrics.append((name, kwargs))

    def log(self, data):
        self.logged.append(dict(data))

    def Image(self, path, caption=None):  # noqa: N802 (wandb's name)
        return ("image", path, caption)

    def finish(self):
        self.finished += 1


@pytest.fixture
def wb(monkeypatch) -> FakeWandb:
    fake = FakeWandb()
    monkeypatch.setattr(script, "wandb", fake)
    return fake


@pytest.fixture
def run_dir(tmp_path) -> Path:
    run = tmp_path / "ms1"
    run.mkdir()
    return run


def options(run: Path, **changes) -> argparse.Namespace:
    base = dict(run=run, project="diffusion-time-machine", entity=None, name=None, evals=None, eval_prefix="",
                sweeps=None, follow=False, poll=120.0)
    return argparse.Namespace(**{**base, **changes})


def write_log(run: Path, rows: list, tail: str = "") -> None:
    """``log.jsonl`` with one line per row (a dict, or a string written as it is) and an unfinished ``tail``."""
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    (run / "log.jsonl").write_text("".join(line + "\n" for line in lines) + tail)


def age(path: Path, seconds: float = OLD) -> None:
    then = time.time() - seconds
    os.utime(path, (then, then))


LOOK1 = {"R2": {"flip": {"all": {"mean": 0.5, "se": 0.1}, "modern": {"mean": 0.4, "se": 0.1}},
                "loss_inside_minus_outside": {"all": {"mean": 0.02, "se": 0.01}}},
         "R6": {"base_whole": {"all": {"mean": 18.0}}, "own_whole": {"all": {"mean": 20.0}}},
         "R5": {"old_date_colour_code": {"chroma": 3.5}}}


def write_eval(evals: Path, folder: str, look1: dict = LOOK1, old: bool = True) -> Path:
    path = evals / folder / "results.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"look1": look1}))
    if old:
        age(path)
    return path


def write_sweep(sweeps: Path, folder: str, scene: str, done: bool = True) -> Path:
    sheet = sweeps / folder / scene / "set0.jpg"
    sheet.parent.mkdir(parents=True)
    sheet.write_bytes(b"jpeg")
    if done:
        (sheet.parent / "results.json").write_text("{}")
    return sheet


# ----------------------------------------------------------------------------- step_of, entry
@pytest.mark.parametrize("path, step", [
    ("evals/ms1_step012000/results.json", 12000), ("evals/step7/results.json", 7), ("sweeps/step000500_own", 500),
    ("runs/checkpoint_step42.pt", 42), ("evals/final/results.json", -1), ("sweeps/latest", -1)])
def test_step_of_reads_the_step_from_the_name_or_from_the_folder_of_a_results_file(path, step):
    assert script.step_of(Path(path)) == step


def test_entry_reads_the_mean_of_a_read_out():
    assert script.entry(LOOK1, ("R2", "flip", "modern")) == 0.4


def test_entry_reads_a_chroma_where_there_is_no_mean():
    assert script.entry(LOOK1, ("R5", "old_date_colour_code")) == 3.5


def test_entry_reads_a_plain_number_as_a_float():
    value = script.entry({"R1": {"n": 3}}, ("R1", "n"))
    assert value == 3.0 and isinstance(value, float)


@pytest.mark.parametrize("tree, path", [
    (LOOK1, ("R3", "cross", "all")), (LOOK1, ("R2", "flip", "after")), ({"R2": 3}, ("R2", "flip")),
    ({"R2": {"flip": {"se": 0.1}}}, ("R2", "flip")), ({"R2": {"flip": "n/a"}}, ("R2", "flip"))])
def test_entry_is_none_for_a_missing_or_non_numeric_read_out(tree, path):
    assert script.entry(tree, path) is None


# ----------------------------------------------------------------------------- Sync start-up
def test_a_new_sync_starts_a_wandb_run_named_after_the_run_folder(run_dir, wb):
    sync = script.Sync(options(run_dir))
    (init,) = wb.inits
    assert init["project"] == "diffusion-time-machine" and init["entity"] is None and init["name"] == "ms1"
    assert init["resume"] == "allow" and init["dir"] == str(run_dir) and init["config"] == {}
    assert len(init["id"]) == 8 and init["id"] == sync.state["id"]
    assert sync.wb.url == "https://wandb.invalid/runs/x"


def test_the_wandb_config_is_the_runs_config_json(run_dir, wb):
    (run_dir / "config.json").write_text(json.dumps({"steps": 1000, "loss": {"precision": "bf16"}}))
    script.Sync(options(run_dir, name="custom", entity="team"))
    assert wb.inits[0]["config"] == {"steps": 1000, "loss": {"precision": "bf16"}}
    assert (wb.inits[0]["name"], wb.inits[0]["entity"]) == ("custom", "team")


def test_training_and_probe_lines_use_the_training_step_and_evaluations_their_own(run_dir, wb):
    script.Sync(options(run_dir))
    axes = {name: kwargs["step_metric"] for name, kwargs in wb.metrics if "step_metric" in kwargs}
    assert axes == {"train/*": "train/step", "probe/*": "train/step", "eval/*": "eval/step", "sweeps/*": "eval/step"}
    assert ("train/step", {"hidden": True}) in wb.metrics and ("eval/step", {"hidden": True}) in wb.metrics


def test_a_new_sync_writes_its_state_at_once(run_dir, wb):
    sync = script.Sync(options(run_dir))
    state = json.loads((run_dir / "wandb_sync.json").read_text())
    assert state == {"id": sync.state["id"], "lines": 0, "files": [], "last_step": -1, "smooth": None}


def test_a_restarted_sync_resumes_the_same_wandb_run_where_it_stopped(run_dir, wb):
    (run_dir / "wandb_sync.json").write_text(json.dumps({"id": "abcd1234", "lines": 7, "files": ["x"],
                                                         "last_step": 70, "smooth": 0.25}))
    sync = script.Sync(options(run_dir))
    assert wb.inits[0]["id"] == "abcd1234" and sync.smooth == 0.25
    assert (sync.state["lines"], sync.state["files"], sync.state["last_step"]) == (7, ["x"], 70)


# ----------------------------------------------------------------------------- Sync.lines
def test_training_lines_are_logged_with_their_known_keys_and_step(run_dir, wb):
    write_log(run_dir, [{"step": 1, "loss": 0.5, "grad_norm": 2.0, "s_per_step": 1.1, "date_temb_ratio": 0.01,
                         "lr": 1e-4}])
    sync = script.Sync(options(run_dir))
    assert sync.lines() == 1
    assert wb.logged == [{"train/step": 1, "train/loss": 0.5, "train/grad_norm": 2.0, "train/s_per_step": 1.1,
                          "train/date_temb_ratio": 0.01, "train/loss_smooth": 0.5}]


def test_the_smoothed_loss_starts_at_the_first_loss_and_then_moves_two_percent(run_dir, wb):
    write_log(run_dir, [{"step": 1, "loss": 1.0}, {"step": 2, "loss": 2.0}, {"step": 3, "grad_norm": 1.0}])
    sync = script.Sync(options(run_dir))
    sync.lines()
    assert [row.get("train/loss_smooth") for row in wb.logged] == [1.0, pytest.approx(1.02), None]
    assert sync.smooth == pytest.approx(1.02)


def test_probe_lines_are_logged_under_their_probe_name(run_dir, wb):
    write_log(run_dir, [{"step": 10, "probe": "nd_heldout", "loss_true": 0.3, "rel_gap_swapped": 0.1, "seconds": 9}])
    script.Sync(options(run_dir)).lines()
    assert wb.logged == [{"train/step": 10, "probe/nd_heldout/loss_true": 0.3, "probe/nd_heldout/rel_gap_swapped": 0.1}]


def test_a_line_still_being_written_is_left_for_the_next_call(run_dir, wb):
    write_log(run_dir, [{"step": 1, "loss": 1.0}], tail='{"step": 2, "lo')
    sync = script.Sync(options(run_dir))
    assert sync.lines() == 1 and sync.state["lines"] == 1
    write_log(run_dir, [{"step": 1, "loss": 1.0}, {"step": 2, "loss": 3.0}])
    assert sync.lines() == 1 and wb.logged[-1]["train/loss"] == 3.0 and sync.state["lines"] == 2


def test_bad_lines_are_counted_as_read_and_skipped(run_dir, wb):
    write_log(run_dir, [{"step": 1, "loss": 1.0}, "Traceback (most recent call last)}", {"step": 2, "loss": 1.0}])
    sync = script.Sync(options(run_dir))
    assert sync.lines() == 2 and sync.state["lines"] == 3


def test_steps_trained_again_after_a_resume_keep_their_first_pass(run_dir, wb):
    rows = [{"step": s, "loss": float(s)} for s in (1, 2, 3)] + [{"step": s, "loss": 10.0 * s} for s in (2, 3, 4)]
    write_log(run_dir, rows)
    sync = script.Sync(options(run_dir))
    assert sync.lines() == 4
    assert [(row["train/step"], row["train/loss"]) for row in wb.logged] == [(1, 1.0), (2, 2.0), (3, 3.0), (4, 40.0)]
    assert sync.state["last_step"] == 4


def test_probe_lines_are_logged_also_at_steps_already_passed(run_dir, wb):
    write_log(run_dir, [{"step": 5, "loss": 1.0}, {"step": 5, "probe": "p", "loss_true": 0.2}])
    assert script.Sync(options(run_dir)).lines() == 2


def test_a_line_without_known_keys_is_read_but_not_logged(run_dir, wb):
    write_log(run_dir, [{"step": 1, "lr": 1e-4}])
    sync = script.Sync(options(run_dir))
    assert sync.lines() == 0 and wb.logged == [] and sync.state["lines"] == 1 and sync.state["last_step"] == 1


def test_only_new_lines_are_sent_on_the_next_call(run_dir, wb):
    write_log(run_dir, [{"step": 1, "loss": 1.0}])
    sync = script.Sync(options(run_dir))
    sync.lines()
    assert sync.lines() == 0
    write_log(run_dir, [{"step": 1, "loss": 1.0}, {"step": 2, "loss": 1.0}])
    assert sync.lines() == 1 and len(wb.logged) == 2


def test_no_log_file_sends_nothing(run_dir, wb):
    assert script.Sync(options(run_dir)).lines() == 0


# ----------------------------------------------------------------------------- Sync.evals
def test_an_evaluation_is_logged_at_the_step_of_its_folder(run_dir, tmp_path, wb):
    evals = tmp_path / "evals"
    path = write_eval(evals, "ms1_step012000")
    sync = script.Sync(options(run_dir, evals=evals, eval_prefix="ms1_"))
    assert sync.evals() == 1
    assert wb.logged == [{"eval/step": 12000, "eval/fire_state_flip": 0.5, "eval/fire_state_flip_modern_targets": 0.4,
                          "eval/wrong_date_cost_inside_minus_outside": 0.02, "eval/psnr_references_look": 18.0,
                          "eval/psnr_own_look": 20.0, "eval/old_date_colour_code_chroma": 3.5}]
    assert sync.state["files"] == [str(path)]


def test_evaluations_are_logged_in_step_order(run_dir, tmp_path, wb):
    evals = tmp_path / "evals"
    write_eval(evals, "ms1_step12000")
    write_eval(evals, "ms1_step500")
    script.Sync(options(run_dir, evals=evals, eval_prefix="ms1_")).evals()
    assert [row["eval/step"] for row in wb.logged] == [500, 12000]


def test_only_evaluations_with_the_prefix_are_logged(run_dir, tmp_path, wb):
    evals = tmp_path / "evals"
    write_eval(evals, "ms1_step1000")
    write_eval(evals, "ms2_step2000")
    script.Sync(options(run_dir, evals=evals, eval_prefix="ms1_")).evals()
    assert [row["eval/step"] for row in wb.logged] == [1000]


def test_without_a_prefix_only_folders_named_by_their_step_are_read(run_dir, tmp_path, wb):
    evals = tmp_path / "evals"
    write_eval(evals, "ms1_step1000")
    write_eval(evals, "step2000")
    script.Sync(options(run_dir, evals=evals)).evals()
    assert [row["eval/step"] for row in wb.logged] == [2000]


def test_a_results_file_written_in_the_last_two_minutes_waits(run_dir, tmp_path, wb):
    evals = tmp_path / "evals"
    path = write_eval(evals, "ms1_step1000", old=False)
    sync = script.Sync(options(run_dir, evals=evals, eval_prefix="ms1_"))
    assert sync.evals() == 0 and sync.state["files"] == []
    age(path)
    assert sync.evals() == 1


def test_an_evaluation_without_r2_and_r6_waits_until_they_are_there(run_dir, tmp_path, wb):
    evals = tmp_path / "evals"
    path = write_eval(evals, "ms1_step1000", look1={"R2": LOOK1["R2"]})
    sync = script.Sync(options(run_dir, evals=evals, eval_prefix="ms1_"))
    assert sync.evals() == 0 and sync.state["files"] == []
    path.write_text(json.dumps({"look1": LOOK1}))
    age(path)
    assert sync.evals() == 1


def test_an_evaluation_is_logged_once(run_dir, tmp_path, wb):
    evals = tmp_path / "evals"
    write_eval(evals, "ms1_step1000")
    sync = script.Sync(options(run_dir, evals=evals, eval_prefix="ms1_"))
    sync.evals()
    assert sync.evals() == 0 and len(wb.logged) == 1


def test_no_evals_folder_sends_nothing(run_dir, wb):
    assert script.Sync(options(run_dir)).evals() == 0


# ----------------------------------------------------------------------------- Sync.sweeps
def test_a_sweep_sheet_is_logged_per_scene_with_its_look_in_the_caption(run_dir, tmp_path, wb):
    sweeps = tmp_path / "sweeps"
    sheet = write_sweep(sweeps, "step001000_own", "notre_dame")
    sync = script.Sync(options(run_dir, sweeps=sweeps))
    assert sync.sweeps() == 1
    assert wb.logged == [{"eval/step": 1000,
                          "sweeps/notre_dame": ("image", str(sheet), "step001000_own, look own")}]
    assert sync.state["files"] == [str(sheet)]


def test_a_sweep_folder_without_a_look_suffix_is_captioned_references(run_dir, tmp_path, wb):
    sweeps = tmp_path / "sweeps"
    write_sweep(sweeps, "step002000", "garnier")
    script.Sync(options(run_dir, sweeps=sweeps)).sweeps()
    assert wb.logged[0]["sweeps/garnier"][2] == "step002000, look references"


def test_a_sweep_without_results_waits_and_folders_without_a_step_are_ignored(run_dir, tmp_path, wb):
    sweeps = tmp_path / "sweeps"
    write_sweep(sweeps, "stepfinal", "garnier")
    sheet = write_sweep(sweeps, "step003000", "garnier", done=False)
    sync = script.Sync(options(run_dir, sweeps=sweeps))
    assert sync.sweeps() == 0
    (sheet.parent / "results.json").write_text("{}")
    assert sync.sweeps() == 1 and wb.logged[0]["eval/step"] == 3000


def test_a_sweep_is_logged_once(run_dir, tmp_path, wb):
    sweeps = tmp_path / "sweeps"
    write_sweep(sweeps, "step001000", "a")
    sync = script.Sync(options(run_dir, sweeps=sweeps))
    sync.sweeps()
    assert sync.sweeps() == 0 and len(wb.logged) == 1


def test_no_sweeps_folder_sends_nothing(run_dir, wb):
    assert script.Sync(options(run_dir)).sweeps() == 0


# ----------------------------------------------------------------------------- once, main
def test_once_sends_everything_and_saves_the_state(run_dir, tmp_path, wb):
    write_log(run_dir, [{"step": 1, "loss": 0.5}])
    write_eval(tmp_path / "evals", "step001000")
    write_sweep(tmp_path / "sweeps", "step001000", "a")
    sync = script.Sync(options(run_dir, evals=tmp_path / "evals", sweeps=tmp_path / "sweeps"))
    assert sync.once() == 3
    state = json.loads((run_dir / "wandb_sync.json").read_text())
    assert state["lines"] == 1 and state["last_step"] == 1 and state["smooth"] == 0.5 and len(state["files"]) == 2


def test_a_restarted_sync_sends_nothing_twice(run_dir, tmp_path, wb):
    write_log(run_dir, [{"step": 1, "loss": 0.5}])
    write_eval(tmp_path / "evals", "step001000")
    script.Sync(options(run_dir, evals=tmp_path / "evals")).once()
    again = script.Sync(options(run_dir, evals=tmp_path / "evals"))
    assert again.once() == 0 and len(wb.logged) == 2 and wb.inits[0]["id"] == wb.inits[1]["id"]


def run(monkeypatch, *argv) -> None:
    monkeypatch.setattr(sys, "argv", ["wandb_sync.py", *map(str, argv)])
    script.main()


def test_main_syncs_once_reports_and_finishes(run_dir, monkeypatch, wb, capsys):
    write_log(run_dir, [{"step": 1, "loss": 0.5}, {"step": 2, "loss": 0.4}])
    monkeypatch.chdir(run_dir.parent)
    run(monkeypatch, "--run", "ms1", "--project", "proj")
    printed = capsys.readouterr().out
    assert "[wandb] https://wandb.invalid/runs/x" in printed and "logged 2 records (log lines read 2)" in printed
    assert wb.inits[0]["dir"] == str(run_dir.resolve()) and wb.inits[0]["project"] == "proj" and wb.finished == 1


def test_main_with_follow_polls_again_after_the_poll_interval(run_dir, monkeypatch, wb, capsys):
    write_log(run_dir, [{"step": 1, "loss": 0.5}])
    naps = []

    class Stop(Exception):
        pass

    def sleep(seconds):
        naps.append(seconds)
        if len(naps) == 2:
            raise Stop
        write_log(run_dir, [{"step": 1, "loss": 0.5}, {"step": 2, "loss": 0.4}])

    monkeypatch.setattr(script.time, "sleep", sleep)
    with pytest.raises(Stop):
        run(monkeypatch, "--run", run_dir, "--follow", "--poll", "7")
    assert naps == [7.0, 7.0] and [row["train/step"] for row in wb.logged] == [1, 2] and wb.finished == 0
    printed = capsys.readouterr().out
    assert "logged 1 records (log lines read 1)" in printed and "logged 1 records (log lines read 2)" in printed
