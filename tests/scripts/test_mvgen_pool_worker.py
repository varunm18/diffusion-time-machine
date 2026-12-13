"""Unit tests of ``scripts/mvgen/pool_worker.py``, the shared task pool that prepared the multi-scene data.

Covered, one behaviour per test: reading the pool file; the claim folder of a task; the owner line; a worker
that claims tasks in order, runs each once, records ``done``/``failed`` and its log, skips tasks claimed by
others, ends at ``STOP``, at its job's stop file or after its idle time; telling live from dead Slurm jobs;
the status counts, including stale claims and their release; waiting for a drained pool; the command line.

Tasks are tiny Python scripts in a temporary folder; Slurm is replaced by a stand-in. Runs in either
environment (standard library only):

    .venv/bin/python -m pytest tests/scripts/test_mvgen_pool_worker.py
"""
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.helpers import load_script

pool_worker = load_script("mvgen/pool_worker")


@pytest.fixture
def scripts(tmp_path) -> SimpleNamespace:
    """``ok.py`` appends its argument to ``ran.txt``; ``bad.py`` exits with code 3."""
    ran = tmp_path / "ran.txt"
    ok, bad = tmp_path / "ok.py", tmp_path / "bad.py"
    ok.write_text(f"import sys\nopen({str(ran)!r}, 'a').write(sys.argv[1] + '\\n')\nprint('hello', sys.argv[1])\n")
    bad.write_text("import sys\nprint('broken')\nsys.exit(3)\n")
    return SimpleNamespace(ok=ok, bad=bad, ran=ran, logs=tmp_path / "logs")


def write_pool(tmp_path: Path, *lines: str) -> Path:
    pool = tmp_path / "pool.txt"
    pool.write_text("".join(f"{line}\n" for line in lines))
    return pool


def ran(scripts) -> list[str]:
    return scripts.ran.read_text().split() if scripts.ran.exists() else []


@pytest.fixture(autouse=True)
def no_slurm(monkeypatch):
    """Outside a Slurm job, and no real sleeping."""
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(pool_worker.time, "sleep", lambda seconds: None)


# ----------------------------------------------------------------------------- the pool file and claims
def test_the_pool_file_is_read_without_blank_lines_comments_or_padding(tmp_path):
    pool = write_pool(tmp_path, "# depth first", "  a.py 1  ", "", "b.py 2", "STOP")
    assert pool_worker.read_pool(pool) == ["a.py 1", "b.py 2", "STOP"]


def test_a_missing_pool_file_has_no_task(tmp_path):
    assert pool_worker.read_pool(tmp_path / "none.txt") == []


def test_a_task_is_claimed_in_a_folder_named_by_its_hash_next_to_the_pool(tmp_path):
    folder = pool_worker.claim_dir(tmp_path / "pool.txt", "a.py 1")
    assert folder.parent == tmp_path / "pool.txt.claims"
    assert re.fullmatch(r"[0-9a-f]{16}", folder.name)
    assert folder == pool_worker.claim_dir(tmp_path / "pool.txt", "a.py 1")
    assert folder != pool_worker.claim_dir(tmp_path / "pool.txt", "a.py 2")


def test_the_owner_names_host_process_and_slurm_job(monkeypatch):
    assert pool_worker.owner().endswith("job=-")
    monkeypatch.setenv("SLURM_JOB_ID", "8577831")
    assert f"pid={pool_worker.os.getpid()}" in pool_worker.owner() and pool_worker.owner().endswith("job=8577831")


# ----------------------------------------------------------------------------- a worker
def test_a_worker_runs_every_task_once_in_order_and_ends_at_stop(tmp_path, scripts):
    pool = write_pool(tmp_path, f"{scripts.ok} 1", f"{scripts.ok} 2", "STOP", f"{scripts.ok} 3")
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    assert ran(scripts) == ["1", "2"]
    for task in (f"{scripts.ok} 1", f"{scripts.ok} 2"):
        claim = pool_worker.claim_dir(pool, task)
        assert (claim / "done").read_text().startswith("exit 0")
        assert (claim / "owner").read_text().splitlines()[1] == task
        assert "hello" in (scripts.logs / f"pool_{claim.name}.out").read_text()


def test_a_failed_task_is_marked_failed_and_the_worker_goes_on(tmp_path, scripts):
    pool = write_pool(tmp_path, str(scripts.bad), f"{scripts.ok} after", "STOP")
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    claim = pool_worker.claim_dir(pool, str(scripts.bad))
    assert (claim / "failed").read_text().startswith("exit 3") and not (claim / "done").exists()
    assert ran(scripts) == ["after"]


def test_a_task_another_worker_claimed_is_skipped(tmp_path, scripts):
    pool = write_pool(tmp_path, f"{scripts.ok} taken", f"{scripts.ok} free", "STOP")
    pool_worker.claim_dir(pool, f"{scripts.ok} taken").mkdir(parents=True)
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    assert ran(scripts) == ["free"]


def test_a_second_worker_on_a_finished_pool_runs_nothing(tmp_path, scripts):
    pool = write_pool(tmp_path, f"{scripts.ok} 1", "STOP")
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    assert ran(scripts) == ["1"]


def test_a_worker_stops_at_its_jobs_stop_file_before_claiming(tmp_path, scripts, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    pool = write_pool(tmp_path, f"{scripts.ok} 1", "STOP")
    (tmp_path / "pool.txt.stop.42").touch()
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    assert ran(scripts) == [] and not pool_worker.claim_dir(pool, f"{scripts.ok} 1").exists()


def test_another_jobs_stop_file_does_not_stop_this_worker(tmp_path, scripts, monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "42")
    pool = write_pool(tmp_path, f"{scripts.ok} 1", "STOP")
    (tmp_path / "pool.txt.stop.43").touch()
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    assert ran(scripts) == ["1"]


def test_a_worker_without_new_tasks_ends_after_its_idle_time(tmp_path, scripts, monkeypatch):
    pool = write_pool(tmp_path, f"{scripts.ok} 1")             # no STOP: the worker waits for more lines
    clock = iter(range(0, 10_000, 30))
    monkeypatch.setattr(pool_worker.time, "time", lambda: float(next(clock)))
    pool_worker.run(pool, idle_min=2, log_dir=scripts.logs)
    assert ran(scripts) == ["1"]


def test_a_worker_picks_up_lines_appended_while_it_waits(tmp_path, scripts, monkeypatch):
    pool = write_pool(tmp_path, f"{scripts.ok} 1")
    waits = []

    def sleep(seconds):                # while the worker waits, a feeder appends a task and STOP
        waits.append(seconds)
        with open(pool, "a") as handle:
            handle.write(f"{scripts.ok} 2\nSTOP\n")

    monkeypatch.setattr(pool_worker.time, "sleep", sleep)
    pool_worker.run(pool, idle_min=60, log_dir=scripts.logs)
    assert ran(scripts) == ["1", "2"] and waits == [20]


# ----------------------------------------------------------------------------- jobs and status
def test_a_claim_outside_slurm_is_always_taken_as_alive():
    assert pool_worker.job_alive("-")


@pytest.mark.parametrize("squeue_output, alive", [("RUNNING\n", True), ("", False)])
def test_a_slurm_job_is_alive_while_squeue_lists_it(monkeypatch, squeue_output, alive):
    calls = []

    def fake_run(command, capture_output, text):
        calls.append(command)
        return SimpleNamespace(stdout=squeue_output)

    monkeypatch.setattr(pool_worker.subprocess, "run", fake_run)
    assert pool_worker.job_alive("123") is alive
    assert calls == [["squeue", "-h", "-j", "123", "-o", "%T"]]


def claim(pool: Path, task: str, job: str | None, marker: str | None = None) -> Path:
    folder = pool_worker.claim_dir(pool, task)
    folder.mkdir(parents=True)
    if job is not None:
        (folder / "owner").write_text(f"host pid=1 job={job}\n{task}\n")
    if marker:
        (folder / marker).write_text("exit\n")
    return folder


@pytest.fixture
def mixed_pool(tmp_path, monkeypatch) -> Path:
    """One task in each state; job 7 is alive, job 8 is dead."""
    monkeypatch.setattr(pool_worker, "job_alive", lambda job: job in ("-", "7"))
    pool = write_pool(tmp_path, "wait.py", "run.py", "done.py", "fail.py", "stale.py", "STOP")
    claim(pool, "run.py", "7")
    claim(pool, "done.py", "8", "done")
    claim(pool, "fail.py", "8", "failed")
    claim(pool, "stale.py", "8")
    return pool


def test_the_status_counts_each_state(mixed_pool, capsys):
    counts = pool_worker.status(mixed_pool, release_stale=False)
    assert counts == {"waiting": 1, "running": 1, "done": 1, "failed": 1, "stale": 1, "stop": 1}
    out = capsys.readouterr().out
    assert "failed: fail.py" in out and "stale: stale.py" in out


def test_quiet_status_prints_nothing(mixed_pool, capsys):
    pool_worker.status(mixed_pool, release_stale=False, quiet=True)
    assert capsys.readouterr().out == ""


def test_releasing_stale_claims_puts_their_tasks_back_in_the_pool(mixed_pool):
    pool_worker.status(mixed_pool, release_stale=True, quiet=True)
    assert not pool_worker.claim_dir(mixed_pool, "stale.py").exists()
    assert pool_worker.claim_dir(mixed_pool, "run.py").exists()
    assert pool_worker.status(mixed_pool, release_stale=False, quiet=True)["waiting"] == 2


def test_a_claim_without_an_owner_file_counts_as_running(tmp_path, monkeypatch):
    monkeypatch.setattr(pool_worker, "job_alive", lambda job: job == "-")
    pool = write_pool(tmp_path, "new.py")
    claim(pool, "new.py", None)              # a worker between mkdir and writing its owner
    assert pool_worker.status(pool, release_stale=False, quiet=True)["running"] == 1


def test_waiting_ends_once_the_pool_has_stop_and_nothing_waits_or_runs(tmp_path, monkeypatch):
    pool = write_pool(tmp_path, "a.py")
    polls = []

    def sleep(seconds):                      # each poll, the pool moves on: a.py done, then STOP appended
        polls.append(seconds)
        if len(polls) == 1:
            claim(pool, "a.py", "-", "done")
        else:
            with open(pool, "a") as handle:
                handle.write("STOP\n")

    monkeypatch.setattr(pool_worker.time, "sleep", sleep)
    pool_worker.wait_drained(pool, poll=5)
    assert polls == [5, 5]


def test_the_command_line_prints_the_status(tmp_path, monkeypatch, capsys):
    pool = write_pool(tmp_path, "a.py", "STOP")
    monkeypatch.setattr(sys, "argv", ["pool_worker.py", "--pool", str(pool), "--status"])
    pool_worker.main()
    assert "'waiting': 1" in capsys.readouterr().out


def test_the_command_line_runs_a_worker_that_writes_its_logs_to_the_log_folder(tmp_path, scripts, monkeypatch):
    pool = write_pool(tmp_path, f"{scripts.ok} cli", "STOP")
    monkeypatch.setattr(sys, "argv", ["pool_worker.py", "--pool", str(pool), "--log-dir", str(scripts.logs)])
    pool_worker.main()
    assert ran(scripts) == ["cli"] and len(list(scripts.logs.glob("pool_*.out"))) == 1


def test_the_script_runs_as_a_program(tmp_path):
    pool = write_pool(tmp_path, "STOP")
    out = subprocess.run([sys.executable, str(pool_worker.REPO / "scripts/mvgen/pool_worker.py"), "--pool", str(pool),
                          "--status"], capture_output=True, text=True, check=True).stdout
    assert "'stop': 1" in out
