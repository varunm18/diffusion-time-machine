"""Unit tests of ``scripts/data/process_scenes_generic_ua.py``: ``process_scenes.py`` with a generic User-Agent.

Covered: the wrapper sets the S3 client's User-Agent to a generic string with no project name, then runs
``process_scenes.py`` as ``__main__`` with the same arguments. ``runpy`` is replaced by a recorder, so nothing is
processed. Runs in the core environment:

    .venv/bin/python -m pytest tests/scripts/test_data_process_scenes_generic_ua.py
"""
import runpy
import sys

import timemachine.megascenes.s3 as s3
from tests.helpers import REPO

WRAPPER = REPO / "scripts" / "data" / "process_scenes_generic_ua.py"


def run_wrapper(monkeypatch, *argv):
    ran = []
    monkeypatch.setattr(sys, "argv", [str(WRAPPER), *argv])
    monkeypatch.setattr(s3, "USER_AGENT", s3.USER_AGENT)          # restored after the test
    real_run_path = runpy.run_path

    def record(path, run_name=None, **kwargs):
        if path == str(WRAPPER):
            return real_run_path(path, run_name=run_name, **kwargs)
        ran.append((path, run_name, list(sys.argv), s3.USER_AGENT))
        return {}

    monkeypatch.setattr(runpy, "run_path", record)
    runpy.run_path(str(WRAPPER), run_name="__main__")
    return ran


def test_the_wrapper_runs_process_scenes_as_main_with_the_same_arguments(monkeypatch):
    ran = run_wrapper(monkeypatch, "--top", "5000", "--workers", "16")
    path, run_name, argv, _ = ran[0]
    assert path == str(WRAPPER.with_name("process_scenes.py")) and run_name == "__main__"
    assert argv == [path, "--top", "5000", "--workers", "16"]


def test_the_wrapper_sends_a_generic_user_agent_without_project_details(monkeypatch):
    user_agent = run_wrapper(monkeypatch)[0][3]
    assert user_agent == "research-data-client/0.1"
    assert "Diffusion" not in user_agent and "@" not in user_agent
