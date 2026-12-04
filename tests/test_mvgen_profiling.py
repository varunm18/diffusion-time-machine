"""Tests for the step profiler.

Two things have to hold or the numbers are worse than none: the shares must add up to
the step (so a phase cannot be double-counted and nothing can go missing), and running
the profiler must not change what the training step computes. The rest is arithmetic on
recorded durations, which is tested with a fake clock so the assertions are exact
rather than timing-dependent.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from timemachine.mvgen import profiling
from timemachine.mvgen.profiling import UNATTRIBUTED, StepProfiler, active, phase


@pytest.fixture
def clock(monkeypatch):
    """A fake monotonic clock, so durations are exact instead of approximately right."""

    class Clock:
        def __init__(self):
            self.t = 0.0

        def tick(self, seconds):
            self.t += seconds

        def __call__(self):
            return self.t

    fake = Clock()
    monkeypatch.setattr(time, "perf_counter", fake)
    return fake


# --------------------------------------------------------------------- accounting

def test_a_phase_records_its_duration(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        with prof.phase("forward"):
            clock.tick(0.25)
    assert prof.steps[0]["forward"] == pytest.approx(0.25)


def test_repeated_phases_in_one_step_add_up(clock):
    """grad_accum runs the forward several times per optimiser step."""
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        for _ in range(4):
            with prof.phase("forward"):
                clock.tick(0.1)
    assert prof.steps[0]["forward"] == pytest.approx(0.4)


def test_nested_phases_are_exclusive(clock):
    """Time inside a child belongs to the child, so shares sum to the step, not past it."""
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        with prof.phase("forward"):
            clock.tick(0.1)
            with prof.phase("vae_encode"):
                clock.tick(0.3)
            clock.tick(0.1)
    step = prof.steps[0]
    assert step["vae_encode"] == pytest.approx(0.3)
    assert step["forward"] == pytest.approx(0.2)        # not 0.5
    assert step[UNATTRIBUTED] == pytest.approx(0.0)


def test_time_in_no_phase_is_reported_as_unattributed(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        clock.tick(0.4)                                  # nobody's phase
        with prof.phase("forward"):
            clock.tick(0.1)
    assert prof.steps[0][UNATTRIBUTED] == pytest.approx(0.4)


def test_phases_sum_to_the_step(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        for name, seconds in (("sample_wait", 0.05), ("vae_encode", 0.2), ("forward", 0.5)):
            with prof.phase(name):
                clock.tick(seconds)
        clock.tick(0.07)
    assert sum(prof.steps[0].values()) == pytest.approx(prof.totals[0])


def test_a_phase_left_open_at_the_end_of_a_step_is_an_error(clock):
    prof = StepProfiler(warmup=0, sync=False)
    # Held in a list: an unreferenced context manager is finalised at once, which would
    # close the phase and defeat the test. Closed below so no generator is left open.
    opened = []
    try:
        with pytest.raises(RuntimeError, match="forward"):
            with prof, prof.step():
                opened.append(prof.phase("forward"))
                opened[0].__enter__()
    finally:
        opened[0].gen.close()


def test_steps_do_not_nest(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        with pytest.raises(RuntimeError, match="already open"):
            with prof.step():
                pass


# ------------------------------------------------------------------ the free no-op

def test_phase_outside_a_profiler_does_nothing():
    """The instrumentation stays in the training loop, so it must cost nothing when off."""
    assert active() is None
    with phase("forward"):
        pass
    assert active() is None


def test_phase_outside_a_step_is_ignored(clock):
    """Evaluation calls the same instrumented functions with no step open."""
    prof = StepProfiler(warmup=0, sync=False)
    with prof:
        with phase("vae_encode"):
            clock.tick(0.1)
    assert prof.steps == []


def test_the_module_level_phase_records_into_the_active_profiler(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        with phase("forward"):              # the function instrumented code calls
            clock.tick(0.2)
    assert prof.steps[0]["forward"] == pytest.approx(0.2)


def test_deactivating_restores_the_previous_profiler(clock):
    outer = StepProfiler(warmup=0, sync=False)
    with outer:
        inner = StepProfiler(warmup=0, sync=False)
        with inner, inner.step():
            with phase("forward"):
                clock.tick(0.1)
        assert active() is outer
    assert active() is None


# ----------------------------------------------------------------------- summary

def _profile(clock, step_times, warmup=0):
    prof = StepProfiler(warmup=warmup, sync=False)
    with prof:
        for seconds in step_times:
            with prof.step():
                with prof.phase("forward"):
                    clock.tick(seconds)
    return prof


def test_warmup_steps_are_left_out(clock):
    prof = _profile(clock, [10.0, 10.0, 0.1, 0.1, 0.1], warmup=2)
    summary = prof.summary()
    assert summary["steps"] == 3
    assert summary["phases"]["forward"]["median_ms"] == pytest.approx(100.0)


def test_the_median_ignores_one_slow_step(clock):
    """A checkpoint write or a page fault must not become the headline number."""
    prof = _profile(clock, [0.1, 0.1, 0.1, 0.1, 5.0])
    summary = prof.summary()
    assert summary["step_ms"]["median"] == pytest.approx(100.0)
    assert summary["step_ms"]["mean"] > 900.0            # the mean is the one that moves


def test_the_iqr_reports_the_spread(clock):
    prof = _profile(clock, [0.1, 0.2, 0.3, 0.4])
    assert prof.summary()["step_ms"]["iqr"] == pytest.approx(150.0)


def test_shares_are_fractions_of_the_step(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        with prof.phase("vae_encode"):
            clock.tick(0.25)
        with prof.phase("forward"):
            clock.tick(0.75)
    phases = prof.summary()["phases"]
    assert phases["vae_encode"]["share"] == pytest.approx(0.25)
    assert phases["forward"]["share"] == pytest.approx(0.75)
    assert sum(entry["share"] for entry in phases.values()) == pytest.approx(1.0)


def test_summary_of_nothing_is_empty_rather_than_an_error():
    summary = StepProfiler(warmup=5, sync=False).summary()
    assert summary["steps"] == 0 and summary["phases"] == {}


def test_phases_are_reported_in_the_order_they_happen(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        for name in ("forward", "vae_encode", "sample_wait"):      # recorded out of order
            with prof.phase(name):
                clock.tick(0.1)
    assert list(prof.summary()["phases"]) == ["sample_wait", "vae_encode", "forward", UNATTRIBUTED]


def test_an_unknown_phase_sorts_after_the_known_ones_and_before_the_remainder(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        for name in ("rife_warp", "forward"):
            with prof.phase(name):
                clock.tick(0.1)
    assert list(prof.summary()["phases"]) == ["forward", "rife_warp", UNATTRIBUTED]


# ------------------------------------------------------------------------ report

def test_the_report_names_every_phase_and_the_rate(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with prof, prof.step():
        with prof.phase("vae_encode"):
            clock.tick(0.2)
        with prof.phase("forward"):
            clock.tick(0.8)
    text = prof.render()
    assert "vae_encode" in text and "forward" in text
    assert "1.00 steps/s" in text
    assert "20.0%" in text


def test_the_report_warns_when_it_did_not_synchronise(clock, monkeypatch):
    monkeypatch.setattr(profiling, "_cuda_available", lambda: True)
    prof = StepProfiler(warmup=0, sync=False)           # CUDA present, syncing refused
    with prof, prof.step():
        with prof.phase("forward"):
            clock.tick(0.1)
    assert "NOT synchronised" in prof.render()


def test_the_report_says_so_when_there_is_nothing_to_report():
    assert "nothing to report" in StepProfiler(warmup=10, sync=False).render()


# -------------------------------------------------------------------------- CUDA

def test_cuda_is_synchronised_at_every_phase_boundary(clock, monkeypatch):
    """Without this a GPU phase measures the time to queue work, not to do it."""
    calls = []
    monkeypatch.setattr(profiling, "_cuda_available", lambda: True)
    monkeypatch.setattr(profiling, "_cuda_synchronize", lambda: calls.append("sync"))
    monkeypatch.setattr(profiling, "_cuda_peak", lambda: 0)
    monkeypatch.setattr(profiling, "_cuda_reset_peak", lambda: None)

    prof = StepProfiler(warmup=0)                        # sync=None -> follow the device
    with prof, prof.step():
        with prof.phase("forward"):
            clock.tick(0.1)
    # step start, phase enter, phase exit, step end
    assert len(calls) == 4


def test_peak_memory_is_recorded_per_phase(clock, monkeypatch):
    # Two reads per phase: on entering and on leaving.
    peaks = iter([0, 2 * 2 ** 30, 2 * 2 ** 30, 5 * 2 ** 30])
    monkeypatch.setattr(profiling, "_cuda_available", lambda: True)
    monkeypatch.setattr(profiling, "_cuda_synchronize", lambda: None)
    monkeypatch.setattr(profiling, "_cuda_peak", lambda: next(peaks))
    monkeypatch.setattr(profiling, "_cuda_reset_peak", lambda: None)

    prof = StepProfiler(warmup=0)
    with prof, prof.step():
        with prof.phase("vae_encode"):
            clock.tick(0.1)
        with prof.phase("forward"):
            clock.tick(0.1)
    phases = prof.summary()["phases"]
    assert phases["vae_encode"]["peak_gib"] == pytest.approx(2.0)
    assert phases["forward"]["peak_gib"] == pytest.approx(3.0)
    assert "peak GiB" in prof.render()


def test_no_cuda_means_no_memory_column(clock, monkeypatch):
    monkeypatch.setattr(profiling, "_cuda_available", lambda: False)
    prof = StepProfiler(warmup=0)
    with prof, prof.step():
        with prof.phase("forward"):
            clock.tick(0.1)
    assert "peak_gib" not in prof.summary()["phases"]["forward"]


# ------------------------------------------------------- it must not change results

def test_profiling_does_not_disturb_the_random_stream():
    """A step is reproducible from its seed; measuring it must not consume randomness."""
    import torch

    def draw(with_profiler):
        generator = torch.Generator().manual_seed(1234)
        if not with_profiler:
            return torch.randn(8, generator=generator)
        prof = StepProfiler(warmup=0, sync=False)
        with prof, prof.step():
            with prof.phase("forward"):
                return torch.randn(8, generator=generator)

    assert torch.equal(draw(False), draw(True))


def test_an_exception_inside_a_phase_propagates_and_closes_the_stack(clock):
    prof = StepProfiler(warmup=0, sync=False)
    with pytest.raises(ValueError, match="boom"):
        with prof, prof.step():
            with prof.phase("forward"):
                clock.tick(0.1)
                raise ValueError("boom")
    assert prof._stack == []                             # and the next step can start


def test_a_phase_abandoned_by_a_failed_step_cleans_up_quietly(clock):
    """The step clears the stack when it ends inside a phase; the phase is finalised
    after that, and must not raise a second, confusing error on the way out."""
    prof = StepProfiler(warmup=0, sync=False)
    opened = []
    try:
        with pytest.raises(RuntimeError, match="forward"):
            with prof, prof.step():
                opened.append(prof.phase("forward"))
                opened[0].__enter__()
    finally:
        opened[0].gen.close()           # must not raise
    assert prof._stack == []


# ------------------------------------------------------------------ profiled_step

def test_profiled_step_records_when_a_profiler_is_active(clock):
    from timemachine.mvgen.profiling import profiled_step

    prof = StepProfiler(warmup=0, sync=False)
    with prof:
        for _ in range(2):
            with profiled_step():
                with phase("forward"):
                    clock.tick(0.1)
    assert len(prof.steps) == 2


def test_profiled_step_does_nothing_without_a_profiler(clock):
    """This wraps the real training loop, so with profiling off it must be inert."""
    from timemachine.mvgen.profiling import profiled_step

    with profiled_step():
        with phase("forward"):
            clock.tick(0.1)
    assert active() is None


def test_profiled_step_propagates_exceptions(clock):
    from timemachine.mvgen.profiling import profiled_step

    prof = StepProfiler(warmup=0, sync=False)
    with prof, pytest.raises(ValueError):
        with profiled_step():
            raise ValueError


# --------------------------------------------------------------- the wiring itself
# The instrumented modules need MVGenMaster's environment to import, so these read the
# source. They are here to fail if someone removes a phase: without them the profiler
# would keep working and quietly measure nothing.

def _source(relative: str) -> str:
    from pathlib import Path

    return (Path(__file__).resolve().parents[1] / relative).read_text(encoding="utf-8")


def test_the_training_step_is_instrumented():
    source = _source("src/timemachine/mvgen/step.py")
    assert "from timemachine.mvgen.profiling import phase" in source
    for name in ("vae_encode", "priors", "forward"):
        assert f'phase("{name}")' in source, f"step.py no longer times {name}"


def test_the_training_loop_is_instrumented():
    source = _source("src/timemachine/mvgen/trainer.py")
    assert "profiled_step()" in source, "the trainer no longer delimits steps for the profiler"
    for name in ("sample_wait", "backward", "optimizer"):
        assert f'phase("{name}")' in source, f"trainer.py no longer times {name}"


def test_every_instrumented_phase_has_a_place_in_the_report():
    """A phase missing from PHASE_ORDER still records, but sorts after the real ones."""
    import re

    from timemachine.mvgen.profiling import PHASE_ORDER

    used = set()
    for relative in ("src/timemachine/mvgen/step.py", "src/timemachine/mvgen/trainer.py"):
        used |= set(re.findall(r'phase\("([a-z_]+)"\)', _source(relative)))
    assert used, "no phases found in the instrumented modules"
    assert used <= set(PHASE_ORDER), f"not in PHASE_ORDER: {sorted(used - set(PHASE_ORDER))}"
