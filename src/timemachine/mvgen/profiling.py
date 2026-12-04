"""Where a training step's time goes, measured rather than guessed.

The trainer logs one number for the cost of a step, ``sec_per_step``, which says that a
step got slower but never which part of it did. This module breaks that number into
phases - waiting for the dataloader, the VAE encode, building the 3D priors, the UNet
forward, the backward pass, the optimiser - so that an optimisation can be aimed at the
part that actually costs something, and so that a regression has a name.

Instrumenting a function here costs one line::

    with phase("vae_encode"):
        latents = encode_images(...)

and costs nothing at all when no profiler is running: :func:`phase` returns a shared
no-op object, so the guarded code path is a context manager whose ``__enter__`` and
``__exit__`` do nothing. That matters because these phases sit in the inner training
loop, which runs tens of thousands of times a run.

Three details decide whether the numbers mean anything.

**CUDA is asynchronous.** A kernel launch returns long before the kernel finishes, so
timing a GPU phase without synchronising measures the time to *queue* the work and
attributes the real cost to whichever phase happens to synchronise next - usually the
one that reads a loss back to the host. :class:`StepProfiler` synchronises at every
phase boundary when a CUDA device is in use. That perturbs the total a little (it
removes overlap the run would otherwise get), which is the price of knowing where the
time is, and is why :meth:`StepProfiler.summary` also reports the unsynchronised step
total for comparison.

**Nested phases are counted once.** A phase inside another is exclusive: the time goes
to the innermost phase that was open, so the shares add up to the step rather than to
some number larger than it. Whatever is inside a step but inside no phase is reported
as ``unattributed``, which is a useful number in its own right - a large one means the
instrumentation is missing something.

**The first steps are not like the others.** CUDA context setup, cuDNN autotuning and
lazy module initialisation all land on the first few steps. :meth:`StepProfiler.summary`
ignores the first ``warmup`` steps, and reports the median and the interquartile range
rather than the mean, because one slow step (a checkpoint write, a page fault) moves a
mean and does not move a median.
"""
from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

# The profiler the current context is recording into. A ContextVar rather than a plain
# global so that a profiler started in one thread does not capture another's phases.
_ACTIVE: contextvars.ContextVar["StepProfiler | None"] = contextvars.ContextVar(
    "mvgen_profiler", default=None)

# What a step is made of, in the order it happens. Phases not in this list are still
# recorded; this only fixes the order of the rows in a report.
PHASE_ORDER = (
    "sample_wait",      # waiting for the dataloader worker to hand over a sample
    "to_device",        # moving that sample's tensors to the GPU
    "vae_encode",       # the VAE's encoder: 8 views at 512x512, every step
    "priors",           # camera rays and the 3D priors (the references warped by depth)
    "forward",          # the UNet forward pass and the loss
    "backward",         # loss.backward()
    "optimizer",        # the optimiser step, the gradient clip and the EMA update
)

UNATTRIBUTED = "unattributed"


@dataclass
class _Open:
    """A phase that has been entered and not yet left."""

    name: str
    started: float
    own: float = 0.0            # time inside this phase but not inside a child of it
    memory: int = 0             # torch.cuda.max_memory_allocated() when it was entered


@dataclass
class StepProfiler:
    """Times the phases of repeated steps.

    Args:
        warmup: steps to record but leave out of the summary.
        sync: synchronise CUDA at phase boundaries. The default, None, means "yes if a
            CUDA device is in use", which is what makes GPU numbers meaningful; False is
            for measuring the launch overhead itself.
        memory: record each phase's peak CUDA allocation. Needs ``sync``.
    """

    warmup: int = 3
    sync: bool | None = None
    memory: bool = True

    steps: list[dict[str, float]] = field(default_factory=list)
    totals: list[float] = field(default_factory=list)
    peaks: list[dict[str, float]] = field(default_factory=list)
    _stack: list[_Open] = field(default_factory=list, repr=False)
    _current: dict[str, float] | None = field(default=None, repr=False)
    _current_peak: dict[str, float] = field(default_factory=dict, repr=False)
    _step_started: float = field(default=0.0, repr=False)
    _token: object | None = field(default=None, repr=False)

    # ------------------------------------------------------------------ device
    def _cuda(self) -> bool:
        """Whether to synchronise, and so whether GPU timings are real."""
        if self.sync is not None:
            return self.sync and _cuda_available()
        return _cuda_available()

    def _now(self) -> float:
        if self._cuda():
            _cuda_synchronize()
        return time.perf_counter()

    # ------------------------------------------------------------------ control
    def activate(self) -> None:
        """Make this the profiler that :func:`phase` records into."""
        self._token = _ACTIVE.set(self)

    def deactivate(self) -> None:
        if self._token is not None:
            _ACTIVE.reset(self._token)
            self._token = None

    def __enter__(self) -> "StepProfiler":
        self.activate()
        return self

    def __exit__(self, *exc: object) -> None:
        self.deactivate()

    @contextmanager
    def step(self) -> Iterator["StepProfiler"]:
        """One step. Phases entered inside it are attributed to it."""
        if self._current is not None:
            raise RuntimeError("a step is already open: StepProfiler.step() does not nest")
        self._current, self._current_peak = {}, {}
        if self.memory and self._cuda():
            _cuda_reset_peak()
        self._step_started = self._now()
        try:
            yield self
        finally:
            total = self._now() - self._step_started
            if self._stack:
                open_names = ", ".join(entry.name for entry in self._stack)
                self._stack.clear()
                self._current, self._current_peak = None, {}
                raise RuntimeError(f"the step ended inside the phase(s) {open_names}")
            recorded = sum(self._current.values())
            # Everything in the step that no phase claimed. A large share here means a
            # cost nobody has instrumented yet, which is worth knowing.
            self._current[UNATTRIBUTED] = max(total - recorded, 0.0)
            self.steps.append(self._current)
            self.peaks.append(self._current_peak)
            self.totals.append(total)
            self._current, self._current_peak = None, {}

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time ``name``. Exclusive: time inside a nested phase belongs to the child."""
        if self._current is None:
            # Phases outside a step are ignored rather than fatal: the same instrumented
            # function is called by evaluation code that no profiler is driving.
            yield
            return
        now = self._now()
        if self._stack:                         # pause the parent's own-time accounting
            parent = self._stack[-1]
            parent.own += now - parent.started
        entry = _Open(name=name, started=now, memory=_cuda_peak() if self._should_track_memory() else 0)
        self._stack.append(entry)
        try:
            yield
        finally:
            ended = self._now()
            entry.own += ended - entry.started
            # The step may already have abandoned this phase - it clears the stack when
            # it ends inside one, and the context manager is finalised afterwards. Then
            # there is nothing to pop and nowhere to record, and saying so is the whole
            # of the cleanup.
            if entry in self._stack:
                self._stack.remove(entry)
            if self._current is not None:
                self._current[name] = self._current.get(name, 0.0) + entry.own
                if self._should_track_memory():
                    grew = max(_cuda_peak() - entry.memory, 0)
                    self._current_peak[name] = max(self._current_peak.get(name, 0.0), grew / 2 ** 30)
            if self._stack:                     # the parent resumes accumulating
                self._stack[-1].started = ended

    def _should_track_memory(self) -> bool:
        return self.memory and self._cuda()

    # ------------------------------------------------------------------ results
    def summary(self) -> dict:
        """Per-phase statistics over the steps after the warmup.

        Returns a dict with ``steps`` (how many were summarised), ``warmup``,
        ``step_ms`` (median, iqr, mean) and ``phases``: one entry per phase with its
        median and interquartile range in milliseconds, its share of the median step,
        and its peak CUDA allocation in GiB when memory was recorded.
        """
        kept = self.steps[self.warmup:]
        totals = self.totals[self.warmup:]
        peaks = self.peaks[self.warmup:]
        if not kept:
            return {"steps": 0, "warmup": self.warmup, "step_ms": None, "phases": {},
                    "synchronised": self._cuda()}

        step_median = float(np.median(totals))
        names = sorted({name for step in kept for name in step}, key=_phase_rank)
        phases = {}
        for name in names:
            values = np.array([step.get(name, 0.0) for step in kept], dtype=float)
            entry = {
                "median_ms": float(np.median(values) * 1e3),
                "iqr_ms": float((np.percentile(values, 75) - np.percentile(values, 25)) * 1e3),
                "mean_ms": float(values.mean() * 1e3),
                "share": float(np.median(values) / step_median) if step_median > 0 else 0.0,
            }
            measured = [peak[name] for peak in peaks if name in peak]
            if measured:
                entry["peak_gib"] = float(max(measured))
            phases[name] = entry
        return {
            "steps": len(kept),
            "warmup": self.warmup,
            "step_ms": {"median": step_median * 1e3,
                        "iqr": float((np.percentile(totals, 75) - np.percentile(totals, 25)) * 1e3),
                        "mean": float(np.mean(totals) * 1e3)},
            "phases": phases,
            "synchronised": self._cuda(),
        }

    def render(self, title: str = "Step profile") -> str:
        """The summary as a table, widest phase first in the step's own order."""
        summary = self.summary()
        if not summary["steps"]:
            return f"{title}: nothing to report ({len(self.steps)} step(s), warmup {self.warmup})"

        step = summary["step_ms"]
        with_memory = any("peak_gib" in entry for entry in summary["phases"].values())
        width = max(len(name) for name in summary["phases"])
        head = f"  {'phase':<{width}}  {'median':>9}  {'IQR':>8}  {'share':>6}"
        lines = [f"{title}: {summary['steps']} steps after {summary['warmup']} warm-up",
                 f"  step: {step['median']:.1f} ms median, IQR {step['iqr']:.1f} ms "
                 f"({1e3 / step['median']:.2f} steps/s)",
                 ""]
        lines.append(head + ("  peak GiB" if with_memory else ""))
        for name, entry in summary["phases"].items():
            row = (f"  {name:<{width}}  {entry['median_ms']:>7.1f}ms  {entry['iqr_ms']:>6.1f}ms  "
                   f"{entry['share'] * 100:>5.1f}%")
            if with_memory:
                row += f"  {entry.get('peak_gib', 0.0):>8.2f}" if "peak_gib" in entry else f"  {'-':>8}"
            lines.append(row)
        if not summary["synchronised"]:
            lines += ["", "  NOT synchronised: on a GPU these are launch times, not run times."]
        return "\n".join(lines)


def _phase_rank(name: str) -> tuple[int, str]:
    """Report order: the known phases in the order they happen, then the rest, then the remainder."""
    if name == UNATTRIBUTED:
        return (2, name)
    if name in PHASE_ORDER:
        return (0, f"{PHASE_ORDER.index(name):02d}")
    return (1, name)


@contextmanager
def phase(name: str) -> Iterator[None]:
    """Time ``name`` in the active profiler, or do nothing if none is running.

    This is what instrumented code calls. With no profiler active it is a context
    manager that does nothing, so leaving the calls in the training loop is free.
    """
    profiler = _ACTIVE.get()
    if profiler is None:
        yield
        return
    with profiler.phase(name):
        yield


@contextmanager
def profiled_step() -> Iterator[None]:
    """One step of the active profiler, or nothing at all if none is running.

    Lets the training loop be written once: wrapping its body in this costs nothing
    when no profiler is attached, so the loop does not grow a branch or an attribute
    for something that is off in every real run.
    """
    profiler = _ACTIVE.get()
    if profiler is None:
        yield
        return
    with profiler.step():
        yield


def active() -> "StepProfiler | None":
    """The profiler recording in this context, if any."""
    return _ACTIVE.get()


# ---------------------------------------------------------------------- torch shims
# Wrapped so the module imports and the tests run without torch, and so that a test can
# replace them to exercise the CUDA paths on a machine that has no GPU.

def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _cuda_synchronize() -> None:
    import torch

    torch.cuda.synchronize()


def _cuda_peak() -> int:
    import torch

    return int(torch.cuda.max_memory_allocated())


def _cuda_reset_peak() -> None:
    import torch

    torch.cuda.reset_peak_memory_stats()
