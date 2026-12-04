"""Which training settings get the most training out of the GPU we have.

Training for longer is bounded by GPU hours, not by patience: a job has a wall-clock
limit, and what matters is how much of the model's learning fits inside it. Several
settings trade speed against memory - gradient checkpointing above all, which
``train.py`` describes as "faster, much more memory" without saying how much of
either - and nobody has measured them on this model, on this card, with this data.

This runs the real training loop under each setting and reports what each one costs,
so the choice is made from measurements rather than from the flag's help text.

**Throughput, not step rate.** The trap in a sweep like this is comparing steps per
second across settings that change how much work a step does. Halving ``n_targets``
makes steps faster and trains on less; doubling ``grad_accum`` makes steps slower and
trains on more. Both look like wins or losses in steps/s and neither is. So every
variant records how many views one optimiser step passes through the model -
``(n_ref + n_targets) * grad_accum`` - and the comparable number is **views per
second**. :func:`summarise` marks any variant whose work per step differs from the
baseline's, because for those two the steps/s column is not a comparison at all.

**Memory decides what is allowed.** A setting that is 40% faster is worthless if it
does not fit. Each variant reports its peak allocation, a variant that runs out of
memory is recorded as such rather than taking the sweep down with it, and
:func:`recommend` only ever proposes something that fits the budget it is given.

**Each variant runs in its own process.** Gradient checkpointing and precision are
decided when the model is built, and CUDA does not return fragmented memory to a
process that has OOMed. A fresh process per variant is the only way the numbers are
comparable and a crash is survivable.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping, Sequence

# Phrases CUDA and torch use when they run out of memory. A variant that hits one of
# these is a result ("does not fit"), not a failure of the sweep.
_OOM_PATTERNS = (
    "out of memory",
    "CUDA error: out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "cuDNN error: CUDNN_STATUS_ALLOC_FAILED",
)

# A throughput change under this is noise: repeated sweeps of the same settings on the
# same card moved by a few percent, which is the clock and the scheduler, not the code.
REGRESSION_TOLERANCE = 0.05

# Hours in the job a sweep is planning for. The class partition's limit is 3 days; a
# single number here keeps "how much more training" in units someone can act on.
DEFAULT_JOB_HOURS = 24.0


@dataclass(frozen=True)
class Variant:
    """One setting to measure.

    Args:
        name: what it is called in the table.
        args: the ``train.py`` options that make it, e.g. ``["--no-grad-checkpointing"]``.
        note: why it is in the sweep, printed under the table.
    """

    name: str
    args: tuple[str, ...] = ()
    note: str = ""


@dataclass
class VariantResult:
    """What a variant cost, or why it produced nothing."""

    variant: Variant
    ok: bool = False
    oom: bool = False
    error: str = ""
    step_ms: float | None = None
    step_iqr_ms: float | None = None
    peak_gib: float | None = None
    phases: dict = field(default_factory=dict)
    views_per_step: int | None = None

    @property
    def steps_per_s(self) -> float | None:
        if not self.ok or not self.step_ms:
            return None
        return 1e3 / self.step_ms

    @property
    def views_per_s(self) -> float | None:
        """The comparable throughput: views the model saw per second of training."""
        rate, views = self.steps_per_s, self.views_per_step
        if rate is None or not views:
            return None
        return rate * views

    def views_in(self, hours: float) -> float | None:
        rate = self.views_per_s
        return None if rate is None else rate * hours * 3600.0


# --------------------------------------------------------------------- the variants

def grad_checkpointing_variants() -> list[Variant]:
    return [Variant("grad-checkpointing (default)", (),
                    "activations recomputed in backward: slower, much less memory"),
            Variant("no grad-checkpointing", ("--no-grad-checkpointing",),
                    "every activation kept for backward: faster if it fits")]


def precision_variants() -> list[Variant]:
    return [Variant("precision fp32", ("--precision", "fp32")),
            Variant("precision bf16", ("--precision", "bf16"),
                    "half precision in the UNet; the warps stay fp32")]


def worker_variants(counts: Sequence[int] = (2, 4, 8)) -> list[Variant]:
    return [Variant(f"num-workers {n}", ("--num-workers", str(n)),
                    "only helps while the loop waits for data") for n in counts]


def accum_variants(counts: Sequence[int] = (1, 2, 4)) -> list[Variant]:
    return [Variant(f"grad-accum {n}", ("--grad-accum", str(n)),
                    "more samples per optimiser step: steps get slower, views/s is the "
                    "number to read") for n in counts]


def target_variants(counts: Sequence[int] = (3, 5)) -> list[Variant]:
    return [Variant(f"n-targets {n}", ("--n-targets", str(n)),
                    "changes the work per step: compare views/s, not steps/s")
            for n in counts]


KNOBS: dict[str, Callable[[], list[Variant]]] = {
    "grad-checkpointing": grad_checkpointing_variants,
    "precision": precision_variants,
    "num-workers": worker_variants,
    "grad-accum": accum_variants,
    "n-targets": target_variants,
}


def variants_for(knobs: Sequence[str]) -> list[Variant]:
    """The variants of the named knobs, the baseline first and without duplicates."""
    unknown = [knob for knob in knobs if knob not in KNOBS]
    if unknown:
        raise ValueError(f"unknown knob(s) {unknown}; known: {sorted(KNOBS)}")
    out: list[Variant] = [Variant("baseline", (), "the run's settings as they are")]
    seen = {out[0].args}
    for knob in knobs:
        for variant in KNOBS[knob]():
            if variant.args not in seen:
                seen.add(variant.args)
                out.append(variant)
    return out


# ------------------------------------------------------------------------ running

def views_per_step(args: Sequence[str], defaults: dict) -> int:
    """How many views one optimiser step passes through the model.

    ``(n_ref + n_targets) * grad_accum``, with the variant's own overrides applied over
    the run's defaults. This is what makes throughput comparable across settings that
    change the work a step does.
    """
    values = dict(defaults)
    for flag, key in (("--n-ref", "n_ref"), ("--n-targets", "n_targets"),
                      ("--grad-accum", "grad_accum")):
        if flag in args:
            values[key] = int(args[list(args).index(flag) + 1])
    return int((values["n_ref"] + values["n_targets"]) * values["grad_accum"])


def looks_like_oom(text: str) -> bool:
    return any(pattern.lower() in text.lower() for pattern in _OOM_PATTERNS)


def run_variant(variant: Variant, base_args: Sequence[str], script: Path, *,
                steps: int, warmup: int, defaults: dict, python: str | None = None,
                timeout: float = 3600.0, log: Callable[[str], None] = print) -> VariantResult:
    """Measure one variant by running ``profile_step.py`` in its own process."""
    result = VariantResult(variant=variant,
                           views_per_step=views_per_step(variant.args, defaults))
    with tempfile.TemporaryDirectory(prefix="mvgen_sweep_") as scratch:
        out = Path(scratch) / "profile.json"
        command = [python or sys.executable, str(script), *base_args, *variant.args,
                   "--profile-steps", str(steps), "--profile-warmup", str(warmup),
                   "--profile-out", str(out)]
        log(f"[sweep] {variant.name}: {' '.join(variant.args) or '(no overrides)'}")
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            result.error = f"no result within {timeout:.0f}s"
            return result
        output = (done.stdout or "") + (done.stderr or "")
        if done.returncode != 0:
            result.oom = looks_like_oom(output)
            result.error = "out of memory" if result.oom else _last_error(output)
            return result
        if not out.is_file():
            result.error = "the profile run wrote no JSON"
            return result
        try:
            payload = json.loads(out.read_text())
        except json.JSONDecodeError as exc:
            result.error = f"unreadable profile JSON: {exc}"
            return result

    summary = payload.get("summary") or {}
    step = summary.get("step_ms") or {}
    if not step:
        result.error = "the profile measured no steps"
        return result
    result.ok = True
    result.step_ms = float(step["median"])
    result.step_iqr_ms = float(step.get("iqr", 0.0))
    result.phases = summary.get("phases") or {}
    peaks = [entry["peak_gib"] for entry in result.phases.values() if "peak_gib" in entry]
    result.peak_gib = max(peaks) if peaks else None
    return result


def _last_error(output: str) -> str:
    """The most informative line of a failed run, for the table's error column."""
    lines = [line.strip() for line in output.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        if re.match(r"^[A-Za-z_.]*(Error|Exception)\b", line) or line.startswith("SystemExit"):
            return line[:120]
    return lines[-1][:120] if lines else "failed with no output"


def run_sweep(variants: Sequence[Variant], base_args: Sequence[str], script: Path, *,
              steps: int, warmup: int, defaults: dict, python: str | None = None,
              timeout: float = 3600.0, log: Callable[[str], None] = print) -> list[VariantResult]:
    return [run_variant(variant, base_args, script, steps=steps, warmup=warmup,
                        defaults=defaults, python=python, timeout=timeout, log=log)
            for variant in variants]


# ------------------------------------------------------------------------ reading

def summarise(results: Sequence[VariantResult], job_hours: float = DEFAULT_JOB_HOURS) -> dict:
    """Throughput relative to the first result that worked, and what it means per job."""
    baseline = next((result for result in results if result.ok), None)
    rows = []
    for result in results:
        row = {
            "name": result.variant.name,
            "args": list(result.variant.args),
            "note": result.variant.note,
            "ok": result.ok,
            "oom": result.oom,
            "error": result.error,
            "step_ms": result.step_ms,
            "step_iqr_ms": result.step_iqr_ms,
            "steps_per_s": result.steps_per_s,
            "views_per_step": result.views_per_step,
            "views_per_s": result.views_per_s,
            "peak_gib": result.peak_gib,
            "views_in_job": result.views_in(job_hours),
        }
        if baseline is not None and result.ok and baseline.views_per_s:
            row["speedup"] = result.views_per_s / baseline.views_per_s
            # steps/s only compares when a step means the same thing in both.
            row["same_work_per_step"] = result.views_per_step == baseline.views_per_step
        else:
            row["speedup"] = None
            row["same_work_per_step"] = None
        rows.append(row)
    return {"job_hours": job_hours,
            "baseline": None if baseline is None else baseline.variant.name,
            "variants": rows}


def recommend(summary: dict, memory_gib: float | None = None) -> str:
    """The fastest variant that fits, said in one sentence, or why there is no answer."""
    usable = [row for row in summary["variants"] if row["ok"] and row["views_per_s"]]
    if not usable:
        return "[sweep] nothing ran: no recommendation."
    if memory_gib is not None:
        fits = [row for row in usable
                if row["peak_gib"] is None or row["peak_gib"] <= memory_gib]
        dropped = len(usable) - len(fits)
        usable = fits
        if not usable:
            return (f"[sweep] every variant that ran needs more than {memory_gib:.0f} GiB: "
                    "lower --n-targets or --grad-accum before choosing anything else.")
    else:
        dropped = 0

    skipped = (f" {dropped} faster variant{'s were' if dropped > 1 else ' was'} left out for "
               f"needing more than {memory_gib:.0f} GiB." if dropped else "")
    best = max(usable, key=lambda row: row["views_per_s"])
    if best["name"] == summary["baseline"]:
        return ("[sweep] the run's current settings are already the fastest that fits."
                + skipped)
    gain = (best["speedup"] or 1.0) - 1.0
    extra = ""
    baseline_row = next((row for row in summary["variants"]
                         if row["name"] == summary["baseline"]), None)
    if baseline_row and baseline_row.get("views_in_job") and best.get("views_in_job"):
        more = best["views_in_job"] - baseline_row["views_in_job"]
        extra = (f" In a {summary['job_hours']:.0f} h job that is about "
                 f"{more / 1e3:,.0f}k more views through the model.")
    memory = "" if best["peak_gib"] is None else f", peaking at {best['peak_gib']:.1f} GiB"
    return (f"[sweep] fastest that fits: {best['name']} - {gain:+.0%} views/s against the "
            f"baseline{memory}.{extra}{skipped}")


def render(summary: dict) -> str:
    """The sweep as a table, fastest first among those that ran."""
    rows = summary["variants"]
    if not rows:
        return "[sweep] nothing to report."
    width = max(len(row["name"]) for row in rows)
    order = sorted(rows, key=lambda row: (not row["ok"], -(row["views_per_s"] or 0.0)))
    mixed = any(row["ok"] and row["same_work_per_step"] is False for row in rows)

    lines = [f"Settings sweep (baseline: {summary['baseline'] or 'none ran'}; "
             f"job of {summary['job_hours']:.0f} h)", ""]
    lines.append(f"  {'setting':<{width}}  {'views/s':>8}  {'vs base':>8}  {'step':>9}  "
                 f"{'peak GiB':>8}  {'views/step':>10}")
    for row in order:
        if not row["ok"]:
            why = "out of memory" if row["oom"] else (row["error"] or "failed")
            lines.append(f"  {row['name']:<{width}}  {why}")
            continue
        speed = f"{row['speedup']:.2f}x" if row["speedup"] else "-"
        mark = "" if row["same_work_per_step"] is not False else " *"
        peak = f"{row['peak_gib']:.1f}" if row["peak_gib"] is not None else "-"
        lines.append(f"  {row['name']:<{width}}  {row['views_per_s']:>8.1f}  {speed:>8}  "
                     f"{row['step_ms']:>7.0f}ms  {peak:>8}  {row['views_per_step']:>10}{mark}")
    if mixed:
        lines += ["", "  * a step does a different amount of work here, so its step time is not "
                      "comparable; views/s is."]
    notes = [(row["name"], row["note"]) for row in order if row["note"]]
    if notes:
        lines.append("")
        for name, note in notes:
            lines.append(f"  {name}: {note}")
    return "\n".join(lines)


# -------------------------------------------------------------------- comparing

def load_summary(path: str | Path) -> dict:
    """A sweep's JSON, as :func:`summarise` wrote it."""
    payload = json.loads(Path(path).read_text())
    if "variants" not in payload:
        raise ValueError(f"{path} is not a sweep summary (no 'variants')")
    return payload


def compare(old: dict, new: dict, tolerance: float = REGRESSION_TOLERANCE) -> dict:
    """What changed between two sweeps of the same settings.

    For watching the trainer's own cost over time: run a sweep, keep the JSON, and run
    it again after a change to see whether throughput moved. Variants are matched by
    name; one that is only in one of the two is reported as added or removed rather
    than silently ignored, since a renamed variant would otherwise look like both.

    A change smaller than ``tolerance`` is called noise: repeated sweeps of one setting
    on one card move by a few percent on their own.
    """
    before = {row["name"]: row for row in old.get("variants", [])}
    after = {row["name"]: row for row in new.get("variants", [])}

    rows, regressed, improved = [], [], []
    for name in sorted(set(before) | set(after)):
        was, now = before.get(name), after.get(name)
        entry: dict = {"name": name}
        if was is None or now is None:
            entry["status"] = "added" if was is None else "removed"
            rows.append(entry)
            continue
        entry["was"], entry["now"] = was.get("views_per_s"), now.get("views_per_s")
        if not was.get("ok") or not now.get("ok"):
            # A variant that used to fit and now does not is the most important thing
            # a comparison can say, so it gets its own status rather than "no data".
            entry["status"] = ("broke" if was.get("ok") and not now.get("ok")
                               else "fixed" if now.get("ok") else "failing")
            if entry["status"] == "broke":
                entry["error"] = now.get("error") or ""
                regressed.append(name)
            rows.append(entry)
            continue
        if not entry["was"]:
            entry["status"] = "unknown"
            rows.append(entry)
            continue
        change = entry["now"] / entry["was"] - 1.0
        entry["change"] = change
        entry["status"] = ("noise" if abs(change) < tolerance
                           else "faster" if change > 0 else "slower")
        if entry["status"] == "slower":
            regressed.append(name)
        elif entry["status"] == "faster":
            improved.append(name)
        rows.append(entry)

    return {"tolerance": tolerance, "variants": rows,
            "regressed": regressed, "improved": improved}


def render_comparison(result: Mapping) -> str:
    """The comparison as a table, worst change first."""
    rows = result.get("variants") or []
    if not rows:
        return "[sweep] nothing to compare."
    width = max(len(row["name"]) for row in rows)

    def rank(row: Mapping) -> float:
        return row.get("change", 0.0) if row.get("status") != "broke" else -99.0

    lines = [f"Against the earlier sweep (changes under {result['tolerance']:.0%} are noise)", ""]
    for row in sorted(rows, key=rank):
        if "change" in row:
            lines.append(f"  {row['name']:<{width}}  {row['change']:>+8.1%}  {row['status']}")
        elif row["status"] == "broke":
            lines.append(f"  {row['name']:<{width}}  {'broke':>8}  {row.get('error', '')}")
        else:
            lines.append(f"  {row['name']:<{width}}  {row['status']:>8}")
    if result["regressed"]:
        lines += ["", f"  REGRESSED: {', '.join(result['regressed'])}"]
    elif result["improved"]:
        lines += ["", f"  faster: {', '.join(result['improved'])}"]
    else:
        lines += ["", "  no change beyond noise."]
    return "\n".join(lines)
