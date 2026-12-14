"""Every number the write-up quotes, tied to the committed file it comes from.

``results/README.md``, ``docs/report/*.md`` and the paper quote around thirty measured numbers: a
PSNR of 14.17, a win on 56 of 57 targets, 57 targets in 7 places. Each of them was correct when it
was typed. None of them is checked by anything, so when a benchmark is re-scored -- a metric
implementation changes, a view set is dropped for a leak, a render is redone at a different step --
the documents keep the old number and nobody finds out until a reader does.

This module makes each quoted number a **claim**: a name, the file and computation it comes from,
the value that computation gave when the claim was last recorded, and the documents that quote it.
``scripts/report/check_claims.py`` then answers three questions in one command:

* does the committed data still give the recorded value? (if not: ``drifted`` -- the experiment
  changed and the write-up has not);
* does each document that should quote it still contain it? (if not: ``missing`` -- someone edited
  a sentence, or the claim is recorded against the wrong file);
* is the data there at all? (if not: ``no source``).

The point is not to police prose. It is that a final write-up is assembled over days from numbers
produced over weeks, and the cheapest way to be sure the table in the paper matches the JSON in the
repository is to have a command say so. Running it is one second and no GPU.

**Claims are specifications, not closures**: each one names a benchmark, a region, a kind of
quantity and its arguments, so the registry is data that can be read, extended and regenerated.
:func:`compute` resolves a specification against the committed scores through
``timemachine.eval.benchmark``, which means a claim about a paired difference is computed by the
same code that prints the table, not by a second implementation that could drift from it.

Recording new values is deliberate: ``check_claims.py --update`` rewrites :data:`REGISTRY_PATH` with
what the data gives now, and the change shows up as a diff to be reviewed and committed beside the
edits to the documents. There is no mode that quietly accepts a change.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from timemachine.eval import benchmark, stats

# The repository root, from this file's position in it (src/timemachine/eval/claims.py).
REPO = Path(__file__).resolve().parents[3]
# Where the recorded values live. JSON rather than Python so that --update rewrites data, not code.
REGISTRY_PATH = REPO / "data" / "report" / "claims.json"
# The benchmarks a claim can name, and where their scores live.
BENCHMARKS = {
    "nsc": REPO / "data" / "benchmark" / "nsc",
    "iconic": REPO / "data" / "benchmark" / "iconic",
}
# What a claim can be about.
KINDS = ("pooled", "paired", "wins", "shape")
# How close the recomputed value must be to the recorded one. A claim may set its own; this is the
# default and is deliberately tight, because these numbers are read off a committed file rather
# than measured afresh. Bootstrap endpoints are not claims for exactly this reason: they move with
# the seed, and a number that moves is not something a document should quote.
TOLERANCE = 5e-3


@dataclass(frozen=True)
class Claim:
    """One quoted number: where it comes from, what it was, and which documents repeat it."""

    name: str
    kind: str
    benchmark: str
    region: str = "right"
    # kind-specific arguments: method/metric for "pooled", this/other/metric for "paired" and
    # "wins", field for "shape".
    args: dict[str, Any] = field(default_factory=dict)
    value: float | None = None
    tolerance: float = TOLERANCE
    level: str = "place"
    # Documents that quote it, relative to the repository root, and how the number is written there.
    documents: tuple[str, ...] = ()
    text: str | None = None
    note: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"claim {self.name!r}: kind must be one of {KINDS}, got {self.kind!r}")
        if self.benchmark not in BENCHMARKS:
            raise ValueError(f"claim {self.name!r}: unknown benchmark {self.benchmark!r}; "
                             f"known: {', '.join(BENCHMARKS)}")

    def scores_path(self) -> Path:
        return BENCHMARKS[self.benchmark] / f"scores_{self.region}.json"

    def rendered(self) -> str:
        """How the value should appear in a document: ``text`` if given, else the metric's format."""
        if self.text is not None:
            return self.text
        if self.value is None:
            return ""
        if self.kind == "shape" or self.kind == "wins":
            return str(int(round(self.value)))
        metric = self.args.get("metric", "")
        return benchmark.format_value(metric, self.value)

    def as_dict(self) -> dict:
        out = {"name": self.name, "kind": self.kind, "benchmark": self.benchmark,
               "region": self.region, "args": dict(self.args), "value": self.value,
               "level": self.level, "documents": list(self.documents)}
        if self.tolerance != TOLERANCE:
            out["tolerance"] = self.tolerance
        if self.text is not None:
            out["text"] = self.text
        if self.note:
            out["note"] = self.note
        return out

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Claim":
        return cls(name=raw["name"], kind=raw["kind"], benchmark=raw["benchmark"],
                   region=raw.get("region", "right"), args=dict(raw.get("args", {})),
                   value=raw.get("value"), tolerance=float(raw.get("tolerance", TOLERANCE)),
                   level=raw.get("level", "place"), documents=tuple(raw.get("documents", ())),
                   text=raw.get("text"), note=raw.get("note", ""))


@dataclass(frozen=True)
class Result:
    """What checking one claim found."""

    claim: Claim
    status: str                 # "ok", "drifted", "missing", "no source", "error"
    computed: float | None = None
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def line(self) -> str:
        shown = "-" if self.computed is None else f"{self.computed:.6g}"
        recorded = "-" if self.claim.value is None else f"{self.claim.value:.6g}"
        mark = {"ok": "ok  ", "drifted": "DRIFT", "missing": "GONE", "no source": "NODATA",
                "error": "ERROR"}.get(self.status, self.status)
        return f"{mark:<6} {self.claim.name:<44} recorded {recorded:>10}  now {shown:>10}  {self.detail}".rstrip()


# ---------------------------------------------------------------------------
# computing a claim from the committed data
# ---------------------------------------------------------------------------
_SCORES_CACHE: dict[Path, benchmark.Scores] = {}
_COMPARE_CACHE: dict[tuple, benchmark.Comparison] = {}


def clear_cache() -> None:
    """Forget the loaded score files (the tests write new ones to the same paths)."""
    _SCORES_CACHE.clear()
    _COMPARE_CACHE.clear()


def _scores(path: Path) -> benchmark.Scores:
    if path not in _SCORES_CACHE:
        _SCORES_CACHE[path] = benchmark.load_scores(path)
    return _SCORES_CACHE[path]


def _comparison(claim: Claim, scores: benchmark.Scores) -> benchmark.Comparison:
    """The paired comparison a claim is about, computed once per (claim shape, scores file).

    The bootstrap is the slow part and no claim quotes it, so it is asked for with a small number of
    resamples; the mean, the standard error and the win counts, which claims do quote, do not depend
    on it at all.
    """
    key = (str(scores.path), claim.args["this"], claim.args["other"], claim.args["metric"], claim.level)
    if key not in _COMPARE_CACHE:
        _COMPARE_CACHE[key] = benchmark.compare(scores, claim.args["this"], claim.args["other"],
                                                claim.args["metric"], claim.level, resamples=200)
    return _COMPARE_CACHE[key]


def compute(claim: Claim) -> float:
    """The claim's value from the committed data now. Raises if the data cannot answer it."""
    path = claim.scores_path()
    if not path.is_file():
        raise FileNotFoundError(path)
    scores = _scores(path)
    if claim.kind == "shape":
        shape = scores.shape(claim.level)
        field_name = claim.args["field"]
        if field_name not in shape:
            raise KeyError(f"shape has no field {field_name!r}; have: {', '.join(shape)}")
        return float(shape[field_name])
    if claim.kind == "pooled":
        clusters = benchmark.clusters_for(scores.targets(), claim.level)
        estimate = stats.clustered_mean(scores.values(claim.args["method"], claim.args["metric"]),
                                        clusters)
        part = claim.args.get("part", "mean")
        value = {"mean": estimate.mean, "se": estimate.se}[part]
        if value is None:
            raise ValueError(f"no {part} for {claim.args['method']}/{claim.args['metric']}")
        return float(value)
    comparison = _comparison(claim, scores)
    if claim.kind == "paired":
        part = claim.args.get("part", "mean")
        value = {"mean": comparison.raw.mean, "se": comparison.raw.se}[part]
        if value is None:
            raise ValueError(f"no paired {part} for {claim.name}")
        return float(value)
    if claim.kind == "wins":
        part = claim.args.get("part", "wins")
        return float({"wins": comparison.signs.wins, "losses": comparison.signs.losses,
                      "decided": comparison.signs.decided}[part])
    raise ValueError(f"cannot compute a claim of kind {claim.kind!r}")


# ---------------------------------------------------------------------------
# the registry
# ---------------------------------------------------------------------------
def default_claims() -> list[Claim]:
    """The claims the write-up makes, with no recorded values: the shape of the registry.

    Used to build the registry the first time and to add claims to it later: ``--update`` fills in
    every value, and a claim already recorded keeps its documents and its note.
    """
    out: list[Claim] = []
    nsc_docs = ("results/README.md",)
    for method in ("released", "ours", "ours_own_look", "nsc"):
        for metric in benchmark.METRIC_NAMES:
            out.append(Claim(name=f"nsc/pooled/{method}/{metric}", kind="pooled", benchmark="nsc",
                             args={"method": method, "metric": metric}, documents=nsc_docs,
                             note="the benchmark table in results/README.md section 7"))
    for other in ("nsc", "released"):
        for metric in benchmark.METRIC_NAMES:
            out.append(Claim(name=f"nsc/paired/ours_own_look-{other}/{metric}", kind="paired",
                             benchmark="nsc",
                             args={"this": "ours_own_look", "other": other, "metric": metric},
                             note="paired over targets, clustered by place"))
            out.append(Claim(name=f"nsc/wins/ours_own_look-{other}/{metric}", kind="wins",
                             benchmark="nsc",
                             args={"this": "ours_own_look", "other": other, "metric": metric},
                             note="targets where ours is better"))
    for metric in ("psnr", "lpips"):
        out.append(Claim(name=f"iconic/paired/ours_own_look-released/{metric}", kind="paired",
                         benchmark="iconic",
                         args={"this": "ours_own_look", "other": "released", "metric": metric},
                         note="the second benchmark, built from posed old photographs"))
    for name, field_name in (("targets", "targets"), ("sets", "sets"), ("places", "places")):
        out.append(Claim(name=f"nsc/shape/{name}", kind="shape", benchmark="nsc",
                         args={"field": field_name}, documents=nsc_docs,
                         note="the size of the benchmark, as the write-up states it"))
        out.append(Claim(name=f"iconic/shape/{name}", kind="shape", benchmark="iconic",
                         args={"field": field_name}))
    return out


def load_registry(path: Path | str = REGISTRY_PATH) -> list[Claim]:
    """The recorded claims. An absent registry gives the default claims with no values."""
    path = Path(path)
    if not path.is_file():
        return default_claims()
    raw = json.loads(path.read_text())
    return [Claim.from_dict(entry) for entry in raw["claims"]]


def save_registry(claims: Sequence[Claim], path: Path | str = REGISTRY_PATH,
                  note: str = "") -> Path:
    """Write the registry, sorted by name, with a header saying how it is made."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"note": note or ("Numbers the write-up quotes, recorded from the committed benchmark "
                             "scores. Written by scripts/report/check_claims.py --update; check the "
                             "diff before committing it."),
            "claims": [claim.as_dict() for claim in sorted(claims, key=lambda c: c.name)]}
    path.write_text(json.dumps(body, indent=2, sort_keys=False) + "\n")
    return path


def merge(recorded: Sequence[Claim], wanted: Sequence[Claim] | None = None) -> list[Claim]:
    """The recorded claims plus any default claim not yet in them, keeping recorded values.

    So that adding a claim to :func:`default_claims` does not throw away the values and documents
    already recorded for the others.
    """
    wanted = default_claims() if wanted is None else wanted
    have = {claim.name: claim for claim in recorded}
    out = list(recorded)
    out.extend(claim for claim in wanted if claim.name not in have)
    return out


# ---------------------------------------------------------------------------
# checking
# ---------------------------------------------------------------------------
def document_quotes(claim: Claim, root: Path = REPO) -> list[tuple[str, bool]]:
    """For each document the claim names, whether its rendered value appears in it.

    The match is on the rendered number as a whole token (``14.17`` does not match inside
    ``114.175``), which is enough to catch the case this exists for: the data moved and the sentence
    did not.
    """
    rendered = claim.rendered()
    out = []
    for name in claim.documents:
        path = root / name
        if not path.is_file():
            out.append((name, False))
            continue
        pattern = re.compile(r"(?<![0-9.])" + re.escape(rendered) + r"(?![0-9])")
        out.append((name, bool(pattern.search(path.read_text()))))
    return out


def check(claim: Claim, root: Path = REPO) -> Result:
    """Recompute a claim, compare it with the recorded value and look for it in its documents."""
    try:
        now = compute(claim)
    except FileNotFoundError as missing:
        return Result(claim, "no source", None, f"no {missing}")
    except Exception as problem:                       # a changed file shape, a dropped method
        return Result(claim, "error", None, f"{type(problem).__name__}: {problem}")
    if claim.value is None:
        return Result(claim, "drifted", now, "no value recorded yet (run --update)")
    if abs(now - claim.value) > claim.tolerance:
        return Result(claim, "drifted", now,
                      f"moved by {now - claim.value:+.4g} (tolerance {claim.tolerance:g})")
    gone = [name for name, found in document_quotes(claim, root) if not found]
    if gone:
        return Result(claim, "missing", now,
                      f"{claim.rendered()!r} is not in {', '.join(gone)}")
    return Result(claim, "ok", now)


def check_all(claims: Sequence[Claim], root: Path = REPO) -> list[Result]:
    clear_cache()
    return [check(claim, root) for claim in claims]


def updated(claims: Sequence[Claim]) -> tuple[list[Claim], list[str]]:
    """The claims with their values recomputed, and a line per claim whose value moved."""
    clear_cache()
    out, changed = [], []
    for claim in claims:
        try:
            now = compute(claim)
        except Exception as problem:
            out.append(claim)
            changed.append(f"{claim.name}: left as it was ({type(problem).__name__}: {problem})")
            continue
        if claim.value is None:
            changed.append(f"{claim.name}: recorded {now:.6g}")
        elif abs(now - claim.value) > claim.tolerance:
            changed.append(f"{claim.name}: {claim.value:.6g} -> {now:.6g}")
        out.append(Claim(**{**claim.__dict__, "value": now}))
    return out, changed


def render_results(results: Sequence[Result]) -> str:
    """One line per claim, failures first, with a count at the end."""
    if not results:
        return "(no claims)"
    order = {"error": 0, "no source": 1, "drifted": 2, "missing": 3, "ok": 4}
    lines = [result.line() for result in sorted(results, key=lambda r: (order.get(r.status, 9),
                                                                        r.claim.name))]
    counts: dict[str, int] = {}
    for result in results:
        counts[result.status] = counts.get(result.status, 0) + 1
    summary = ", ".join(f"{count} {status}" for status, count in sorted(counts.items()))
    lines.append("")
    lines.append(f"{len(results)} claims: {summary}")
    return "\n".join(lines)
