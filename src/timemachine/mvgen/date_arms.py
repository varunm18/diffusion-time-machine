"""Reading, measuring and forking the date module of a run (arms A, B and C of docs/date_conditioning_arms.md).

Three jobs that all need a checkpoint's date module and none of which needs a GPU, MVGenMaster or the
released weights:

* :func:`embedding_from_checkpoint` rebuilds the trained date module from a checkpoint's
  ``trainable["date"]`` and its ``finetune_config``. The module is
  :class:`timemachine.conditioning.era_encoding.DateFeatureEmbedding`, which is what
  ``timemachine.mvgen.date.DateEmbedding`` is, so what runs here is the very module that trained.
* :func:`encoding_report` and :func:`embedding_report` measure the properties that
  `docs/date_conditioning_arms.md` lists under "Date smoothness and leaks" (measurement 6), on the
  encoding alone and on a trained embedding. Every number has a counterpart already measured on ms1
  (docs/findings.md, 2026-11-30), so a report on ms1 is a check that this code agrees with that
  measurement, and a report on an arm is the comparison.
* :func:`fork_for_arm` writes the checkpoint an arm starts from: the source run's LoRA and appearance
  weights kept, the date module new (and therefore zero, so the arm equals the source at its first
  step). A new encoding changes the date MLP's input width, so its old weights cannot be loaded and
  must not be silently dropped either; this is the one place that decides what is kept.

Why the measurements are worth having as code and not as a notebook: the decision rule of the arms
("an arm is kept if ...") compares an arm against a control, and the comparison has to be the same
arithmetic on both. The numbers the plan quotes for ms1 were computed by hand once
(`data/benchmark/date_checks/`, renders not in git) and would otherwise be recomputed by hand for each
of four runs at each of several steps.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from timemachine.conditioning.era_encoding import (
    DATE_ENCODINGS, DateFeatureEmbedding, KNOT_FIRST, KNOT_LAST, KNOT_SPACING, encoding_table, knot_years,
)

# The prefix the date conditioner's state dict gives the embedding's own entries (the look's start with "look.").
EMBEDDING_PREFIX = "embedding."

# The years the reports measure on: the range our photographs cover, a tenth of a year apart. 1840 is the
# first knot and 2024 the last photograph in the data; 2030 would be past every real date.
REPORT_FIRST = 1840.0
REPORT_LAST = 2024.0
REPORT_STEP = 0.1

# The pairs of years the reports name one by one, each because a measurement on ms1 named it
# (docs/findings.md, 2026-11-30, and docs/date_conditioning_arms.md).
NAMED_PAIRS = (("2015_vs_2021", 2015.0, 2021.0),      # ms1: cosine 0.41, a jagged embedding inside one era
               ("1950_vs_2000", 1950.0, 2000.0),      # ms1: 0.60
               ("2000_vs_2020", 2000.0, 2020.0),      # ms1: 0.12, so the eras are not ordered
               ("2200_vs_2000", 2200.0, 2000.0),      # the Fourier octaves repeat: 2200 renders like 2000
               ("2030_vs_1830", 2030.0, 1830.0))      # and 2030 like 1830

# Notre-Dame's fire (15 April 2019) and the control half-year two years earlier: the leak measured at other
# places, which renders more change across the fire's half-year than across the control's.
FIRE_HALF_YEAR = (2019.0, 2019.6)
CONTROL_HALF_YEAR = (2017.0, 2017.6)


@dataclass(frozen=True)
class ArmSettings:
    """The date module's settings: what an arm changes, and what a checkpoint records."""

    encoding: str = "fourier"
    n_freqs: int = 8
    hidden_dim: int = 512
    knot_spacing: float = KNOT_SPACING
    knot_first: float = KNOT_FIRST
    knot_last: float = KNOT_LAST
    knot_basis: str = "hat"

    def __post_init__(self):
        if self.encoding not in DATE_ENCODINGS:
            raise ValueError(f"encoding must be one of {DATE_ENCODINGS}, got {self.encoding!r}")

    @classmethod
    def from_finetune_config(cls, config: Mapping[str, Any]) -> "ArmSettings":
        """The settings in a checkpoint's ``finetune_config``; a config saved before the arms is Fourier."""
        return cls(encoding=str(config.get("date_encoding", "fourier")),
                   n_freqs=int(config.get("date_freqs", 8)),
                   hidden_dim=int(config.get("date_hidden", 512)),
                   knot_spacing=float(config.get("date_knot_spacing", KNOT_SPACING)),
                   knot_first=float(config.get("date_knot_first", KNOT_FIRST)),
                   knot_last=float(config.get("date_knot_last", KNOT_LAST)),
                   knot_basis=str(config.get("date_knot_basis", "hat")))

    def as_finetune_fields(self) -> dict:
        """These settings as the ``finetune_config`` fields of a checkpoint (the inverse of the above)."""
        return {"date_encoding": self.encoding, "date_freqs": self.n_freqs, "date_hidden": self.hidden_dim,
                "date_knot_spacing": self.knot_spacing, "date_knot_first": self.knot_first,
                "date_knot_last": self.knot_last, "date_knot_basis": self.knot_basis}

    def build(self, out_dim: int) -> DateFeatureEmbedding:
        """A fresh date module of these settings (zero output, as every date module starts)."""
        return DateFeatureEmbedding(out_dim, self.n_freqs, self.hidden_dim, self.encoding,
                                    self.knot_spacing, self.knot_first, self.knot_last, self.knot_basis)

    def knots(self) -> torch.Tensor | None:
        """The knot grid of these settings, or None for the Fourier encoding."""
        if self.encoding != "knots":
            return None
        return knot_years(self.knot_first, self.knot_last, self.knot_spacing)


def load_checkpoint(path: str | Path) -> dict:
    """A checkpoint, read on the CPU. Separate so that the scripts and the tests read one the same way."""
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def embedding_state(checkpoint: Mapping[str, Any], weights: str = "trainable") -> dict[str, torch.Tensor]:
    """The date embedding's own entries of a checkpoint's ``weights`` group, without the conditioner's prefix.

    ``weights`` is ``"trainable"`` (what the run evaluated: its EMA, if it keeps one) or ``"raw_trainable"``
    (the raw weights, which only a ``latest.pt`` holds). ``KeyError`` if the checkpoint has no such group,
    and ``ValueError`` if it holds no date embedding at all (a LoRA-only run).
    """
    if weights not in ("trainable", "raw_trainable"):
        raise ValueError('weights must be "trainable" or "raw_trainable"')
    if weights not in checkpoint:
        raise KeyError(f"the checkpoint holds no {weights!r} weights"
                       + (" (only a latest.pt keeps the raw ones)" if weights == "raw_trainable" else ""))
    date = checkpoint[weights].get("date", {})
    state = {key[len(EMBEDDING_PREFIX):]: value for key, value in date.items()
             if key.startswith(EMBEDDING_PREFIX)}
    if not state:
        raise ValueError("the checkpoint's weights hold no date embedding: it is a run without a date")
    return state


def embedding_from_checkpoint(checkpoint: Mapping[str, Any], weights: str = "trainable") -> DateFeatureEmbedding:
    """A checkpoint's trained date module, in eval mode: its settings, loaded with its weights.

    The width comes from the weights themselves (the MLP's last layer), not from the settings, so a
    checkpoint of a model with another timestep width still reads.
    """
    state = embedding_state(checkpoint, weights)
    settings = ArmSettings.from_finetune_config(checkpoint.get("finetune_config", {}))
    module = settings.build(out_dim=int(state["mlp.2.weight"].shape[0]))
    if module.feature_dim != int(state["unknown"].numel()):
        raise ValueError(
            f"the checkpoint's date weights take {int(state['unknown'].numel())} features, the settings it "
            f"records make {module.feature_dim} ({settings.encoding}): the checkpoint's finetune_config does "
            "not describe its own weights")
    module.load_state_dict(state)
    module.eval()
    return module


# ----------------------------------------------------------------------------
# the measurements
# ----------------------------------------------------------------------------
def report_years(first: float = REPORT_FIRST, last: float = REPORT_LAST, step: float = REPORT_STEP
                 ) -> torch.Tensor:
    """The grid of years the reports measure on."""
    count = int(round((last - first) / step)) + 1
    return first + step * torch.arange(count, dtype=torch.float64)


def _unit(rows: torch.Tensor) -> torch.Tensor:
    return rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-12)


def _move(rows: torch.Tensor, years: torch.Tensor, gap: float) -> float:
    """The mean distance between the rows of years ``gap`` apart: how far a date of that error moves things."""
    step = int(round(gap / float(years[1] - years[0])))
    if step < 1 or step >= len(years):
        raise ValueError(f"a gap of {gap} years is not on this grid")
    return float((rows[step:] - rows[:-step]).norm(dim=1).mean())


def _pair_cosines(rows_of: Any) -> dict[str, float]:
    """The cosine between the vectors of each of :data:`NAMED_PAIRS`, from a callable years -> rows."""
    out = {}
    for name, left, right in NAMED_PAIRS:
        pair = _unit(rows_of(torch.tensor([left, right], dtype=torch.float64)))
        out[name] = float(pair[0] @ pair[1])
    return out


def _half_year_leak(rows_of: Any) -> dict[str, float]:
    """How far a half-year across Notre-Dame's fire moves things, against the same half-year two years earlier.

    A ratio above 1 is the leak measured at other places (ms1: renders change +1.1 to +1.6 grey levels more
    across April 2019 than across the same half-year at 2017). An encoding that cannot tell April 2019 from
    any other half-year gives exactly 1.
    """
    def distance(pair: tuple[float, float]) -> float:
        rows = rows_of(torch.tensor(list(pair), dtype=torch.float64))
        return float((rows[0] - rows[1]).norm())

    fire, control = distance(FIRE_HALF_YEAR), distance(CONTROL_HALF_YEAR)
    return {"fire_half_year": fire, "control_half_year": control,
            "fire_over_control": fire / control if control > 0 else float("inf")}


def _order_score(rows: torch.Tensor, years: torch.Tensor, samples: int = 400) -> float:
    """Of random triples of years, the share whose distances are ordered as the years are.

    For ``a < b < c``, an encoding that orders the eras has ``d(a, b) <= d(a, c)``. The Fourier octaves do
    not (ms1: 2000 and 2020 are further apart than 1950 and 2000), and a render that jumps between
    neighbouring years while far-apart years look alike is what that failure looks like.
    """
    generator = torch.Generator().manual_seed(0)
    picks = torch.randint(len(years), (samples, 3), generator=generator)
    picks = picks.sort(dim=1).values
    keep = (picks[:, 0] < picks[:, 1]) & (picks[:, 1] < picks[:, 2])
    picks = picks[keep]
    if not len(picks):
        return float("nan")
    near = (rows[picks[:, 1]] - rows[picks[:, 0]]).norm(dim=1)
    far = (rows[picks[:, 2]] - rows[picks[:, 0]]).norm(dim=1)
    return float((near <= far + 1e-9).double().mean())


def _aliasing(rows: torch.Tensor, years: torch.Tensor, apart: float = 150.0) -> dict[str, float]:
    """The closest two years at least ``apart`` years apart ever come to pointing the same way."""
    unit = _unit(rows)
    similarity = unit @ unit.T
    far = (years[:, None] - years[None, :]).abs() >= apart
    if not bool(far.any()):
        return {"max_cosine_far_apart": float("nan"), "years_apart": apart}
    index = int((similarity - 2 * (~far).double()).argmax())
    row, column = divmod(index, len(years))
    return {"max_cosine_far_apart": float(similarity[row, column]), "years_apart": apart,
            "closest_far_pair": [float(years[row]), float(years[column])]}


def _variance_shares(rows: torch.Tensor, components: int = 6) -> dict[str, float]:
    """How much of the grid's variation the first ``components`` principal directions hold (ms1: 6 -> 85%)."""
    centred = rows - rows.mean(0, keepdim=True)
    singular = torch.linalg.svdvals(centred)
    energy = singular.square()
    total = float(energy.sum())
    kept = float(energy[:components].sum())
    return {"components": components, "variance_share": kept / total if total > 0 else float("nan"),
            "rank_90_percent": int((energy.cumsum(0) / max(total, 1e-30) < 0.9).sum()) + 1}


def _interval_response(rows_of: Any, year: float = 1890.0,
                       widths: tuple[float, ...] = (0.0, 1.0, 10.0, 50.0)) -> dict[str, float]:
    """How much averaging over an interval of each width moves the vector away from the exact date's.

    Relative to the exact date's own norm, so 0 means the width changed nothing (which is what the Fourier
    encoding does for a run that draws a year instead of averaging, and what any encoding does at width 0).
    """
    exact = rows_of(torch.tensor([year], dtype=torch.float64))[0]
    scale = max(float(exact.norm()), 1e-12)
    out = {}
    for width in widths:
        averaged = rows_of(torch.tensor([year], dtype=torch.float64),
                           torch.tensor([width], dtype=torch.float64))[0]
        out[f"width_{width:g}y"] = float((averaged - exact).norm()) / scale
    return out


def encoding_report(settings: ArmSettings, years: torch.Tensor | None = None) -> dict:
    """Measurement 6 on the encoding alone: no training, no checkpoint, no GPU.

    What an encoding does before any weights are learned bounds what the learned embedding can do: a
    2-year jitter that is already in the features will be in the renders, and features that repeat every
    200 years cannot be unlearned.
    """
    years = report_years() if years is None else years.double()

    def rows_of(at: torch.Tensor, width: torch.Tensor | None = None) -> torch.Tensor:
        return encoding_table(at, settings.encoding, width, n_freqs=settings.n_freqs,
                              knots=settings.knots(), basis=settings.knot_basis).double()

    rows = rows_of(years)
    move_2, move_10 = _move(rows, years, 2.0), _move(rows, years, 10.0)
    return {"settings": settings.as_finetune_fields(),
            "features": int(rows.shape[1]),
            "move_2_years": move_2, "move_10_years": move_10,
            "jitter_ratio": move_2 / move_10 if move_10 > 0 else float("inf"),
            "order_score": _order_score(rows, years),
            **_aliasing(rows, years),
            "cosines": _pair_cosines(rows_of),
            "leak": _half_year_leak(rows_of),
            "interval": _interval_response(rows_of),
            "variance": _variance_shares(rows)}


def embedding_report(embedding: DateFeatureEmbedding, years: torch.Tensor | None = None) -> dict:
    """Measurement 6 on a trained date module: the same numbers, after the MLP.

    The module runs in float64 on the CPU with no gradient. ``embedding_rms`` is comparable to the
    ``date_rms`` the trainer logs, and ``move_*`` to the grey levels per pixel the renders moved by, in
    the sense that both grow together; the ratios are what compare across runs.
    """
    years = report_years() if years is None else years.double()
    module = embedding.double()

    def rows_of(at: torch.Tensor, width: torch.Tensor | None = None) -> torch.Tensor:
        with torch.no_grad():
            return module(at, torch.ones(len(at), dtype=torch.bool), width).double()

    rows = rows_of(years)
    move_2, move_10 = _move(rows, years, 2.0), _move(rows, years, 10.0)
    with torch.no_grad():
        unknown = module(years[:1], torch.zeros(1, dtype=torch.bool))
    return {"settings": module.settings(),
            "embedding_rms": float(rows.square().mean().sqrt()),
            "embedding_norm": float(rows.norm(dim=1).mean()),
            "unknown_norm": float(unknown.norm()),
            "move_2_years": move_2, "move_10_years": move_10,
            "jitter_ratio": move_2 / move_10 if move_10 > 0 else float("inf"),
            "order_score": _order_score(rows, years),
            **_aliasing(rows, years),
            "cosines": _pair_cosines(rows_of),
            "leak": _half_year_leak(rows_of),
            "interval": _interval_response(rows_of),
            "variance": _variance_shares(rows)}


# ----------------------------------------------------------------------------
# forking a run into an arm
# ----------------------------------------------------------------------------
def fork_for_arm(checkpoint: Mapping[str, Any], settings: ArmSettings, seed: int = 0) -> tuple[dict, dict]:
    """A checkpoint for an arm that changes the date module, and a record of what was kept.

    The source run's LoRA and appearance weights are copied, the date module is built fresh at
    ``settings`` and is therefore exactly zero, so the arm's first step equals the source checkpoint and
    the comparison against a plain continuation of that checkpoint starts from one model. Everything else
    a checkpoint holds (``look_stats``, ``train_config``, the step and the records of where the weights
    came from) is copied unchanged, because ``train.py --init-from`` reads them to tell the run what it
    started from and to warn about a different dataset or hold-out.

    Both weight groups a checkpoint can hold are forked (``trainable`` and, in a ``latest.pt``,
    ``raw_trainable``), with the same new date weights in each: a fork is a new run's starting point, and
    the EMA of the arm starts from the weights it loads, so the two groups should agree there.

    The optimiser state is NOT carried over, with or without this fork: ``init_from`` starts a run at step
    0 with a new optimiser, which is what makes the four arms comparable. A fork that kept a moment
    estimate of a parameter whose shape has changed could not be loaded at all.

    Returns:
        ``(fork, record)``. ``record`` names the groups kept, the date settings before and after, and the
        date module's feature width before and after, for the script to print and to store.
    """
    if "finetune_config" not in checkpoint or "trainable" not in checkpoint:
        raise ValueError("a checkpoint to fork needs its finetune_config and its trainable weights")
    before = ArmSettings.from_finetune_config(checkpoint["finetune_config"])
    source_state = embedding_state(checkpoint, "trainable")
    out_dim = int(source_state["mlp.2.weight"].shape[0])
    if before == settings:
        raise ValueError(f"the checkpoint's date module already has these settings ({settings.encoding}): "
                         "a fork would only reset its weights, which is not what an arm needs. Continue the "
                         "run instead, or give the arm's own settings.")
    torch.manual_seed(seed)                     # the arm's new parameters, reproducibly
    fresh = settings.build(out_dim)
    date = {f"{EMBEDDING_PREFIX}{key}": value.detach().clone() for key, value in fresh.state_dict().items()}

    fork = {key: value for key, value in checkpoint.items() if key not in ("trainable", "raw_trainable")}
    fork["finetune_config"] = {**checkpoint["finetune_config"], **settings.as_finetune_fields()}
    kept = []
    for group in ("trainable", "raw_trainable"):
        if group not in checkpoint:
            continue
        carried = {name: weights for name, weights in checkpoint[group].items() if name != "date"}
        fork[group] = {**carried, "date": date}
        kept.append(group)
    record = {"kept_weight_groups": kept,
              "carried": sorted(name for name in fork["trainable"] if name != "date"),
              "date_before": before.as_finetune_fields(), "date_after": settings.as_finetune_fields(),
              "features_before": int(source_state["unknown"].numel()), "features_after": fresh.feature_dim,
              "out_dim": out_dim, "source_step": int(checkpoint.get("step", -1)), "seed": seed}
    return fork, record


def check_fork(fork: Mapping[str, Any]) -> dict:
    """Read a fork back the way a run will: its date module must load, and must output exactly zero.

    Called by the script on what it is about to write, because a fork that does not load is found either
    here, in a second, or by a four-GPU job an hour into the queue.
    """
    module = embedding_from_checkpoint(fork, "trainable")
    years = torch.tensor([1850.0, 1890.0, 2015.0, 2021.0])
    with torch.no_grad():
        output = module(years, torch.ones(4, dtype=torch.bool))
        unknown = module(years, torch.zeros(4, dtype=torch.bool))
    largest = max(float(output.abs().max()), float(unknown.abs().max()))
    if largest != 0.0:
        raise ValueError(f"the forked date module does not start at zero (largest output {largest:g}): the "
                         "arm would not equal the checkpoint it forks at its first step")
    return {"loads": True, "zero_at_start": True, "features": module.feature_dim,
            "settings": module.settings()}
