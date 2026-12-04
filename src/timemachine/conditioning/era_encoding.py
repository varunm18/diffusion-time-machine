"""How a capture date becomes numbers: Fourier octaves, era knots, and averaging over a date's interval.

Until now a view's date entered the model through one encoding only: ``t = (year - 1900) / 100``, then
``sin`` and ``cos`` of ``2^k * pi * t`` for eight octaves, plus ``t`` itself
(:func:`timemachine.conditioning.date_embedding.fourier_date_features`). That encoding was chosen for
Notre-Dame alone, where the date had one sharp edge to draw (the fire of 15 April 2019) and the shortest
octave, a period of 1.6 years, is what lets April 2019 differ from March 2019 at all.

With 118 places the same shortness works against us, in three ways we have measured on ms1
(docs/findings.md, 2026-11-30; `data/benchmark/date_checks/`):

* **Jitter.** Moving a target's date by 2 years changes the render by 4.4-5.4 gray levels per pixel,
  about half of what 10 years does (8.5-10.4). A date two years off should barely matter; most of our
  dates are not that precise.
* **No order.** The learned embedding moves about 4 units per year against a norm of 10.5 (2015 vs 2021:
  cosine 0.41) and does not order the eras (1950 vs 2000: 0.60; 2000 vs 2020: 0.12).
* **Aliasing, and a leak.** The features repeat: 2200 reads like 2000 and 2030 like 1830, both seen in
  our renders. And Notre-Dame's April 2019 edge, a sharp feature of one year, is shared by every place:
  other places change more across 2019.0-2019.6 than across 2017.0-2017.6 (+1.1 to +1.6 gray levels).

This module adds the two encodings `docs/date_conditioning_arms.md` asks for in arm C, as two separate
factors, so that a comparison can tell which of them did the work:

**Era knots** (:func:`knot_features`). Piecewise-linear ramps at knots every 10 years from 1840 to 2030.
A date activates the two knots it lies between, in proportion to where it lies; dates outside the range
hold at the end knots. Nothing in the encoding can change faster than a decade, so the jitter and the
aliasing go, and a thin decade borrows from its neighbours through the interpolation. Two bases are
offered. ``"hat"`` is the usual tent basis, so exactly two features are non-zero and the vector sums to 1;
``"ramp"`` is its reverse cumulative sum, so the vector is monotone in the year and far-apart eras are far
apart in the encoding. The two are one fixed linear map apart (:func:`hat_to_ramp`), and the MLP's first
layer is linear, so **they can compute the same functions**: what differs is the geometry the gradient
sees. With hats a date's gradient reaches two knots; with ramps it reaches every knot up to that date, so
a signal shared by all later years (colour film, traffic, the city filling in) is cheaper to express and a
single year's accident is dearer. That is a hypothesis about optimisation, and the point of having both.

**Averaging over the interval** (the ``width`` argument of both encodings). A view's date is an interval,
not an instant: "circa 1890" is a year wide, a dated photograph is a day wide. Training has drawn a year
inside the interval at every step (``date_jitter``), which is unbiased but noisy, and tells the model
nothing about how precise the date is. Instead each feature can be **averaged over the interval**, exactly,
as Mip-NeRF integrates its positional encoding over a cone: the wider the interval, the more the fast
features cancel, so a vague date arrives coarse and a precise one arrives sharp, and the model can tell
them apart. Both encodings have a closed form:

* Fourier: the mean of ``sin(w t)`` over ``[t - d, t + d]`` is ``sin(w t) * sinc(w d)``, and likewise for
  ``cos``; ``sinc(x) = sin(x) / x``, which is 1 at ``d = 0``. A 10-year interval erases the 1.6-year
  octave (``sinc`` about 0.05) and leaves the 200-year one almost untouched (0.995).
* Knots: the mean of a tent over an interval, from the tent's piecewise-quadratic antiderivative
  (:func:`_hat_integral`), with the clamped tails outside the knot range added exactly.

At ``width = 0`` both reduce to the point encoding, to floating-point rounding, so one code path serves
both and a run with ``date_interval="draw"`` keeps doing exactly what it did before.

Every function here is pure ``torch``: no model, no vendored code, and no CUDA, so this module and its
tests (``tests/test_era_encoding.py``) run anywhere. :class:`timemachine.mvgen.date.DateEmbedding` is the
only caller that matters; it picks an encoding by name and keeps its own parameters, so the saved weights
of a Fourier run load as they always did.
"""
from __future__ import annotations

import math

import torch

from timemachine.conditioning.date_embedding import REFERENCE_YEAR, YEAR_SCALE, octave_freqs

# How a year reaches the date MLP. "fourier": the octaves used by every run so far; "knots": era knots.
DATE_ENCODINGS = ("fourier", "knots")
# The two knot bases (module docstring): the tent basis, or its reverse cumulative sum.
KNOT_BASES = ("hat", "ramp")
# What training does with a view's date interval: draw a year inside it, or average the encoding over it.
DATE_INTERVALS = ("draw", "integrate")

# The knot grid of arm C: every 10 years from 1840 (the first photographs of buildings we have) to 2030
# (beyond the last photograph, 2024, so that no real date sits on the clamped tail).
KNOT_FIRST = 1840.0
KNOT_LAST = 2030.0
KNOT_SPACING = 10.0


def _real(x: torch.Tensor) -> torch.Tensor:
    """``x`` as a floating tensor, never narrowing: an integer year becomes float32, a float64 year stays float64.

    The old ``fourier_date_features`` cast to float32 unconditionally. Here the diagnostics ask for float64
    (``scripts/mvgen/date_encoding_report.py``), and the interval averages need it: an interval a day wide is
    0.0027 years, and the tents' integral over it is a difference of two numbers of order 10, which in float32
    leaves about four digits of the answer. The model's own calls stay float32, as before.
    """
    return x if x.is_floating_point() else x.float()


def _accurate(x: torch.Tensor) -> torch.Tensor:
    """``x`` in float64 for the interval arithmetic, whatever precision the caller works in (see :func:`_real`)."""
    return x.double()


def knot_years(first: float = KNOT_FIRST, last: float = KNOT_LAST,
               spacing: float = KNOT_SPACING) -> torch.Tensor:
    """The knot grid as decimal years: ``first``, ``first + spacing``, ... up to and including ``last``.

    ``last - first`` must be a whole number of ``spacing`` steps, give or take rounding: the closed-form
    interval averages and the "the features sum to 1" invariant both assume one spacing for every gap, and
    a grid that does not reach ``last`` exactly would silently clamp real dates. ``ValueError`` otherwise.
    """
    if not (spacing > 0):
        raise ValueError(f"the knot spacing must be positive, got {spacing}")
    if not (last > first):
        raise ValueError(f"the last knot must be after the first, got {first} and {last}")
    steps = (last - first) / spacing
    rounded = round(steps)
    if abs(steps - rounded) > 1e-6 or rounded < 1:
        raise ValueError(f"{first} to {last} is {steps:.4f} steps of {spacing} years: the grid must reach the "
                         f"last knot in a whole number of steps")
    return first + spacing * torch.arange(rounded + 1, dtype=torch.float32)


def knot_spacing(knots: torch.Tensor) -> float:
    """The one spacing of a knot grid. ``ValueError`` if the grid is not increasing and evenly spaced."""
    if knots.ndim != 1 or knots.numel() < 2:
        raise ValueError(f"a knot grid needs at least 2 knots in one dimension, got {tuple(knots.shape)}")
    gaps = (knots[1:] - knots[:-1]).double()
    if float(gaps.min()) <= 0:
        raise ValueError("the knots must increase")
    spacing = float(gaps.mean())
    if float((gaps - spacing).abs().max()) > 1e-4 * spacing:
        raise ValueError("the knots must be evenly spaced (see knot_years)")
    return spacing


def hat_weights(year: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """``(N,)`` years -> ``(N, K)`` tent weights on ``knots``; dates outside the grid hold at its ends.

    Weight of knot ``k`` is ``max(0, 1 - |year - knot_k| / spacing)``: zero except at the two knots the
    year lies between, and the two weigh how far it lies between them. The weights of any year sum to 1
    (the year is clamped into the grid first, so this holds outside the grid too).
    """
    spacing = knot_spacing(knots)
    year = _real(year)
    clamped = year.clamp(float(knots[0]), float(knots[-1]))[..., None]
    return (1.0 - (clamped - knots.to(year.dtype)).abs() / spacing).clamp_min(0.0)


def hat_to_ramp(hats: torch.Tensor) -> torch.Tensor:
    """``(..., K)`` tent weights -> ``(..., K - 1)`` ramp weights: the reverse cumulative sum, last knot dropped.

    Ramp ``k`` is the total weight of every knot after ``k``, which for a tent basis is exactly
    ``clamp((year - knot_k) / spacing, 0, 1)``: 0 before knot ``k``, rising across the next gap, 1 after. The
    last knot's column is dropped because it is always 0, and because the tents sum to 1 the map loses
    nothing: the tents are recovered by differencing. So a ramp encoding and a tent encoding of the same
    grid are one fixed linear map apart, and an MLP reading either can compute the same functions.
    """
    return hats.flip(-1).cumsum(-1).flip(-1)[..., 1:]


def ramp_weights(year: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """``(N,)`` years -> ``(N, K - 1)`` ramp weights on ``knots`` (see :func:`hat_to_ramp`)."""
    return hat_to_ramp(hat_weights(year, knots))


def _hat_integral(upper: torch.Tensor, knots: torch.Tensor, spacing: float) -> torch.Tensor:
    """``(N, K)`` definite integral of each tent from minus infinity up to ``upper`` ``(N,)``, in years.

    In units ``u = (y - knot_k) / spacing`` the tent is ``max(0, 1 - |u|)``, whose antiderivative is
    ``G(u) = (clamp(u, -1, 0) + 1)^2 / 2 + (b - b^2 / 2)`` with ``b = clamp(u, 0, 1)``: 0 for ``u <= -1``,
    rising as a quadratic to 1/2 at the knot, to 1 at ``u = 1``, flat after. The integral in years is
    ``spacing * G(u)``.
    """
    u = (_accurate(upper)[..., None] - _accurate(knots)) / spacing
    rising = (u.clamp(-1.0, 0.0) + 1.0).square() * 0.5
    falling = u.clamp(0.0, 1.0)
    return spacing * (rising + falling - falling.square() * 0.5)


def mean_hat_weights(lo: torch.Tensor, hi: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """``(N, K)`` tent weights averaged over each interval ``[lo, hi]``; ``lo == hi`` gives :func:`hat_weights`.

    Outside the grid the weights are constant (the year is clamped), so the exact average over an interval
    that sticks out is the integral over the part inside the grid plus the overhanging length times the end
    knot's one-hot, all divided by the interval's length:

    ``mean = [(k0 - lo)+ * e_0 + integral over [clamp(lo), clamp(hi)] + (hi - kL)+ * e_K] / (hi - lo)``.

    Like :func:`hat_weights` the result sums to 1 for every row. ``ValueError`` if any ``hi < lo``.
    """
    lo, hi = _real(lo), _real(hi)
    if lo.shape != hi.shape:
        raise ValueError(f"lo and hi must have the same shape, got {tuple(lo.shape)} and {tuple(hi.shape)}")
    if bool((hi < lo).any()):
        raise ValueError("every date interval must have hi >= lo")
    spacing = knot_spacing(knots)
    first, last = float(knots[0]), float(knots[-1])
    inside = (_hat_integral(hi.clamp(first, last), knots, spacing)
              - _hat_integral(lo.clamp(first, last), knots, spacing))
    # The flat tails: an interval reaching before the first knot (or past the last) collects that knot alone.
    ends = _accurate(knots)
    before = _accurate((first - lo).clamp_min(0.0))[..., None] * (ends == ends[0])
    after = _accurate((hi - last).clamp_min(0.0))[..., None] * (ends == ends[-1])
    total = inside + before + after
    width = _accurate(hi - lo)[..., None]
    # A zero-width interval is a point: its average is the weight there, not 0/0.
    mean = torch.where(width > 0, total / width.clamp_min(torch.finfo(total.dtype).tiny),
                       hat_weights(lo, knots).double())
    return mean.to(lo.dtype)


def mean_ramp_weights(lo: torch.Tensor, hi: torch.Tensor, knots: torch.Tensor) -> torch.Tensor:
    """``(N, K - 1)`` ramp weights averaged over each interval (:func:`hat_to_ramp` of :func:`mean_hat_weights`).

    Averaging and the tent-to-ramp map are both linear, so their order does not matter; going through the
    tents keeps one implementation of the integral.
    """
    return hat_to_ramp(mean_hat_weights(lo, hi, knots))


def knot_features(year: torch.Tensor, knots: torch.Tensor, basis: str = "hat",
                  width: torch.Tensor | None = None) -> torch.Tensor:
    """The era-knot features of ``(N,)`` years: ``(N, K)`` tents or ``(N, K - 1)`` ramps.

    ``width`` ``(N,)``, in years, averages each feature over the interval of that width centred on the year
    (the module docstring); ``None`` or zero gives the encoding at the year itself. A negative width is a
    ``ValueError``, since an interval cannot be shorter than nothing.
    """
    if basis not in KNOT_BASES:
        raise ValueError(f"basis must be one of {KNOT_BASES}, got {basis!r}")
    if width is None:
        hats = hat_weights(year, knots)
    else:
        width, year = _real(width), _real(year)
        if bool((width < 0).any()):
            raise ValueError("a date interval cannot have a negative width")
        half = width / 2
        hats = mean_hat_weights(year - half, year + half, knots)
    return hats if basis == "hat" else hat_to_ramp(hats)


def knot_feature_dim(knots: torch.Tensor, basis: str = "hat") -> int:
    """How many features :func:`knot_features` returns for this grid and basis."""
    if basis not in KNOT_BASES:
        raise ValueError(f"basis must be one of {KNOT_BASES}, got {basis!r}")
    return int(knots.numel()) if basis == "hat" else int(knots.numel()) - 1


def _sinc(x: torch.Tensor) -> torch.Tensor:
    """``sin(x) / x``, and 1 at 0. ``torch.sinc`` is the normalised ``sin(pi x) / (pi x)``, hence the scaling."""
    return torch.sinc(x / math.pi)


def fourier_features(year: torch.Tensor, freqs: torch.Tensor, width: torch.Tensor | None = None) -> torch.Tensor:
    """``(N,)`` years -> ``(N, 2 F + 1)`` Fourier features, optionally averaged over an interval.

    The features of every run so far: ``sin(w t)`` and ``cos(w t)`` for each ``w`` in ``freqs``, then ``t``
    itself, with ``t = (year - 1900) / 100``. Same order and same columns as
    :func:`timemachine.conditioning.date_embedding.fourier_date_features`, which this reproduces exactly
    when ``width`` is ``None``, so an existing run's weights keep reading what they were trained on.

    With ``width`` ``(N,)`` in years, each feature is its exact mean over the interval of that width centred
    on the year: ``sin`` and ``cos`` keep their value at the centre and are damped by ``sinc(w * d)``, with
    ``d`` the half-width in ``t`` units, and ``t`` itself is its own mean. So a wide interval keeps the slow
    octaves and cancels the fast ones.
    """
    year = _real(year)
    freqs = freqs.to(year.dtype)
    t = ((year - REFERENCE_YEAR) / YEAR_SCALE)[..., None]
    sin, cos = torch.sin(t * freqs), torch.cos(t * freqs)
    if width is not None:
        width = _real(width)
        if bool((width < 0).any()):
            raise ValueError("a date interval cannot have a negative width")
        damping = _sinc(freqs * (width / (2 * YEAR_SCALE))[..., None])
        sin, cos = sin * damping, cos * damping
    return torch.cat([sin, cos, t], dim=-1)


def date_features(year: torch.Tensor, encoding: str = "fourier", width: torch.Tensor | None = None, *,
                  freqs: torch.Tensor | None = None, knots: torch.Tensor | None = None,
                  basis: str = "hat") -> torch.Tensor:
    """One entry point: the features of ``(N,)`` years under either encoding (see the module docstring).

    ``encoding="fourier"`` needs ``freqs`` (:func:`octave_freqs`), ``"knots"`` needs ``knots``
    (:func:`knot_years`) and reads ``basis``. ``width`` ``(N,)`` averages over each date's interval.
    """
    if encoding == "fourier":
        if freqs is None:
            raise ValueError('the "fourier" encoding needs its frequencies')
        return fourier_features(year, freqs, width)
    if encoding == "knots":
        if knots is None:
            raise ValueError('the "knots" encoding needs its knot grid')
        return knot_features(year, knots, basis, width)
    raise ValueError(f"encoding must be one of {DATE_ENCODINGS}, got {encoding!r}")


def feature_dim(encoding: str = "fourier", *, n_freqs: int | None = None, knots: torch.Tensor | None = None,
                basis: str = "hat") -> int:
    """How many features :func:`date_features` returns: what the date MLP's first layer must accept."""
    if encoding == "fourier":
        if n_freqs is None:
            raise ValueError('the "fourier" encoding needs its number of octaves')
        return 2 * int(n_freqs) + 1
    if encoding == "knots":
        if knots is None:
            raise ValueError('the "knots" encoding needs its knot grid')
        return knot_feature_dim(knots, basis)
    raise ValueError(f"encoding must be one of {DATE_ENCODINGS}, got {encoding!r}")


def encoding_table(years: torch.Tensor, encoding: str = "fourier", width: torch.Tensor | None = None, *,
                   n_freqs: int = 8, knots: torch.Tensor | None = None, basis: str = "hat") -> torch.Tensor:
    """The features of a grid of years, for the diagnostics (``scripts/mvgen/date_encoding_report.py``).

    Builds the Fourier frequencies or the default knot grid itself, so a caller that only has a run's
    settings need not know how either is made.
    """
    freqs = octave_freqs(n_freqs) if encoding == "fourier" else None
    if encoding == "knots" and knots is None:
        knots = knot_years()
    return date_features(years, encoding, width, freqs=freqs, knots=knots, basis=basis)


class DateFeatureEmbedding(torch.nn.Module):
    """A view's date -> a vector of the timestep embedding's width; exactly zero at initialisation.

    The features of either encoding (:func:`date_features`) through one hidden layer (SiLU) to ``out_dim``,
    with the last layer's weight and bias at zero, so a fresh module adds nothing and the model it is
    attached to is the released model, bit for bit. A view without a date uses a learned "unknown" feature
    vector in place of the features, which is what makes guidance on the date possible.

    This is the whole of the date module: no vendored code, no CUDA, nothing of MVGenMaster, so the
    diagnostics (``scripts/mvgen/date_encoding_report.py``) and the arm forker
    (``scripts/mvgen/fork_date_arm.py``) can build and run a checkpoint's date module anywhere.
    :class:`timemachine.mvgen.date.DateEmbedding` is this class under the name the trainer and every
    saved checkpoint use; the parameter names (``unknown``, ``mlp.0``, ``mlp.2``) are the ones Fourier
    runs were saved with, so their weights load unchanged.

    Args:
        out_dim: the width of the UNet's timestep embedding (1,280 in the released model).
        n_freqs: Fourier octaves, for ``encoding="fourier"``: periods of ``200 / 2^k`` years.
        hidden_dim: width of the hidden layer.
        encoding: one of :data:`DATE_ENCODINGS`.
        knot_spacing, knot_first, knot_last, knot_basis: the era grid, for ``encoding="knots"``.
    """

    def __init__(self, out_dim: int = 1280, n_freqs: int = 8, hidden_dim: int = 512,
                 encoding: str = "fourier", knot_spacing: float = KNOT_SPACING,
                 knot_first: float = KNOT_FIRST, knot_last: float = KNOT_LAST, knot_basis: str = "hat"):
        super().__init__()
        if encoding not in DATE_ENCODINGS:
            raise ValueError(f"encoding must be one of {DATE_ENCODINGS}, got {encoding!r}")
        if knot_basis not in KNOT_BASES:
            raise ValueError(f"knot_basis must be one of {KNOT_BASES}, got {knot_basis!r}")
        self.out_dim, self.encoding, self.knot_basis = out_dim, encoding, knot_basis
        # Non-persistent, as the Fourier frequencies have always been: both are fixed by the settings, which
        # the checkpoint stores, so a state dict holds the learned parameters and nothing else.
        if encoding == "fourier":
            self.register_buffer("freqs", octave_freqs(n_freqs), persistent=False)
            self.register_buffer("knots", torch.empty(0), persistent=False)
        else:
            self.register_buffer("freqs", torch.empty(0), persistent=False)
            self.register_buffer("knots", knot_years(knot_first, knot_last, knot_spacing), persistent=False)
        dim = feature_dim(encoding, n_freqs=n_freqs, knots=self.knots, basis=knot_basis)
        self.unknown = torch.nn.Parameter(torch.randn(dim) * 0.02)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(dim, hidden_dim), torch.nn.SiLU(),
                                       torch.nn.Linear(hidden_dim, out_dim))
        torch.nn.init.zeros_(self.mlp[-1].weight)
        torch.nn.init.zeros_(self.mlp[-1].bias)

    @property
    def feature_dim(self) -> int:
        """How many numbers the encoding produces: the width of ``unknown`` and of the MLP's input."""
        return int(self.unknown.numel())

    def features(self, year: torch.Tensor, valid: torch.Tensor,
                 width: torch.Tensor | None = None) -> torch.Tensor:
        """``(N,)`` years and validity -> ``(N, feature_dim)``; rows with no date get ``unknown``.

        ``width`` ``(N,)`` averages the features over each date's interval of that width
        (:func:`date_features`); ``None`` encodes the year itself. A row whose date is unknown gets
        ``unknown`` whatever its width.
        """
        feats = date_features(year, self.encoding, width, freqs=self.freqs, knots=self.knots,
                              basis=self.knot_basis)
        return torch.where(valid[:, None].bool(), feats, self.unknown.to(feats.dtype).expand_as(feats))

    def forward(self, year: torch.Tensor, valid: torch.Tensor | None = None,
                width: torch.Tensor | None = None) -> torch.Tensor:
        """``(N,)`` decimal years (and ``valid``, ``width``) -> ``(N, out_dim)``. ``valid=None``: all known."""
        if valid is None:
            valid = torch.ones_like(year, dtype=torch.bool)
        return self.mlp(self.features(year, valid, width))

    def settings(self) -> dict:
        """What this module's shape and arithmetic depend on, for a checkpoint's record and for comparisons."""
        out = {"encoding": self.encoding, "out_dim": self.out_dim, "hidden_dim": self.mlp[0].out_features,
               "feature_dim": self.feature_dim}
        if self.encoding == "fourier":
            out["n_freqs"] = int(self.freqs.numel())
        else:
            out.update(knot_first=float(self.knots[0]), knot_last=float(self.knots[-1]),
                       knot_spacing=knot_spacing(self.knots), knot_basis=self.knot_basis)
        return out
