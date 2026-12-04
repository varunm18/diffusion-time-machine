"""Which views see their date, and the years a training step gives them (used by both backbones).

A view's date is a ``[earliest, latest)`` interval (``circa 1890`` is not exactly 1890.5). Training draws a year
inside it and sometimes marks every date of a sample unknown (:func:`draw_dates`); at inference a view either shows
its date or not (:func:`shown_dates`: with ``date_views="targets"`` the references' dates are hidden, so a reference's
own date cannot double as a hint about the targets' era).
"""
from __future__ import annotations

from typing import Protocol

import torch

# Which views see their date. "targets": references always get the unknown date (docs/findings.md, 2026-11-18).
DATE_VIEWS = ("all", "targets")


class DateDrawConfig(Protocol):
    """The two fields :func:`draw_dates` reads (both backbones' ``LossConfig`` have them)."""

    date_jitter: bool     # draw years inside each view's interval (else: its midpoint)
    date_dropout: float   # share of samples whose dates are all marked unknown


def interval_widths(interval: torch.Tensor, cfg: object) -> torch.Tensor | None:
    """(T,) interval widths in years, for a step that averages the date encoding over the interval.

    ``None`` unless ``cfg`` has ``date_interval == "integrate"`` (MVGenMaster's ``LossConfig``; the SEVA
    one has no such field), which is what every run before the date arms did and what a run that does
    not ask for the integrated encoding keeps doing. A view with no date has an interval all the same,
    and its width is returned like any other: the embedding replaces the features of an unknown date
    whatever its width, so nothing here needs to know which views are dated.
    """
    if getattr(cfg, "date_interval", "draw") != "integrate":
        return None
    width = (interval[:, 1] - interval[:, 0]).float()
    return width.clamp_min(0.0)         # a table with hi == lo is a date known exactly, not an error


def shown_dates(valid: torch.Tensor, is_input: torch.Tensor, date_views: str) -> torch.Tensor:
    """Validity after hiding the references' dates when only targets see theirs."""
    return valid & ~is_input if date_views == "targets" else valid


def draw_dates(interval: torch.Tensor, cfg: DateDrawConfig, generator: torch.Generator | None = None
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """(T,) training years and validity from (T, 2) ``[earliest, latest)`` intervals."""
    lo, hi = interval[:, 0].float(), interval[:, 1].float()
    if cfg.date_jitter:
        u = torch.rand(lo.shape, generator=generator, device=lo.device)
        year = lo + u * (hi - lo)
    else:
        year = (lo + hi) / 2
    drop = torch.rand((), generator=generator, device=lo.device) < cfg.date_dropout
    valid = torch.full_like(year, not bool(drop), dtype=torch.bool)
    return year, valid
