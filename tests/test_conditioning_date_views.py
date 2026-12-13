"""Unit tests of ``timemachine.conditioning.date_views``: which views see their date, and the years a step draws.

Covered, one behaviour per test: ``draw_dates`` (the midpoint without jitter, years inside each interval with
jitter, reproducible per generator, the dropout that marks a whole sample unknown); ``shown_dates`` (references
hidden only with ``date_views="targets"``); ``interval_widths`` (only for ``date_interval="integrate"``, widths in
years, a reversed interval clamped to zero). Runs in the core environment:

    .venv/bin/python -m pytest tests/test_conditioning_date_views.py
"""
from types import SimpleNamespace

import pytest
import torch

from timemachine.conditioning.date_views import DATE_VIEWS, draw_dates, interval_widths, shown_dates

INTERVALS = torch.tensor([[1890.0, 1900.0], [2012.0, 2012.01], [1850.0, 1851.0]])


def cfg(jitter=False, dropout=0.0, **extra):
    return SimpleNamespace(date_jitter=jitter, date_dropout=dropout, **extra)


def test_without_jitter_every_view_gets_its_intervals_midpoint():
    year, valid = draw_dates(INTERVALS, cfg())
    torch.testing.assert_close(year, torch.tensor([1895.0, 2012.005, 1850.5]))
    assert valid.all()


def test_with_jitter_years_fall_inside_their_intervals():
    generator = torch.Generator().manual_seed(0)
    for _ in range(50):
        year, _ = draw_dates(INTERVALS, cfg(jitter=True), generator)
        assert ((year >= INTERVALS[:, 0]) & (year < INTERVALS[:, 1] + 1e-3)).all()


def test_with_jitter_the_draws_spread_over_the_interval():
    generator = torch.Generator().manual_seed(0)
    years = torch.stack([draw_dates(INTERVALS, cfg(jitter=True), generator)[0][0] for _ in range(200)])
    assert years.min() < 1892 and years.max() > 1898


def test_the_same_generator_seed_draws_the_same_years():
    first = draw_dates(INTERVALS, cfg(jitter=True), torch.Generator().manual_seed(3))
    again = draw_dates(INTERVALS, cfg(jitter=True), torch.Generator().manual_seed(3))
    assert torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])


@pytest.mark.parametrize("dropout, expected", [(0.0, True), (1.0, False)])
def test_dropout_marks_every_date_of_the_sample_alike(dropout, expected):
    _, valid = draw_dates(INTERVALS, cfg(dropout=dropout), torch.Generator().manual_seed(0))
    assert valid.dtype == torch.bool and valid.tolist() == [expected] * 3


def test_dropout_drops_about_its_share_of_samples():
    generator = torch.Generator().manual_seed(0)
    dropped = [not bool(draw_dates(INTERVALS, cfg(dropout=0.25), generator)[1][0]) for _ in range(2000)]
    assert sum(dropped) / len(dropped) == pytest.approx(0.25, abs=0.03)


def test_the_years_are_float32_whatever_the_table_dtype():
    year, _ = draw_dates(INTERVALS.double(), cfg())
    assert year.dtype == torch.float32


def test_with_date_views_all_every_valid_view_shows_its_date():
    valid = torch.tensor([True, True, False, True])
    is_input = torch.tensor([True, False, False, True])
    assert shown_dates(valid, is_input, "all").tolist() == [True, True, False, True]


def test_with_date_views_targets_the_references_dates_are_hidden():
    valid = torch.tensor([True, True, False, True])
    is_input = torch.tensor([True, False, False, True])
    assert shown_dates(valid, is_input, "targets").tolist() == [False, True, False, False]


def test_the_two_date_view_settings_are_the_known_ones():
    assert DATE_VIEWS == ("all", "targets")


@pytest.mark.parametrize("setting", [None, "draw"])
def test_interval_widths_are_none_unless_the_step_integrates_over_the_interval(setting):
    config = cfg() if setting is None else cfg(date_interval=setting)
    assert interval_widths(INTERVALS, config) is None


def test_integrated_steps_get_each_intervals_width_in_years():
    widths = interval_widths(INTERVALS, cfg(date_interval="integrate"))
    torch.testing.assert_close(widths, torch.tensor([10.0, 0.01, 1.0]))


def test_a_reversed_or_empty_interval_has_width_zero():
    widths = interval_widths(torch.tensor([[1900.0, 1890.0], [2000.0, 2000.0]]), cfg(date_interval="integrate"))
    assert widths.tolist() == [0.0, 0.0]
