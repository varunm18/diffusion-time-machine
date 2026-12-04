"""Tests for the date encodings (``timemachine.conditioning.era_encoding``).

Pure torch, no MVGenMaster: these run in any environment that has torch, which is the point of keeping
the encodings out of ``timemachine.mvgen.date``. Three kinds of test:

* the closed-form interval averages against numerical quadrature of the same functions, which is the
  only check that the derivations in the module docstring are right;
* the invariants a later reader will rely on (the features sum to 1, a zero-width interval is the point
  encoding, the Fourier columns are exactly the ones every run so far trained on);
* the three properties arm C exists for, stated as measurements rather than hopes: no year-scale jitter,
  no aliasing of far-apart eras, and no sharp feature at Notre-Dame's fire.
"""
import math

import pytest
import torch

from timemachine.conditioning import era_encoding as enc
from timemachine.conditioning.date_embedding import fourier_date_features, octave_freqs

KNOTS = enc.knot_years()
FREQS = octave_freqs(8)


def years(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float32)


def quadrature(fn, lo: float, hi: float, samples: int = 2_000_001) -> torch.Tensor:
    """The exact thing the closed forms claim to compute: the mean of ``fn`` over ``[lo, hi]``, in float64."""
    grid = torch.linspace(lo, hi, samples, dtype=torch.float64)
    values = fn(grid)
    if hi == lo:
        return values[0]
    return torch.trapezoid(values, grid, dim=0) / (hi - lo)


def hats_at(grid: torch.Tensor) -> torch.Tensor:
    """The tent weights of the default grid, computed in float64 for the quadrature reference."""
    knots = KNOTS.double()
    clamped = grid.clamp(float(knots[0]), float(knots[-1]))[:, None]
    return (1.0 - (clamped - knots).abs() / enc.KNOT_SPACING).clamp_min(0.0)


def fourier_at(grid: torch.Tensor) -> torch.Tensor:
    t = ((grid - 1900.0) / 100.0)[:, None]
    freqs = FREQS.double()
    return torch.cat([torch.sin(t * freqs), torch.cos(t * freqs), t], dim=-1)


# ----------------------------------------------------------------------------
# the knot grid
# ----------------------------------------------------------------------------
def test_the_default_grid_is_every_ten_years_from_1840_to_2030_inclusive():
    assert KNOTS.numel() == 20
    assert float(KNOTS[0]) == 1840.0 and float(KNOTS[-1]) == 2030.0
    assert enc.knot_spacing(KNOTS) == pytest.approx(10.0)


def test_a_grid_that_does_not_reach_its_last_knot_is_refused():
    # 1840 to 2025 in steps of 10 would stop at 2020 and silently clamp every date after it.
    with pytest.raises(ValueError, match="whole number of steps"):
        enc.knot_years(1840.0, 2025.0, 10.0)


@pytest.mark.parametrize("first, last, spacing", [(1840.0, 2030.0, 0.0), (1840.0, 2030.0, -10.0),
                                                  (2030.0, 1840.0, 10.0), (1900.0, 1900.0, 10.0)])
def test_a_degenerate_grid_is_refused(first, last, spacing):
    with pytest.raises(ValueError):
        enc.knot_years(first, last, spacing)


def test_a_grid_of_other_spacings_is_allowed_and_measured():
    five = enc.knot_years(1840.0, 2030.0, 5.0)
    assert five.numel() == 39 and enc.knot_spacing(five) == pytest.approx(5.0)


def test_knots_that_are_not_evenly_spaced_are_refused():
    uneven = torch.tensor([1840.0, 1850.0, 1875.0, 1900.0])
    with pytest.raises(ValueError, match="evenly spaced"):
        enc.knot_spacing(uneven)
    with pytest.raises(ValueError, match="evenly spaced"):
        enc.hat_weights(years(1890.0), uneven)


def test_knots_that_do_not_increase_are_refused():
    with pytest.raises(ValueError, match="must increase"):
        enc.knot_spacing(torch.tensor([1900.0, 1890.0, 1880.0]))


# ----------------------------------------------------------------------------
# tents and ramps at a point
# ----------------------------------------------------------------------------
def test_a_year_on_a_knot_activates_that_knot_alone():
    weights = enc.hat_weights(years(1900.0), KNOTS)[0]
    assert weights[KNOTS.tolist().index(1900.0)] == pytest.approx(1.0)
    assert weights.sum() == pytest.approx(1.0)
    assert int((weights > 0).sum()) == 1


def test_a_year_between_knots_splits_between_them_in_proportion():
    weights = enc.hat_weights(years(1893.0), KNOTS)[0]
    at_1890, at_1900 = KNOTS.tolist().index(1890.0), KNOTS.tolist().index(1900.0)
    assert weights[at_1890] == pytest.approx(0.7)
    assert weights[at_1900] == pytest.approx(0.3)
    assert int((weights > 0).sum()) == 2


@pytest.mark.parametrize("year", [1700.0, 1839.0, 1840.0, 1900.5, 2024.0, 2030.0, 2031.0, 2200.0, 5000.0])
def test_the_tent_weights_of_any_year_sum_to_one(year):
    assert float(enc.hat_weights(years(year), KNOTS).sum()) == pytest.approx(1.0)


def test_dates_outside_the_grid_hold_at_its_ends():
    before = enc.hat_weights(years(1700.0, 1800.0, 1839.9), KNOTS)
    after = enc.hat_weights(years(2030.1, 2200.0, 5000.0), KNOTS)
    assert torch.allclose(before, enc.hat_weights(years(1840.0), KNOTS).expand_as(before))
    assert torch.allclose(after, enc.hat_weights(years(2030.0), KNOTS).expand_as(after))


def test_the_ramp_weights_are_the_reverse_cumulative_sum_of_the_tents():
    grid = torch.linspace(1830.0, 2040.0, 211)
    hats = enc.hat_weights(grid, KNOTS)
    assert torch.allclose(enc.ramp_weights(grid, KNOTS), enc.hat_to_ramp(hats))
    # and that map is the closed form a reader would expect of a ramp
    expected = ((grid.clamp(1840.0, 2030.0)[:, None] - KNOTS[:-1]) / 10.0).clamp(0.0, 1.0)
    assert torch.allclose(enc.ramp_weights(grid, KNOTS), expected, atol=1e-6)


def test_the_ramp_weights_rise_with_the_year_and_the_tents_do_not():
    grid = torch.linspace(1840.0, 2030.0, 191)
    ramps = enc.ramp_weights(grid, KNOTS)
    assert bool(((ramps[1:] - ramps[:-1]) >= -1e-6).all())
    hats = enc.hat_weights(grid, KNOTS)
    assert not bool(((hats[1:] - hats[:-1]) >= -1e-6).all())


def test_the_tents_are_recovered_from_the_ramps_so_no_information_is_lost():
    # differencing the ramps, with the partition of unity supplying the last column
    grid = torch.linspace(1840.0, 2030.0, 77)
    ramps = enc.ramp_weights(grid, KNOTS)
    padded = torch.cat([torch.ones(len(grid), 1), ramps, torch.zeros(len(grid), 1)], dim=1)
    assert torch.allclose(padded[:, :-1] - padded[:, 1:], enc.hat_weights(grid, KNOTS), atol=1e-6)


def test_the_feature_count_matches_what_the_features_return():
    for basis in enc.KNOT_BASES:
        width = enc.knot_feature_dim(KNOTS, basis)
        assert enc.knot_features(years(1900.0), KNOTS, basis).shape == (1, width)
        assert enc.feature_dim("knots", knots=KNOTS, basis=basis) == width
    assert enc.feature_dim("fourier", n_freqs=8) == 17


# ----------------------------------------------------------------------------
# the interval averages, against quadrature
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("lo, hi", [(1890.0, 1891.0),      # a dated photograph, a year wide
                                    (1885.0, 1895.0),      # "circa 1890", a decade wide
                                    (1895.0, 1895.3),      # a precise date, a few months
                                    (1839.0, 1841.0),      # straddling the first knot
                                    (2029.0, 2031.0),      # straddling the last
                                    (1800.0, 1900.0),      # mostly before the grid
                                    (2025.0, 2035.0),      # mostly after it
                                    (1820.0, 2200.0),      # the whole grid and beyond
                                    (2019.0, 2019.6)])     # Notre-Dame's fire half-year
def test_the_mean_tent_weights_match_quadrature(lo, hi):
    got = enc.mean_hat_weights(years(lo), years(hi), KNOTS)[0].double()
    reference = quadrature(hats_at, lo, hi)
    assert torch.allclose(got, reference, atol=1e-5)
    assert float(got.sum()) == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("lo, hi", [(1890.0, 1891.0), (1885.0, 1895.0), (2019.0, 2019.6), (1839.0, 1841.0)])
def test_the_mean_ramp_weights_match_quadrature(lo, hi):
    got = enc.mean_ramp_weights(years(lo), years(hi), KNOTS)[0].double()
    reference = enc.hat_to_ramp(quadrature(hats_at, lo, hi))
    assert torch.allclose(got, reference, atol=1e-5)


@pytest.mark.parametrize("lo, hi", [(1890.0, 1891.0), (1885.0, 1895.0), (2019.0, 2019.6), (2014.0, 2016.0)])
def test_the_integrated_fourier_features_match_quadrature(lo, hi):
    width = years(hi - lo)
    got = enc.fourier_features(years((lo + hi) / 2), FREQS, width)[0].double()
    reference = quadrature(fourier_at, lo, hi)
    # float32 carries the shortest octave's phase (2^7 pi t) to about 1e-4 of a unit; that is the
    # tolerance here, not the formula's error, which is 2e-14 when the same call runs in float64.
    assert torch.allclose(got, reference, atol=2e-4)


def test_the_fourier_closed_form_is_exact_in_double_precision():
    lo, hi = 2019.0, 2019.6
    freqs = FREQS.double()
    got = enc.fourier_features(torch.tensor([(lo + hi) / 2], dtype=torch.float64), freqs,
                               torch.tensor([hi - lo], dtype=torch.float64))[0]
    assert torch.allclose(got, quadrature(fourier_at, lo, hi), atol=1e-12)


@pytest.mark.parametrize("encoding", enc.DATE_ENCODINGS)
def test_a_zero_width_interval_is_the_point_encoding(encoding):
    grid = torch.linspace(1840.0, 2030.0, 97)
    kwargs = {"freqs": FREQS} if encoding == "fourier" else {"knots": KNOTS}
    point = enc.date_features(grid, encoding, None, **kwargs)
    zero = enc.date_features(grid, encoding, torch.zeros_like(grid), **kwargs)
    assert torch.equal(point, zero)


def test_a_zero_width_interval_is_the_point_encoding_for_ramps_too():
    grid = torch.linspace(1840.0, 2030.0, 97)
    assert torch.equal(enc.knot_features(grid, KNOTS, "ramp"),
                       enc.knot_features(grid, KNOTS, "ramp", torch.zeros_like(grid)))


def test_an_interval_far_wider_than_the_grid_nearly_erases_the_year():
    grid = years(1850.0, 1900.0, 1950.0, 2020.0)
    wide = enc.knot_features(grid, KNOTS, width=torch.full_like(grid, 10_000.0))
    point = enc.knot_features(grid, KNOTS)
    # the point encodings are as far apart as they can be (disjoint knots); averaged over 10,000 years the
    # years differ only by how much of the interval hangs off each end of the grid
    assert float((point - point[:1]).abs().max()) == pytest.approx(1.0)
    assert float((wide - wide[:1]).abs().max()) < 0.05


def test_a_wide_interval_damps_the_fast_octaves_and_keeps_the_slow_ones():
    year, width = years(1890.0), years(10.0)
    damped = enc.fourier_features(year, FREQS, width)[0]
    sharp = enc.fourier_features(year, FREQS)[0]
    # column j is sin at frequency 2^j pi; the 200-year period survives, the 1.6-year one is erased
    slowest = abs(float(damped[0]) / float(sharp[0]))
    fastest = abs(float(damped[7]) / float(sharp[7]))
    assert slowest > 0.99
    assert fastest < 0.1


def test_the_mean_tent_weights_of_a_decade_wide_interval_are_flat_across_its_knots():
    # "circa 1890" should not prefer 1890 over 1885: averaged over 1885-1895 the two knots get equal weight
    weights = enc.mean_hat_weights(years(1885.0), years(1895.0), KNOTS)[0]
    at_1880, at_1890, at_1900 = (KNOTS.tolist().index(y) for y in (1880.0, 1890.0, 1900.0))
    assert float(weights[at_1880]) == pytest.approx(float(weights[at_1900]), abs=1e-6)
    assert float(weights[at_1890]) > float(weights[at_1880])


@pytest.mark.parametrize("encoding", enc.DATE_ENCODINGS)
def test_a_negative_interval_width_is_refused(encoding):
    kwargs = {"freqs": FREQS} if encoding == "fourier" else {"knots": KNOTS}
    with pytest.raises(ValueError, match="negative width"):
        enc.date_features(years(1900.0), encoding, years(-1.0), **kwargs)


def test_an_interval_that_runs_backwards_is_refused():
    with pytest.raises(ValueError, match="hi >= lo"):
        enc.mean_hat_weights(years(1900.0), years(1890.0), KNOTS)


def test_lo_and_hi_must_have_the_same_shape():
    with pytest.raises(ValueError, match="same shape"):
        enc.mean_hat_weights(years(1900.0, 1910.0), years(1920.0), KNOTS)


def test_a_day_wide_interval_is_exactly_the_encoding_at_its_midpoint():
    # The average of an affine function over an interval is its value at the midpoint, so inside one knot
    # gap the interval average is not an approximation at all. It is also where float32 would lose the
    # answer to cancellation (a day is 0.0027 years), which is why the integral runs in float64.
    lo, hi = years(1890.0), years(1890.0 + 1 / 365)
    averaged = enc.mean_hat_weights(lo, hi, KNOTS)
    assert torch.allclose(averaged, enc.hat_weights((lo + hi) / 2, KNOTS), atol=1e-7)
    assert float(averaged.sum()) == pytest.approx(1.0, abs=1e-7)


def test_the_interval_average_is_finite_and_sums_to_one_on_a_hard_mixture():
    lo = years(1900.0, 1700.0, 2030.0, 1890.0, 2500.0)
    hi = years(1900.0, 2300.0, 2030.0, 1890.001, 2500.0)
    weights = enc.mean_hat_weights(lo, hi, KNOTS)
    assert bool(torch.isfinite(weights).all())
    assert torch.allclose(weights.sum(-1), torch.ones(5), atol=1e-5)


# ----------------------------------------------------------------------------
# compatibility with the Fourier runs already trained
# ----------------------------------------------------------------------------
def test_the_fourier_features_are_exactly_the_ones_every_run_so_far_trained_on():
    grid = torch.linspace(1840.0, 2030.0, 191)
    valid = torch.ones(len(grid), dtype=torch.bool)
    legacy = fourier_date_features(grid, valid, FREQS, torch.zeros(17))
    assert torch.equal(enc.fourier_features(grid, FREQS), legacy)


def test_the_t_column_is_last_and_is_the_scaled_year():
    features = enc.fourier_features(years(1900.0, 2000.0), FREQS)
    assert float(features[0, -1]) == pytest.approx(0.0)
    assert float(features[1, -1]) == pytest.approx(1.0)


def test_sinc_is_one_at_zero_and_has_no_nan():
    x = torch.tensor([0.0, 1e-12, 1.0, math.pi, 1e6])
    out = enc._sinc(x)
    assert float(out[0]) == pytest.approx(1.0)
    assert bool(torch.isfinite(out).all())


# ----------------------------------------------------------------------------
# the three properties arm C exists for (docs/date_conditioning_arms.md, measurement 6)
# ----------------------------------------------------------------------------
def encoding_step(encoding: str, year: float, gap: float, basis: str = "hat") -> float:
    """How far the features move when a date moves by ``gap`` years: the root mean square difference."""
    kwargs = {"freqs": FREQS} if encoding == "fourier" else {"knots": KNOTS, "basis": basis}
    pair = enc.date_features(years(year, year + gap), encoding, None, **kwargs)
    return float((pair[0] - pair[1]).pow(2).mean().sqrt())


@pytest.mark.parametrize("basis", enc.KNOT_BASES)
def test_inside_a_decade_the_knot_features_move_in_proportion_to_the_gap(basis):
    # Nothing in the encoding changes faster than the knot spacing: within one gap it is affine, so a
    # 2-year move is exactly two fifths of a 5-year move. This is the jitter the Fourier octaves had.
    small = encoding_step("knots", 1890.0, 2.0, basis)
    large = encoding_step("knots", 1890.0, 5.0, basis)
    assert small / large == pytest.approx(0.4, abs=1e-4)


@pytest.mark.parametrize("basis", enc.KNOT_BASES)
def test_two_years_move_the_knot_features_much_less_than_ten_years_do(basis):
    small, large = encoding_step("knots", 1893.0, 2.0, basis), encoding_step("knots", 1893.0, 10.0, basis)
    assert small / large < 0.35


def test_two_years_move_the_fourier_features_nearly_as_far_as_ten_years_do():
    # Measured on ms1: a 2-year move changes a render about half as much as a 10-year move. The encoding
    # is where that comes from - here it is 0.79 of the way, before the MLP has done anything.
    small, large = encoding_step("fourier", 1893.0, 2.0), encoding_step("fourier", 1893.0, 10.0)
    assert small / large > 0.7


@pytest.mark.parametrize("basis", enc.KNOT_BASES)
def test_the_knot_features_never_make_two_eras_inside_the_grid_look_alike(basis):
    grid = torch.linspace(1840.0, 2030.0, 191)
    table = enc.encoding_table(grid, "knots", knots=KNOTS, basis=basis)
    unit = table / table.norm(dim=1, keepdim=True).clamp_min(1e-12)
    similarity = unit @ unit.T
    far = (grid[:, None] - grid[None, :]).abs() >= 50.0
    assert float(similarity[far].max()) < 0.9


def test_the_periodic_fourier_columns_of_years_two_centuries_apart_are_identical():
    # Why 2200 renders like 2000 and 2030 like 1830: the longest octave has a period of 200 years, so all
    # 16 sin and cos columns repeat exactly. Only the 17th column, t itself, tells the two apart - one
    # number out of seventeen, against a feature vector of norm 2.83.
    for later, earlier in ((2200.0, 2000.0), (2030.0, 1830.0), (2500.0, 1900.0)):
        pair = enc.fourier_features(years(later, earlier), FREQS)[:, :16]
        assert float((pair[0] - pair[1]).norm()) < 1e-4
        assert float(pair[0].norm()) == pytest.approx(math.sqrt(8.0), abs=1e-5)


def test_the_knot_features_hold_at_the_last_knot_instead_of_wrapping_round():
    # The knots cannot alias: a date past the grid is the last knot, which is extrapolation the reader can
    # see, not a year two centuries earlier wearing its features.
    beyond = enc.knot_features(years(2200.0, 2500.0, 5000.0), KNOTS)
    assert torch.allclose(beyond, enc.knot_features(years(2030.0), KNOTS).expand_as(beyond))
    assert not torch.allclose(beyond[0], enc.knot_features(years(2000.0), KNOTS)[0])


@pytest.mark.parametrize("basis", enc.KNOT_BASES)
def test_the_knot_features_have_no_sharp_edge_at_notre_dames_fire(basis):
    # Measured on ms1: other places change more across April 2019 than across the same half-year at 2017.
    # No encoding should single out that half-year; a knot grid cannot, since both halves sit in one decade.
    fire = encoding_step("knots", 2019.0, 0.6, basis)
    control = encoding_step("knots", 2017.0, 0.6, basis)
    assert fire == pytest.approx(control, rel=1e-5)


def test_the_knot_features_still_separate_the_two_sides_of_a_decade():
    # Smoothness must not mean blindness: 2015 and 2021 are different inputs, by a tenth of the grid's reach.
    gap = encoding_step("knots", 2015.0, 6.0)
    assert gap > 0.1 * encoding_step("knots", 1840.0, 190.0)


# ----------------------------------------------------------------------------
# the one entry point, and the shapes a caller can rely on
# ----------------------------------------------------------------------------
def test_date_features_dispatches_to_both_encodings():
    year = years(1893.0)
    assert torch.equal(enc.date_features(year, "fourier", freqs=FREQS), enc.fourier_features(year, FREQS))
    assert torch.equal(enc.date_features(year, "knots", knots=KNOTS), enc.knot_features(year, KNOTS))


@pytest.mark.parametrize("encoding, missing", [("fourier", "frequencies"), ("knots", "knot grid")])
def test_date_features_says_what_an_encoding_needs(encoding, missing):
    with pytest.raises(ValueError, match=missing):
        enc.date_features(years(1900.0), encoding)


@pytest.mark.parametrize("name", ["", "era", "Fourier", "knot"])
def test_an_unknown_encoding_or_basis_is_refused(name):
    with pytest.raises(ValueError, match="encoding must be one of"):
        enc.date_features(years(1900.0), name, knots=KNOTS)
    with pytest.raises(ValueError, match="basis must be one of"):
        enc.knot_features(years(1900.0), KNOTS, name)


def test_the_encodings_keep_their_input_shape_and_dtype_rules():
    batch = torch.linspace(1850.0, 2020.0, 13)
    for encoding, kwargs in (("fourier", {"freqs": FREQS}), ("knots", {"knots": KNOTS})):
        width = torch.full_like(batch, 2.0)
        out = enc.date_features(batch, encoding, width, **kwargs)
        assert out.shape[0] == 13 and out.dtype == torch.float32
        assert bool(torch.isfinite(out).all())


def test_integer_years_are_accepted_and_promoted():
    # view tables hold float32, but a caller passing a long tensor should not get integer arithmetic
    out = enc.knot_features(torch.tensor([1900, 1950]), KNOTS)
    assert out.dtype == torch.float32 and torch.allclose(out.sum(-1), torch.ones(2))


def test_the_encodings_are_differentiable_in_the_year():
    year = torch.tensor([1893.0], requires_grad=True)
    enc.knot_features(year, KNOTS).sum().backward()
    assert year.grad is not None and bool(torch.isfinite(year.grad).all())


@pytest.mark.parametrize("basis, touched", [("hat", 2), ("ramp", 12)])
def test_a_tent_date_reaches_two_knots_and_a_ramp_date_every_knot_before_it(basis, touched):
    # The optimisation claim of the module docstring, as a measurement. 1953 lies between the 12th and
    # 13th knots (1950 and 1960): as tents it feeds those two, as ramps every ramp up to it.
    weights = torch.zeros(enc.knot_feature_dim(KNOTS, basis), requires_grad=True)
    features = enc.knot_features(years(1953.0), KNOTS, basis)[0]
    (features * weights).sum().backward()
    assert int((weights.grad.abs() > 0).sum()) == touched


def test_encoding_table_builds_its_own_frequencies_and_default_grid():
    grid = torch.linspace(1850.0, 2020.0, 9)
    assert enc.encoding_table(grid, "fourier", n_freqs=4).shape == (9, 9)
    assert enc.encoding_table(grid, "knots").shape == (9, 20)
    assert enc.encoding_table(grid, "knots", basis="ramp").shape == (9, 19)
