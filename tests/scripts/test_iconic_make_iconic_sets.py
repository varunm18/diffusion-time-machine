"""Unit tests for ``scripts/iconic/make_iconic_sets.py``, the benchmark view sets of the iconic changed places.

Covered: :func:`depth_ok` (rows without a depth record are not reliable), :func:`best_partners` (ranking by shared
points, the per-view ``min_shared`` floor, ``k``, stable ties, zero scores dropped), :func:`draw_sets` on synthetic
scene folders (one ``old_targets`` set of 3 modern references and 5 old targets, one ``old_references`` set of 3 old
references and 5 modern targets, the fields of a set, determinism by seed, one set per era between event edges with
no shared target, and the views it must never pick: unusable, outside the "then" window, modern without reliable
depth, old without a modern partner) and ``main`` (one JSON list of every place's sets, parent folder created).

Tiny synthetic folders (``views.parquet``, ``depth_stats.parquet``, ``covisibility.npy``) in ``tmp_path``. Runs in
the project's environment (``.venv``).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from tests.helpers import load_script

sets_module = load_script("iconic/make_iconic_sets")
draw_sets, best_partners, depth_ok = sets_module.draw_sets, sets_module.best_partners, sets_module.depth_ok

WINDOW = (1800, 1960)


def write_folder(folder, dates, usable=None, depth=None, covis=None, shared: int = 50):
    """A scene folder: views with ``dates``; every pair of views shares ``shared`` points unless ``covis`` is given."""
    n = len(dates)
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"date_mid": np.asarray(dates, float),
                  "usable": np.ones(n, bool) if usable is None else usable}).to_parquet(folder / "views.parquet")
    pd.DataFrame({"row": np.arange(n), "ok": np.ones(n, bool) if depth is None else depth}).to_parquet(
        folder / "depth_stats.parquet")
    np.save(folder / "covisibility.npy", np.full((n, n), shared, np.uint16) if covis is None else covis)
    return folder


OLD = [1900.0, 1910.0, 1920.0, 1930.0, 1940.0, 1950.0]
MODERN = [2005.0, 2006.0, 2007.0, 2008.0, 2009.0]


@pytest.fixture
def folder(tmp_path):
    return write_folder(tmp_path / "537_model0", OLD + MODERN)


def by_kind(sets: list[dict]) -> dict[str, dict]:
    return {s["name"].split("/")[1]: s for s in sets}


# ----------------------------------------------------------------------------------------------------------------
# depth_ok, best_partners
# ----------------------------------------------------------------------------------------------------------------
def test_depth_ok_reads_the_ok_flag_of_each_listed_row(tmp_path):
    pd.DataFrame({"row": [0, 2, 3], "ok": [True, False, True]}).to_parquet(tmp_path / "depth_stats.parquet")
    np.testing.assert_array_equal(depth_ok(tmp_path, 5), [True, False, False, True, False])


def test_depth_ok_treats_every_row_without_depth_as_unreliable(tmp_path):
    pd.DataFrame({"row": np.array([], int), "ok": np.array([], bool)}).to_parquet(tmp_path / "depth_stats.parquet")
    assert not depth_ok(tmp_path, 3).any()


@pytest.fixture
def covis5():
    covis = np.zeros((5, 5), np.uint16)
    covis[1, 0], covis[2, 0], covis[3, 0], covis[4, 0] = 30, 50, 10, 50
    return covis


def test_best_partners_ranks_the_pool_by_shared_points_with_stable_ties(covis5):
    assert best_partners(covis5, [0], np.array([1, 2, 3, 4]), 3, 20) == [2, 4, 1]


def test_best_partners_returns_at_most_k_views(covis5):
    assert best_partners(covis5, [0], np.array([1, 2, 3, 4]), 1, 20) == [2]


def test_best_partners_leaves_out_views_below_the_shared_floor_with_every_row(covis5):
    assert 3 not in best_partners(covis5, [0], np.array([1, 2, 3, 4]), 10, 20)


def test_best_partners_sums_the_shared_points_over_all_rows():
    covis = np.zeros((4, 4), np.uint16)
    covis[2, 0], covis[2, 1] = 25, 25            # 50 in all, each above the floor
    covis[3, 0], covis[3, 1] = 40, 0             # 40 in all
    assert best_partners(covis, [0, 1], np.array([2, 3]), 2, 20) == [2, 3]


def test_best_partners_drops_views_sharing_no_points_even_with_a_zero_floor():
    covis = np.zeros((3, 3), np.uint16)
    covis[1, 0] = 5
    assert best_partners(covis, [0], np.array([1, 2]), 5, 0) == [1]


def test_best_partners_returns_python_ints():
    covis = np.full((3, 3), 30, np.uint16)
    assert all(type(v) is int for v in best_partners(covis, [0], np.array([1, 2]), 2, 20))


# ----------------------------------------------------------------------------------------------------------------
# draw_sets
# ----------------------------------------------------------------------------------------------------------------
def test_draw_sets_draws_one_old_targets_and_one_old_references_set(folder):
    sets = draw_sets(folder, "Stari Most", WINDOW, (), 101, 20)
    assert [s["name"] for s in sets] == ["537_model0/old_targets", "537_model0/old_references"]


def test_draw_sets_old_targets_set_has_three_modern_references_and_five_old_targets(folder):
    s = by_kind(draw_sets(folder, "Stari Most", WINDOW, (), 101, 20))["old_targets"]
    refs, targets = s["rows"][:3], s["rows"][3:]
    assert set(refs) <= set(range(6, 11)) and len(set(refs)) == 3
    assert set(targets) <= set(range(6)) and len(set(targets)) == 5
    assert s["direction"] == "inputs_after"


def test_draw_sets_old_references_set_has_three_old_references_and_five_modern_targets(folder):
    s = by_kind(draw_sets(folder, "Stari Most", WINDOW, (), 101, 20))["old_references"]
    refs, targets = s["rows"][:3], s["rows"][3:]
    assert set(refs) <= set(range(6)) and len(set(refs)) == 3
    assert sorted(targets) == list(range(6, 11))
    assert s["direction"] == "inputs_before"


def test_draw_sets_records_the_fields_the_benchmark_tools_read(folder):
    s = draw_sets(folder, "Stari Most", WINDOW, (), 7, 20)[0]
    dates = (OLD + MODERN)
    assert s["place"] == "Stari Most" and s["dataset"] == str(folder)
    assert s["n_ref"] == 3 and s["scored"] == [True] * 5
    assert s["dates"] == [dates[r] for r in s["rows"]]
    assert s["source"] == "make_iconic_sets.py seed 7, min_shared 20"
    assert all(type(r) is int for r in s["rows"])
    json.dumps(s)                                         # the set is JSON-serializable


def test_draw_sets_rounds_dates_to_three_decimals(tmp_path):
    folder = write_folder(tmp_path / "f", [d + 0.123456 for d in OLD] + MODERN)
    s = by_kind(draw_sets(folder, "X", WINDOW, (), 101, 20))["old_targets"]
    assert all(d == round(d, 3) for d in s["dates"])
    assert any(abs(d % 1 - 0.123) < 1e-9 for d in s["dates"])


def test_draw_sets_is_deterministic_for_a_seed(folder):
    assert draw_sets(folder, "X", WINDOW, (), 5, 20) == draw_sets(folder, "X", WINDOW, (), 5, 20)


def test_draw_sets_draws_one_old_targets_set_per_era_between_event_edges(tmp_path):
    old = [1920.0 + i for i in range(6)] + [1950.0 + i for i in range(6)]
    folder = write_folder(tmp_path / "160281_model0", old + MODERN)
    sets = by_kind(draw_sets(folder, "Hiroshima", WINDOW, (1945.6,), 101, 20))
    assert set(sets) == {"old_targets_era0", "old_targets_era1", "old_references"}
    before, after = sets["old_targets_era0"]["rows"][3:], sets["old_targets_era1"]["rows"][3:]
    assert all(old[r] < 1945.6 for r in before) and all(old[r] >= 1945.6 for r in after)


def test_draw_sets_never_reuses_a_target_across_sets_of_a_place(tmp_path):
    old = [1920.0 + i for i in range(6)] + [1950.0 + i for i in range(6)]
    folder = write_folder(tmp_path / "f", old + MODERN)
    sets = draw_sets(folder, "X", WINDOW, (1945.6,), 3, 20)
    targets = [t for s in sets if "old_targets" in s["name"] for t in s["rows"][3:]]
    assert len(targets) == len(set(targets)) == 10


def test_draw_sets_skips_old_targets_when_an_era_has_fewer_than_five_old_views(tmp_path):
    folder = write_folder(tmp_path / "f", OLD[:4] + MODERN)
    assert [s["name"] for s in draw_sets(folder, "X", WINDOW, (), 101, 20)] == ["f/old_references"]


def test_draw_sets_draws_nothing_without_enough_modern_views(tmp_path):
    folder = write_folder(tmp_path / "f", OLD + MODERN[:2])
    assert draw_sets(folder, "X", WINDOW, (), 101, 20) == []


def test_draw_sets_never_picks_an_unusable_view(tmp_path):
    usable = np.ones(13, bool)
    usable[[0, 7]] = False                               # one old, one modern view
    folder = write_folder(tmp_path / "f", OLD + [1945.0] + MODERN + [2010.0], usable=usable)
    for seed in range(5):
        for s in draw_sets(folder, "X", WINDOW, (), seed, 20):
            assert not {0, 7} & set(s["rows"])


def test_draw_sets_never_picks_a_modern_view_without_reliable_depth(tmp_path):
    depth = np.ones(12, bool)
    depth[6] = False
    folder = write_folder(tmp_path / "f", OLD + MODERN + [2010.0], depth=depth)
    for seed in range(5):
        for s in draw_sets(folder, "X", WINDOW, (), seed, 20):
            assert 6 not in s["rows"]


def test_draw_sets_uses_old_views_without_reliable_depth_as_targets_but_not_as_references(tmp_path):
    depth = np.ones(11, bool)
    depth[:6] = False                                    # no old view has depth
    folder = write_folder(tmp_path / "f", OLD + MODERN, depth=depth)
    assert [s["name"] for s in draw_sets(folder, "X", WINDOW, (), 101, 20)] == ["f/old_targets"]


def test_draw_sets_ignores_views_dated_outside_the_then_window(tmp_path):
    dates = [1790.0] + OLD[1:] + [1960.0, 1975.0] + MODERN
    folder = write_folder(tmp_path / "f", dates)
    for seed in range(5):
        for s in draw_sets(folder, "X", WINDOW, (), seed, 20):
            assert not {0, 6, 7} & set(s["rows"])


def test_draw_sets_never_targets_an_old_view_without_a_modern_partner(tmp_path):
    n = 12
    covis = np.full((n, n), 50, np.uint16)
    covis[0, 7:], covis[7:, 0] = 5, 5                     # view 0 shares too little with every modern view
    folder = write_folder(tmp_path / "f", OLD + [1955.0] + MODERN, covis=covis)
    for seed in range(5):
        s = by_kind(draw_sets(folder, "X", WINDOW, (), seed, 20))["old_targets"]
        assert 0 not in s["rows"]


def test_draw_sets_old_references_fall_back_to_the_best_covisible_old_views(tmp_path):
    n = 11
    covis = np.full((n, n), 50, np.uint16)
    covis[:6, :6] = 3                                     # the old views barely see each other
    folder = write_folder(tmp_path / "f", OLD + MODERN, covis=covis)
    s = by_kind(draw_sets(folder, "X", WINDOW, (), 101, 20))["old_references"]
    assert len(set(s["rows"][:3])) == 3 and set(s["rows"][:3]) <= set(range(6))


# ----------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------
def test_main_writes_every_places_sets_to_one_json_list(tmp_path, monkeypatch, capsys):
    root = tmp_path / "datasets_iconic"
    write_folder(root / "537_model0", OLD + MODERN)
    write_folder(root / "27953_model0", OLD[:4] + MODERN)
    monkeypatch.setattr(sets_module, "ROOT", root)
    monkeypatch.setattr(sets_module, "PLACES", {"537_model0": ("Stari Most", WINDOW, ()),
                                                "27953_model0": ("Coventry Cathedral", WINDOW, ())})
    out = tmp_path / "benchmark" / "iconic" / "sets.json"
    monkeypatch.setattr(sys, "argv", ["make_iconic_sets.py", "--out", str(out), "--seed", "3"])
    sets_module.main()
    sets = json.loads(out.read_text())
    assert [s["name"] for s in sets] == ["537_model0/old_targets", "537_model0/old_references",
                                         "27953_model0/old_references"]
    assert all(s["source"] == "make_iconic_sets.py seed 3, min_shared 20" for s in sets)
    assert capsys.readouterr().out.strip().endswith(f"3 sets, 15 targets -> {out}")


def test_main_requires_an_output_path(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["make_iconic_sets.py"])
    with pytest.raises(SystemExit):
        sets_module.main()


def test_places_table_lists_valid_windows_and_edges_inside_them():
    for name, window, edges in sets_module.PLACES.values():
        assert window[0] < window[1]
        assert all(window[0] < e < window[1] for e in edges)
