"""Unit tests for ``scripts/mvgen/fit_readout.py``: fitting look1's colour-blind state read-out on the training
views of its hold-out.

``tests/test_mvgen_eval_look.py`` checks one case of ``within_period``. Here:

* the helpers: ``photo`` (the 8-bit crop of a view), ``capture_days`` (the fold groups, robust at a day's
  start), ``seasons`` (spring and leaf-on from dates known to a month, NaN otherwise, the day-of-year bounds),
  ``out_of_fold`` (every photo gets a logit per repeat, no capture day on both sides of a fold, the AUC),
  ``within_period`` (its standard error and the cues it ignores), ``check`` and ``describe``, and the
  command line's defaults;
* ``main`` end to end on the tiny folder of ``tests/test_mvgen_trainer.py`` (rows 8-15 modern, 16-23 after the
  fire) with a changed-regions file and an evaluation-sets file written to ``tmp_path``. DINOv2 is replaced:
  ``readout_crop`` hands on each photo's mean colour (red = 10 x row, so the two periods separate) and
  ``encode`` passes it through as features; scikit-learn's probe is real. Covered: refusing to overwrite, an
  evaluation-sets or regions file made for another view table, which photos are selected, that the probe is
  fitted on the training views of the hold-out only, the mask the crops get, and the record it saves.

Runs in MVGenMaster's environment (OpenCV, scikit-learn), from its checkout::

    cd external/MVGenMaster && .venv/bin/python -m pytest -o addopts="" -q ../../tests/scripts/test_mvgen_fit_readout.py
"""
import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# The tiny folder of the trainer's tests (importing that module also lets ``src`` find MVGenMaster's modules).
from tests.test_mvgen_trainer import N, SIZE, folder  # noqa: E402, F401
from tests.helpers import load_script  # noqa: E402

from timemachine.mvgen.data import REGIONS_FILE, MVGenScene, write_region_file  # noqa: E402
from timemachine.mvgen.readout import MIN_REGION_SHARE, PROBE_C, load_probe  # noqa: E402

script = load_script("mvgen/fit_readout")

CELLS = 512 // 8                    # latent cells along a side of the 512 crops main() reads
NOT_USABLE, SMALL_REGION, EMPTY_MASK = 8, 16, 23        # modern / after-fire rows that are not selected
HELD = (9, 17, 2)                   # the evaluation sets' hold-out: a modern, an after-fire and an old view
SELECTED = [9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22]


# ----------------------------------------------------------------------------- the helpers
def views_with(**columns) -> SimpleNamespace:
    """A stand-in scene: only a view table with the given columns."""
    return SimpleNamespace(views=pd.DataFrame(columns))


def decimal_year(day: datetime.date) -> float:
    """The middle of ``day`` as a decimal year."""
    start, end = datetime.date(day.year, 1, 1), datetime.date(day.year + 1, 1, 1)
    return day.year + ((day - start).days + 0.5) / (end - start).days


def dated(*days: datetime.date, width: float = 1 / 365.25) -> SimpleNamespace:
    """A stand-in scene of photos taken on ``days``, each known to ``width`` years."""
    mid = np.array([decimal_year(day) for day in days])
    return views_with(date_lo=mid - width / 2, date_hi=mid + width / 2, date_mid=mid)


def test_photo_is_the_views_crop_in_eight_bits(folder):
    scene = MVGenScene(folder, resolution=SIZE)
    image = script.photo(scene, 7)
    assert image.dtype == np.uint8 and image.shape == (SIZE, SIZE, 3)
    assert np.all(image == np.array([70, 100, 200], dtype=np.uint8))       # the view's flat colour, exactly


def test_capture_days_groups_photos_of_one_day_together():
    day = 736_000.2 / 365.25                            # 0.2 of the way into day 736000 (the year 2015)
    scene = views_with(date_lo=[day, day + 0.3 / 365.25, day + 1 / 365.25])
    groups = script.capture_days(scene)
    assert groups.dtype == np.int64 and groups[0] == groups[1] != groups[2]


def test_capture_days_does_not_floor_a_day_start_into_the_day_before():
    days = np.arange(735_000, 735_400)
    assert np.array_equal(script.capture_days(views_with(date_lo=days / 365.25)), days)


def test_seasons_mark_spring_months_and_leaf_on_days():
    scene = dated(datetime.date(2015, 4, 20), datetime.date(2015, 1, 10), datetime.date(2015, 8, 1),
                  datetime.date(2015, 3, 1))
    spring, leaf = script.seasons(scene)
    assert spring.tolist() == [1.0, 0.0, 0.0, 1.0]
    assert leaf.tolist() == [1.0, 0.0, 1.0, 0.0]            # March 1st is day 60: before the leaves


def test_seasons_leaf_on_runs_from_day_105_to_day_310_inclusive():
    first = datetime.date(2015, 1, 1)
    days = [first + datetime.timedelta(days=d - 1) for d in (104, 105, 310, 311)]
    _, leaf = script.seasons(dated(*days))
    assert leaf.tolist() == [0.0, 1.0, 1.0, 0.0]


def test_seasons_count_days_of_a_leap_year():
    # 2016 is a leap year: 14 April is day 105 there (day 104 in 2015)
    _, leaf = script.seasons(dated(datetime.date(2016, 4, 14), datetime.date(2015, 4, 14)))
    assert leaf.tolist() == [1.0, 0.0]


def test_seasons_are_unknown_for_photos_not_dated_to_a_month():
    scene = dated(datetime.date(2015, 4, 20), datetime.date(2015, 4, 20), width=0.5)
    spring, leaf = script.seasons(scene)
    assert np.isnan(spring).all() and np.isnan(leaf).all()


def test_seasons_accept_a_date_known_to_exactly_the_month_precision():
    mid = decimal_year(datetime.date(2015, 4, 20))
    scene = views_with(date_lo=[mid - 0.04, mid - 0.05], date_hi=[mid + 0.04, mid + 0.05], date_mid=[mid, mid])
    spring, _ = script.seasons(scene)                       # widths 0.08 (known) and 0.10 (not)
    assert spring[0] == 1.0 and np.isnan(spring[1])


def separable(n_per_class: int = 10, seed: int = 0):
    """Features that tell the classes apart (first coordinate), labels, and one capture day per photo."""
    rng = np.random.default_rng(seed)
    after = np.array([False] * n_per_class + [True] * n_per_class)
    features = rng.normal(0, 0.1, (2 * n_per_class, 4)) + 1.0
    features[after, 0] += 3.0
    return features, after, np.arange(2 * n_per_class)


def test_out_of_fold_gives_every_photo_a_logit_in_every_repeat():
    features, after, groups = separable()
    logits, auc = script.out_of_fold(features, after, groups)
    assert logits.shape == (script.REPEATS, len(after)) and np.all(logits != 0)
    assert auc == pytest.approx(1.0)


def test_out_of_fold_never_tests_a_photo_on_a_probe_fitted_on_its_capture_day(monkeypatch):
    features, after, _ = separable()
    groups = np.repeat(np.arange(10), 2)                # photos 2k and 2k + 1 were taken on day k
    fitted = []
    real = script.fit_probe

    def recording(train_features, train_after):
        fitted.append([tuple(row) for row in train_features])
        return real(train_features, train_after)
    monkeypatch.setattr(script, "fit_probe", recording)
    script.out_of_fold(features, after, groups)
    assert len(fitted) == script.REPEATS * script.FOLDS
    day_of = {tuple(row): day for row, day in zip(features, groups)}
    for train in fitted:
        per_day = np.bincount([day_of[row] for row in train], minlength=10)
        assert set(per_day) <= {0, 2} and 0 in per_day       # a day is wholly in training or wholly tested


def test_out_of_fold_logits_rank_the_later_period_higher():
    features, after, groups = separable()
    logits, _ = script.out_of_fold(features, after, groups)
    assert logits[:, after].min() > logits[:, ~after].max()


def test_within_period_gives_the_standard_error_of_the_difference_and_the_counts():
    logit = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0, 1.0, 1.0, 3.0])
    cue = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=float)
    result = script.within_period(logit, np.ones(10, dtype=bool), cue)["after"]
    yes, no = logit[:5], logit[5:]
    assert result["difference"] == pytest.approx(3.0 - 1.0)
    assert result["se"] == pytest.approx(np.sqrt(yes.var(ddof=1) / 5 + no.var(ddof=1) / 5))
    assert result["n"] == [5, 5]


def test_within_period_leaves_out_photos_whose_cue_is_unknown():
    logit = np.concatenate([np.arange(10.0), [100.0, -100.0]])
    cue = np.array([1] * 5 + [0] * 5 + [np.nan, np.nan])
    result = script.within_period(logit, np.zeros(12, dtype=bool), cue)
    assert result["modern"]["n"] == [5, 5] and result["modern"]["difference"] == pytest.approx(-5.0)
    assert result["after"] is None                           # no photo of that period


def test_check_summarises_the_out_of_fold_logits_per_period():
    features, after, groups = separable()
    cue = np.full(len(after), np.nan)
    result = script.check(features, after, groups, cue, cue)
    assert result["photos"] == 20 and result["after_share"] == pytest.approx(0.5)
    assert result["auc_by_day"] == pytest.approx(1.0) and result["logit_gap"] > 0 and result["sd_within"] > 0
    assert result["spring_minus_other"] == {"modern": None, "after": None}
    assert result["leaf_on_minus_off"] == {"modern": None, "after": None}


def test_describe_writes_the_check_on_three_lines_with_unmeasured_cues_as_na():
    result = {"photos": 20, "after_share": 0.25, "auc_by_day": 0.99876, "logit_gap": 3.456, "sd_within": 0.5,
              "spring_minus_other": {"modern": None, "after": {"difference": -0.9, "se": 0.21, "n": [6, 9]}},
              "leaf_on_minus_off": {"modern": None, "after": None}}
    text = script.describe("training photos", result)
    lines = text.splitlines()
    assert lines[0] == ("training photos: 20 photos (25% after the fire); AUC, folds by day 0.9988; logit gap 3.46, "
                        "sd inside a period 0.50")
    assert lines[1] == "   spring minus other: modern n/a; after -0.90 +- 0.21 (6/9)"
    assert lines[2] == "   leaf-on minus leaf-off: modern n/a; after n/a"


def test_parse_args_defaults_to_notre_dame_and_look1s_sets_without_overwriting():
    args = script.parse_args([])
    assert args.eval_sets == script.DEFAULT_SETS and args.dataset == script.DEFAULT_DATASET
    assert args.out is None and not args.overwrite


def test_parse_args_reads_paths_and_the_overwrite_flag(tmp_path):
    args = script.parse_args(["--eval-sets", str(tmp_path / "s.json"), "--dataset", str(tmp_path), "--out",
                              str(tmp_path / "p.npz"), "--overwrite"])
    assert (args.eval_sets, args.dataset, args.out, args.overwrite) == (tmp_path / "s.json", tmp_path,
                                                                         tmp_path / "p.npz", True)


# ----------------------------------------------------------------------------- main, DINOv2 replaced
def write_regions_512(folder: Path, keys=None) -> None:
    """A regions file for 512 crops: the top-left quarter of every modern and after-fire view, except a region
    of one cell (below the minimum share) for ``SMALL_REGION`` and a share without a stored mask for
    ``EMPTY_MASK``; old views none."""
    cells = np.zeros((N, CELLS, CELLS), dtype=np.uint8)
    cells[8:, :CELLS // 2, :CELLS // 2] = 64
    cells[SMALL_REGION] = 0
    cells[SMALL_REGION, 0, 0] = 64
    cells[EMPTY_MASK] = 0
    share = cells.reshape(N, -1).mean(axis=1) / 64
    share[EMPTY_MASK] = 0.25
    keys = pd.read_parquet(folder / "views.parquet")["file_key"].tolist() if keys is None else keys
    write_region_file(folder, cells, keys, share, resolution=512, min_share=0.02, edge=2019.2877, config={})


def write_sets(path: Path, keys: list[str], rows=HELD) -> Path:
    path.write_text(json.dumps({"holdout": {"rows": list(rows), "file_keys": [keys[r] for r in rows], "seed": 7}}))
    return path


@pytest.fixture
def readout_folder(folder) -> Path:
    """The tiny folder with one modern view not usable, a regions file for 512 crops and look1-style eval sets."""
    views = pd.read_parquet(folder / "views.parquet")
    views.loc[NOT_USABLE, "usable"] = False
    views.to_parquet(folder / "views.parquet", index=False)
    write_regions_512(folder)
    write_sets(folder / "sets.json", views["file_key"].tolist())
    return folder


@pytest.fixture
def encoder(tmp_path, monkeypatch) -> dict:
    """DINOv2 replaced: crops are the photos' mean colours and the features are the crops. Records the regions."""
    seen = {"regions": [], "threads": []}
    snapshot = tmp_path / "hub" / "snapshots" / "0123abcd"
    monkeypatch.setattr(script, "dinov2_folder", lambda: snapshot)
    monkeypatch.setattr(script.DinoV2, "from_folder", classmethod(lambda cls, path: seen.setdefault("folder", path)))

    def crop(image, region):
        seen["regions"].append(region)
        return image.reshape(-1, 3).mean(0)
    monkeypatch.setattr(script, "readout_crop", crop)
    monkeypatch.setattr(script, "encode", lambda model, crops: np.asarray(crops, dtype=np.float32))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: seen["threads"].append(n))
    return seen


def run_main(folder: Path, *extra: str) -> tuple:
    script.main(["--dataset", str(folder), "--eval-sets", str(folder / "sets.json"), *extra])
    return load_probe(folder / script.READOUT_FILE)


def test_main_refuses_to_overwrite_a_probe_before_opening_the_dataset(tmp_path):
    out = tmp_path / "probe.npz"
    out.write_bytes(b"old")
    with pytest.raises(SystemExit, match="exists: give --overwrite"):
        script.main(["--dataset", str(tmp_path / "missing"), "--out", str(out)])
    assert out.read_bytes() == b"old"


def test_main_refuses_eval_sets_made_for_another_view_table(readout_folder, encoder):
    keys = pd.read_parquet(readout_folder / "views.parquet")["file_key"].tolist()
    write_sets(readout_folder / "sets.json", keys[::-1])
    with pytest.raises(SystemExit, match="made for another view table than"):
        run_main(readout_folder)
    assert "folder" not in encoder                          # refused before the encoder is loaded


def test_main_refuses_a_regions_file_made_for_another_view_table(readout_folder, encoder):
    keys = pd.read_parquet(readout_folder / "views.parquet")["file_key"].tolist()
    write_regions_512(readout_folder, keys=keys[::-1])
    with pytest.raises(SystemExit, match=f"{REGIONS_FILE} was made for another view table"):
        run_main(readout_folder)


def test_main_selects_usable_modern_and_after_fire_photos_with_a_stored_region_of_three_percent(readout_folder,
                                                                                               encoder):
    _, record = run_main(readout_folder)
    selected = sorted(record["fitted_rows"] + [9, 17])
    assert selected == SELECTED
    assert record["check_all_photos"]["photos"] == len(SELECTED)


def test_main_fits_the_probe_on_the_training_views_of_the_hold_out_only(readout_folder, encoder):
    _, record = run_main(readout_folder)
    keys = pd.read_parquet(readout_folder / "views.parquet")["file_key"].tolist()
    assert record["fitted_rows"] == [r for r in SELECTED if r not in HELD]
    assert record["fitted_on"] == [keys[r] for r in record["fitted_rows"]]
    assert record["check_training_photos"]["photos"] == len(SELECTED) - 2


def test_main_scores_the_probe_on_the_held_out_photos_it_never_saw(readout_folder, encoder):
    _, record = run_main(readout_folder)
    unseen = record["heldout_photos"]
    assert (unseen["photos"], unseen["after"]) == (2, 1)
    assert unseen["auc"] == 1.0 and unseen["logit_after"] > unseen["logit_modern"]


def test_main_saves_a_probe_that_reads_the_after_fire_colours_as_after(readout_folder, encoder):
    probe, _ = run_main(readout_folder)
    modern, after = np.array([[120.0, 100, 200]]), np.array([[200.0, 100, 200]])
    assert probe.logit(after)[0] > 0 > probe.logit(modern)[0]


def test_main_gives_the_crops_the_stored_mask_at_the_photos_size(readout_folder, encoder):
    run_main(readout_folder)
    assert len(encoder["regions"]) == len(SELECTED)
    expected = np.zeros((512, 512), dtype=bool)
    expected[:256, :256] = True                             # the top-left quarter of 64 x 64 cells, 8 px each
    assert all(np.array_equal(region, expected) for region in encoder["regions"])


def test_main_records_how_and_on_what_the_probe_was_made(readout_folder, encoder):
    _, record = run_main(readout_folder)
    assert record["dataset"] == str(readout_folder) and record["eval_sets"] == str(readout_folder / "sets.json")
    assert (record["holdout_seed"], record["encoder_snapshot"]) == (7, "0123abcd")
    assert (record["probe_c"], record["min_region_share"]) == (PROBE_C, MIN_REGION_SHARE)
    assert record["made_on"] == datetime.date.today().isoformat()
    assert encoder["folder"].name == "0123abcd" and encoder["threads"] == [4]


def test_main_writes_the_probe_where_it_is_told(readout_folder, encoder, tmp_path):
    out = tmp_path / "elsewhere.npz"
    script.main(["--dataset", str(readout_folder), "--eval-sets", str(readout_folder / "sets.json"), "--out", str(out)])
    assert out.exists() and not (readout_folder / script.READOUT_FILE).exists()


def test_main_replaces_an_existing_probe_with_overwrite(readout_folder, encoder):
    (readout_folder / script.READOUT_FILE).write_bytes(b"old")
    _, record = run_main(readout_folder, "--overwrite")
    assert record["fitted_rows"]


def test_main_prints_the_three_checks(readout_folder, encoder, capsys):
    run_main(readout_folder)
    printed = capsys.readouterr().out
    assert f"{len(SELECTED)} photos with a region of 3% of the frame or more (6 after the fire); 2 of them held out" \
        in printed
    assert "all photos (the study's check):" in printed and "training photos of the hold-out:" in printed
    assert "on the 2 held-out photos it never saw: AUC 1.0000" in printed
