"""Tests for reading, measuring and forking a run's date module (``timemachine.mvgen.date_arms``).

These run anywhere: the module touches checkpoints and the date MLP, neither of which needs MVGenMaster,
so a fork can be checked before a GPU job is queued behind it. The checkpoints here are built by hand
(:func:`fake_checkpoint`) in the shape ``timemachine.mvgen.model.save_checkpoint`` writes, and
``tests/test_mvgen_date_encoding.py`` checks that shape against the real thing in MVGenMaster's
environment.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from timemachine.conditioning.era_encoding import DateFeatureEmbedding
from timemachine.mvgen import date_arms as arms

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mvgen" / "date_encoding_report.py"
FORK_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mvgen" / "fork_date_arm.py"
OUT_DIM = 32


def trained_embedding(encoding: str = "fourier", out_dim: int = OUT_DIM, seed: int = 0,
                      **settings) -> DateFeatureEmbedding:
    """A date module whose last layer is not zero: what a run's weights look like after training."""
    torch.manual_seed(seed)
    module = arms.ArmSettings(encoding=encoding, hidden_dim=16, **settings).build(out_dim)
    with torch.no_grad():
        torch.nn.init.normal_(module.mlp[-1].weight, std=0.3)
        torch.nn.init.normal_(module.mlp[-1].bias, std=0.1)
    return module


def fake_checkpoint(encoding: str = "fourier", look: bool = True, raw: bool = True, step: int = 360_000,
                    out_dim: int = OUT_DIM, **settings) -> dict:
    """A checkpoint in the shape ``save_checkpoint`` writes, with a trained date module."""
    module = trained_embedding(encoding, out_dim, **settings)
    date = {f"{arms.EMBEDDING_PREFIX}{key}": value for key, value in module.state_dict().items()}
    groups = {"date": date, "lora": {"block.lora_down.weight": torch.ones(4, 8)}}
    if look:
        groups["look"] = {"mlp.0.weight": torch.ones(16, 24)}
    checkpoint = {
        "finetune_config": {"date": True, "date_freqs": 8, "date_hidden": 16, "lora_rank": 32, "look": look,
                            **arms.ArmSettings(encoding=encoding, hidden_dim=16, **settings).as_finetune_fields()},
        "step": step, "trainable": groups, "train_config": {"dataset": "scenes_ms1"}, "weights": "ema"}
    if look:
        checkpoint["look_stats"] = {"mean": [0.0] * 24}
    if raw:
        checkpoint["raw_trainable"] = {name: dict(group) for name, group in groups.items()}
    return checkpoint


# ----------------------------------------------------------------------------
# settings, read from and written to a checkpoint
# ----------------------------------------------------------------------------
def test_a_config_saved_before_the_arms_existed_reads_as_the_fourier_encoding():
    # every checkpoint of ms1 and ms2 has no date_encoding field at all
    settings = arms.ArmSettings.from_finetune_config({"date": True, "date_freqs": 8, "date_hidden": 512})
    assert settings.encoding == "fourier" and settings.n_freqs == 8 and settings.hidden_dim == 512


def test_the_settings_survive_a_round_trip_through_a_finetune_config():
    settings = arms.ArmSettings(encoding="knots", knot_spacing=5.0, knot_first=1850.0, knot_last=2030.0,
                                knot_basis="ramp", hidden_dim=256)
    assert arms.ArmSettings.from_finetune_config(settings.as_finetune_fields()) == settings


def test_an_unknown_encoding_is_refused_at_the_settings():
    with pytest.raises(ValueError, match="encoding must be one of"):
        arms.ArmSettings(encoding="era-tokens")


def test_the_settings_build_the_module_they_describe():
    settings = arms.ArmSettings(encoding="knots", knot_spacing=10.0)
    module = settings.build(OUT_DIM)
    assert module.feature_dim == 20 and module.out_dim == OUT_DIM
    assert settings.knots() is not None and arms.ArmSettings().knots() is None


# ----------------------------------------------------------------------------
# reading a checkpoint's date module
# ----------------------------------------------------------------------------
def test_a_checkpoints_date_module_is_rebuilt_with_its_own_weights():
    source = trained_embedding()
    checkpoint = fake_checkpoint()
    checkpoint["trainable"]["date"] = {f"{arms.EMBEDDING_PREFIX}{k}": v for k, v in source.state_dict().items()}
    rebuilt = arms.embedding_from_checkpoint(checkpoint)
    years = torch.tensor([1850.0, 1900.0, 2019.3])
    valid = torch.ones(3, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(rebuilt(years, valid).float(), source(years, valid))


def test_the_raw_weights_are_read_only_when_the_checkpoint_holds_them():
    assert arms.embedding_from_checkpoint(fake_checkpoint(raw=True), "raw_trainable") is not None
    with pytest.raises(KeyError, match="latest.pt"):
        arms.embedding_from_checkpoint(fake_checkpoint(raw=False), "raw_trainable")


def test_a_run_without_a_date_module_is_named_as_such():
    checkpoint = fake_checkpoint()
    checkpoint["trainable"]["date"] = {}
    with pytest.raises(ValueError, match="run without a date"):
        arms.embedding_from_checkpoint(checkpoint)


def test_only_the_embeddings_own_entries_are_read_and_the_looks_are_left_alone():
    checkpoint = fake_checkpoint()
    checkpoint["trainable"]["date"]["look.mlp.0.weight"] = torch.ones(3, 3)
    state = arms.embedding_state(checkpoint)
    assert all(not key.startswith("look.") for key in state)
    assert arms.embedding_from_checkpoint(checkpoint) is not None


def test_weights_that_do_not_match_the_recorded_settings_are_refused_rather_than_reshaped():
    checkpoint = fake_checkpoint(encoding="fourier")
    checkpoint["finetune_config"]["date_encoding"] = "knots"      # the weights are still the Fourier ones
    with pytest.raises(ValueError, match="does not describe its own weights"):
        arms.embedding_from_checkpoint(checkpoint)


def test_an_unknown_weight_group_is_refused():
    with pytest.raises(ValueError, match='must be "trainable"'):
        arms.embedding_state(fake_checkpoint(), "ema")


# ----------------------------------------------------------------------------
# the measurements: the encoding alone
# ----------------------------------------------------------------------------
def test_the_fourier_encoding_reports_the_jitter_the_renders_showed():
    # ms1: a 2-year move changes a render about half as much as a 10-year move. The encoding is most of
    # the way there before any weights: 0.79.
    report = arms.encoding_report(arms.ArmSettings())
    assert report["jitter_ratio"] > 0.7
    assert report["features"] == 17


@pytest.mark.parametrize("basis", ["hat", "ramp"])
def test_the_knot_encoding_reports_much_less_jitter(basis):
    report = arms.encoding_report(arms.ArmSettings(encoding="knots", knot_basis=basis))
    assert report["jitter_ratio"] < 0.3


def test_the_fourier_encoding_reports_its_two_hundred_year_aliases():
    cosines = arms.encoding_report(arms.ArmSettings())["cosines"]
    assert cosines["2200_vs_2000"] > 0.85
    assert cosines["2030_vs_1830"] > 0.75


def test_the_knot_encoding_reports_no_aliases_at_all():
    report = arms.encoding_report(arms.ArmSettings(encoding="knots"))
    assert report["max_cosine_far_apart"] == pytest.approx(0.0)
    assert report["cosines"]["2200_vs_2000"] == pytest.approx(0.0)


def test_the_ramp_basis_orders_every_triple_of_years_and_the_tent_basis_does_not():
    # The tent basis is local by design: beyond one knot spacing two dates share no feature, so their
    # distance saturates and carries no order. The ramp basis is ordered by construction.
    ramp = arms.encoding_report(arms.ArmSettings(encoding="knots", knot_basis="ramp"))
    tent = arms.encoding_report(arms.ArmSettings(encoding="knots", knot_basis="hat"))
    assert ramp["order_score"] == pytest.approx(1.0)
    assert tent["order_score"] < 0.8


def test_no_encoding_singles_out_notre_dames_fire():
    for settings in (arms.ArmSettings(), arms.ArmSettings(encoding="knots")):
        leak = arms.encoding_report(settings)["leak"]
        assert leak["fire_over_control"] == pytest.approx(1.0, rel=1e-6)


def test_averaging_over_a_wide_interval_moves_the_features_and_a_zero_width_one_does_not():
    for settings in (arms.ArmSettings(), arms.ArmSettings(encoding="knots")):
        interval = arms.encoding_report(settings)["interval"]
        assert interval["width_0y"] == pytest.approx(0.0)
        assert interval["width_1y"] < interval["width_10y"] < interval["width_50y"]


def test_the_ramp_basis_is_nearly_six_dimensional_and_the_fourier_features_are_not():
    # ms1's learned embedding had 6 principal components holding 85% of its variation; the encodings
    # differ in how much structure they hand the MLP to begin with.
    ramp = arms.encoding_report(arms.ArmSettings(encoding="knots", knot_basis="ramp"))
    fourier = arms.encoding_report(arms.ArmSettings())
    assert ramp["variance"]["variance_share"] > 0.9
    assert fourier["variance"]["variance_share"] < 0.6


def test_a_gap_that_is_not_on_the_grid_is_refused_rather_than_rounded():
    years = arms.report_years(1900.0, 1910.0, 1.0)
    rows = torch.randn(len(years), 4).double()
    with pytest.raises(ValueError, match="not on this grid"):
        arms._move(rows, years, 0.5)


# ----------------------------------------------------------------------------
# the measurements: a trained embedding
# ----------------------------------------------------------------------------
def test_a_trained_embedding_reports_its_size_and_its_ratios():
    report = arms.embedding_report(trained_embedding())
    assert report["embedding_rms"] > 0 and report["embedding_norm"] > 0
    assert 0 <= report["order_score"] <= 1
    assert report["settings"]["encoding"] == "fourier"
    assert set(report["cosines"]) == {name for name, _, _ in arms.NAMED_PAIRS}


def test_an_untrained_embedding_reports_a_flat_profile():
    # a zero-output module: every year the same vector, so nothing moves and nothing can leak
    report = arms.embedding_report(arms.ArmSettings(hidden_dim=16).build(OUT_DIM))
    assert report["embedding_rms"] == pytest.approx(0.0)
    assert report["move_2_years"] == pytest.approx(0.0) and report["move_10_years"] == pytest.approx(0.0)


def test_the_unknown_date_gets_its_own_vector_in_the_report():
    report = arms.embedding_report(trained_embedding())
    assert report["unknown_norm"] > 0


def test_a_trained_knot_embedding_cannot_jitter_by_the_year():
    # the point of arm C, after the MLP and not only in the features
    report = arms.embedding_report(trained_embedding("knots", knot_spacing=10.0))
    assert report["jitter_ratio"] < 0.35
    assert arms.embedding_report(trained_embedding("fourier"))["jitter_ratio"] > 0.5


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_trained_knot_embedding_does_not_single_out_the_fire_half_year_and_fourier_does(seed):
    # The leak, reproduced from the encoding alone. Every half-year inside a decade moves the knot
    # features by the same amount, so only the MLP's own curvature can tell them apart: the ratio comes
    # out within a few per cent of 1 whatever the weights. With the Fourier octaves the features
    # themselves move further across April 2019 than across the same half-year at 2017, and the ratio is
    # 1.3 to 1.8 before anything has been trained - which is the leak measured at places that have
    # nothing to do with the fire (docs/findings.md, 2026-11-30).
    knots = arms.embedding_report(trained_embedding("knots", seed=seed))["leak"]["fire_over_control"]
    fourier = arms.embedding_report(trained_embedding("fourier", seed=seed))["leak"]["fire_over_control"]
    assert knots == pytest.approx(1.0, rel=0.05)
    assert fourier > 1.2


def test_the_report_does_not_change_the_embeddings_weights_or_leave_a_gradient():
    module = trained_embedding()
    before = {name: weight.clone() for name, weight in module.state_dict().items()}
    arms.embedding_report(module)
    assert all(torch.equal(before[name], weight) for name, weight in module.state_dict().items())
    assert all(parameter.grad is None for parameter in module.parameters())


def test_the_report_is_the_same_twice():
    module = trained_embedding()
    assert json.dumps(arms.embedding_report(module)) == json.dumps(arms.embedding_report(module))


# ----------------------------------------------------------------------------
# forking a run into an arm
# ----------------------------------------------------------------------------
def test_a_fork_keeps_the_lora_and_the_appearance_weights_and_renews_the_date_module():
    source = fake_checkpoint()
    fork, record = arms.fork_for_arm(source, arms.ArmSettings(encoding="knots", hidden_dim=16))
    assert record["carried"] == ["look", "lora"]
    for group in ("trainable", "raw_trainable"):
        assert torch.equal(fork[group]["lora"]["block.lora_down.weight"],
                           source[group]["lora"]["block.lora_down.weight"])
        assert torch.equal(fork[group]["look"]["mlp.0.weight"], source[group]["look"]["mlp.0.weight"])
        assert fork[group]["date"][f"{arms.EMBEDDING_PREFIX}unknown"].numel() == 20
    assert record["features_before"] == 17 and record["features_after"] == 20


def test_a_forked_arm_equals_the_checkpoint_it_forks_at_its_first_step():
    fork, _ = arms.fork_for_arm(fake_checkpoint(), arms.ArmSettings(encoding="knots", hidden_dim=16))
    assert arms.check_fork(fork) == {"loads": True, "zero_at_start": True, "features": 20,
                                     "settings": arms.embedding_from_checkpoint(fork).settings()}


def test_a_fork_records_the_settings_in_the_finetune_config_so_init_from_accepts_it():
    fork, _ = arms.fork_for_arm(fake_checkpoint(), arms.ArmSettings(encoding="knots", hidden_dim=16,
                                                                    knot_basis="ramp"))
    config = fork["finetune_config"]
    assert config["date_encoding"] == "knots" and config["date_knot_basis"] == "ramp"
    assert config["lora_rank"] == 32 and config["look"] is True        # everything else untouched
    assert arms.ArmSettings.from_finetune_config(config).encoding == "knots"


def test_a_fork_keeps_the_appearance_statistics_and_the_step_and_the_dataset_record():
    source = fake_checkpoint(step=360_000)
    fork, record = arms.fork_for_arm(source, arms.ArmSettings(encoding="knots", hidden_dim=16))
    assert fork["look_stats"] == source["look_stats"]
    assert fork["step"] == 360_000 and record["source_step"] == 360_000
    assert fork["train_config"] == source["train_config"]


def test_a_fork_of_a_checkpoint_without_raw_weights_forks_the_group_it_has():
    fork, record = arms.fork_for_arm(fake_checkpoint(raw=False), arms.ArmSettings(encoding="knots",
                                                                                  hidden_dim=16))
    assert record["kept_weight_groups"] == ["trainable"] and "raw_trainable" not in fork


def test_a_fork_of_a_run_without_an_appearance_code_carries_only_the_lora():
    fork, record = arms.fork_for_arm(fake_checkpoint(look=False), arms.ArmSettings(encoding="knots",
                                                                                   hidden_dim=16))
    assert record["carried"] == ["lora"] and "look" not in fork["trainable"]


def test_forking_to_the_settings_a_run_already_has_is_refused():
    with pytest.raises(ValueError, match="already has these settings"):
        arms.fork_for_arm(fake_checkpoint(), arms.ArmSettings(hidden_dim=16))


def test_a_fork_is_reproducible_from_its_seed_and_differs_between_seeds():
    source = fake_checkpoint()
    settings = arms.ArmSettings(encoding="knots", hidden_dim=16)
    first, _ = arms.fork_for_arm(source, settings, seed=7)
    again, _ = arms.fork_for_arm(source, settings, seed=7)
    other, _ = arms.fork_for_arm(source, settings, seed=8)
    key = f"{arms.EMBEDDING_PREFIX}mlp.0.weight"
    assert torch.equal(first["trainable"]["date"][key], again["trainable"]["date"][key])
    assert not torch.equal(first["trainable"]["date"][key], other["trainable"]["date"][key])


def test_a_fork_does_not_share_tensors_with_the_checkpoint_it_came_from():
    source = fake_checkpoint()
    fork, _ = arms.fork_for_arm(source, arms.ArmSettings(encoding="knots", hidden_dim=16))
    fork["trainable"]["date"][f"{arms.EMBEDDING_PREFIX}unknown"].add_(1.0)
    assert arms.embedding_state(source)["unknown"].abs().max() < 1.0


def test_a_checkpoint_missing_its_weights_or_its_config_cannot_be_forked():
    for missing in ("finetune_config", "trainable"):
        source = fake_checkpoint()
        del source[missing]
        with pytest.raises(ValueError, match="needs its finetune_config"):
            arms.fork_for_arm(source, arms.ArmSettings(encoding="knots", hidden_dim=16))


def test_check_fork_catches_a_date_module_that_does_not_start_at_zero():
    fork, _ = arms.fork_for_arm(fake_checkpoint(), arms.ArmSettings(encoding="knots", hidden_dim=16))
    fork["trainable"]["date"][f"{arms.EMBEDDING_PREFIX}mlp.2.bias"] += 0.5
    with pytest.raises(ValueError, match="does not start at zero"):
        arms.check_fork(fork)


# ----------------------------------------------------------------------------
# the two scripts, run as a run would run them
# ----------------------------------------------------------------------------
def run(script: Path, *argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *argv], capture_output=True, text=True,
                          cwd=str(script.resolve().parents[2]))


def test_the_report_script_measures_an_encoding_without_a_checkpoint(tmp_path):
    out = tmp_path / "report.json"
    done = run(SCRIPT, "--encoding", "knots", "--out", str(out))
    assert done.returncode == 0, done.stderr
    assert "jitter" in done.stdout.lower()
    report = json.loads(out.read_text())
    # one row per basis, since the two bases are a choice the report is meant to inform
    assert set(report["encodings"]) == {"knots/hat", "knots/ramp"}
    assert all(row["jitter_ratio"] < 0.3 for row in report["encodings"].values())


def test_the_report_script_compares_both_encodings_by_default(tmp_path):
    out = tmp_path / "report.json"
    done = run(SCRIPT, "--out", str(out))
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text())
    assert set(report["encodings"]) == {"fourier", "knots/hat", "knots/ramp"}


def test_the_report_script_reads_a_checkpoint(tmp_path):
    path = tmp_path / "step_360000.pt"
    torch.save(fake_checkpoint(), path)
    out = tmp_path / "report.json"
    done = run(SCRIPT, "--checkpoint", str(path), "--out", str(out))
    assert done.returncode == 0, done.stderr
    report = json.loads(out.read_text())
    assert str(path) in report["checkpoints"]
    assert report["checkpoints"][str(path)]["embedding_rms"] > 0


def test_the_report_script_says_what_is_wrong_with_a_checkpoint_it_cannot_read(tmp_path):
    path = tmp_path / "broken.pt"
    checkpoint = fake_checkpoint()
    checkpoint["trainable"]["date"] = {}
    torch.save(checkpoint, path)
    done = run(SCRIPT, "--checkpoint", str(path))
    assert done.returncode != 0
    assert "run without a date" in done.stderr + done.stdout


def test_the_fork_script_writes_a_fork_that_loads(tmp_path):
    source = tmp_path / "latest.pt"
    torch.save(fake_checkpoint(), source)
    out = tmp_path / "arm_c" / "init.pt"
    done = run(FORK_SCRIPT, "--checkpoint", str(source), "--out", str(out), "--date-encoding", "knots",
               "--date-hidden", "16")
    assert done.returncode == 0, done.stderr
    assert out.is_file()
    written = arms.load_checkpoint(out)
    assert arms.check_fork(written)["features"] == 20
    assert "fourier -> knots" in done.stdout or "knots" in done.stdout


def test_the_fork_script_refuses_to_overwrite_without_being_told_to(tmp_path):
    source = tmp_path / "latest.pt"
    torch.save(fake_checkpoint(), source)
    out = tmp_path / "init.pt"
    out.write_bytes(b"not a checkpoint")
    done = run(FORK_SCRIPT, "--checkpoint", str(source), "--out", str(out), "--date-encoding", "knots",
               "--date-hidden", "16")
    assert done.returncode != 0 and "exists" in done.stderr + done.stdout
    assert out.read_bytes() == b"not a checkpoint"
    done = run(FORK_SCRIPT, "--checkpoint", str(source), "--out", str(out), "--date-encoding", "knots",
               "--date-hidden", "16", "--force")
    assert done.returncode == 0, done.stderr
    assert arms.check_fork(arms.load_checkpoint(out))["loads"]


def test_the_fork_script_reports_the_arms_settings_as_json(tmp_path):
    source = tmp_path / "latest.pt"
    torch.save(fake_checkpoint(), source)
    out = tmp_path / "init.pt"
    record = tmp_path / "fork.json"
    done = run(FORK_SCRIPT, "--checkpoint", str(source), "--out", str(out), "--date-encoding", "knots",
               "--date-knot-basis", "ramp", "--date-hidden", "16", "--record", str(record))
    assert done.returncode == 0, done.stderr
    written = json.loads(record.read_text())
    assert written["date_after"]["date_knot_basis"] == "ramp"
    assert written["features_after"] == 19
