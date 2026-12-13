"""Unit tests for ``scripts/mvgen/check_step.py``: the GPU guard of the released model's loss.

``tests/test_mvgen_trainer.py::test_check_step_records_or_compares`` runs ``main`` through the real step on the
tiny stand-in model (``--record``, a mismatch, a pass). What is left, and is here:

* ``exported_sample``: an exported view set (``sample.json``, ``view_j.png``, ``sparse_j.npy``, written to
  ``tmp_path``) becomes a training sample: it refuses a set whose inputs do not come first, gives the references
  Depth-Pro depth scaled to their COLMAP points and the targets none, applies MVGenMaster's longest-side rule to
  cameras and depth, and hands back the keys ``build_inputs`` reads. Depth-Pro is the stand-in of the tests of
  ``nvs_test.py``, which returns a known depth map (no weights are loaded);
* ``main`` with every heavy part replaced by a recorder: one loss per recorded timestep, each with its own seeded
  noise, the fp32 loss settings of the recording (no dropout, domain label 0), the VAE's posterior mode, the
  ``--tolerance`` threshold on either side, and the per-timestep lines it prints.

Runs in MVGenMaster's environment, from its checkout::

    cd external/MVGenMaster && .venv/bin/python -m pytest -o addopts="" -q ../../tests/scripts/test_mvgen_check_step.py
"""
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# Importing the trainer's tests first lets the ``src`` package find MVGenMaster's modules (the scripts import them).
import tests.test_mvgen_trainer  # noqa: E402, F401
from tests.helpers import load_script  # noqa: E402
# The exported-set writer and the Depth-Pro stand-in belong to the tests of nvs_test.py, whose load_sample reads it.
from tests.scripts.test_mvgen_nvs_test import MONO, SIDE, THREE_IN_TWO_OUT, FakeDepthPro, write_exported  # noqa: E402

script = load_script("mvgen/check_step")


@pytest.fixture
def depth_pro(monkeypatch) -> dict:
    """Replace Depth-Pro's loader in the script; the returned dict records the device and the model."""
    made = {}

    def create(device):
        made["device"], made["model"] = device, FakeDepthPro()
        return made["model"], lambda rgb: rgb          # the transform hands the uint8 picture on
    monkeypatch.setattr(script, "create_model_and_transforms", create)
    return made


# ----------------------------------------------------------------------------- exported_sample
def test_exported_sample_refuses_a_set_whose_inputs_do_not_come_first(tmp_path, depth_pro):
    folder = write_exported(tmp_path / "set", [True, False, True], [(0, 0, 0), (1, 0, 0), (2, 0, 0)])
    with pytest.raises(ValueError, match="input views must come first"):
        script.exported_sample(folder, 5.0, "cpu")
    assert depth_pro == {}                              # refused before Depth-Pro is loaded


def test_exported_sample_gives_the_references_depth_scaled_to_their_colmap_points(tmp_path, depth_pro):
    # ratios 4/2, 6/2, 6/2, 8/2, 100/2: the median, 3, scales the monocular depth (the outlier does not count)
    folder = write_exported(tmp_path / "set", *THREE_IN_TWO_OUT, sparse_depth=(4.0, 6.0, 6.0, 8.0, 100.0))
    sample = script.exported_sample(folder, 5.0, "cpu")
    assert sample["depth"].shape == (5, 1, SIDE, SIDE)
    torch.testing.assert_close(sample["depth"][:3], torch.full((3, 1, SIDE, SIDE), 3 * MONO))


def test_exported_sample_leaves_the_targets_without_depth(tmp_path, depth_pro):
    folder = write_exported(tmp_path / "set", *THREE_IN_TWO_OUT)
    sample = script.exported_sample(folder, 5.0, "cpu")
    assert not sample["depth"][3:].any()
    assert len(depth_pro["model"].focals) == 3                  # Depth-Pro runs on the references only


def test_exported_sample_gives_depth_pro_each_references_focal_length(tmp_path, depth_pro):
    folder = write_exported(tmp_path / "set", *THREE_IN_TWO_OUT)
    script.exported_sample(folder, 5.0, "cpu")
    assert depth_pro["model"].focals == [10.0, 11.0, 12.0]
    assert depth_pro["model"].evaluated and depth_pro["device"] == torch.device("cpu")


def test_exported_sample_keeps_cameras_within_the_longest_side_as_they_are(tmp_path, depth_pro):
    folder = write_exported(tmp_path / "set", *THREE_IN_TWO_OUT)
    sample = script.exported_sample(folder, 5.0, "cpu")                 # cameras span 2 < 5
    centres = torch.linalg.inv(sample["w2c"])[:, 0, 3]
    torch.testing.assert_close(centres, torch.tensor([0.0, 1.0, 2.0, 0.5, 1.5]))
    torch.testing.assert_close(sample["depth"][0, 0, 0, 0], torch.tensor(3 * MONO))


def test_exported_sample_shrinks_cameras_and_depth_that_span_more_than_the_longest_side(tmp_path, depth_pro):
    folder = write_exported(tmp_path / "set", *THREE_IN_TWO_OUT)
    sample = script.exported_sample(folder, 0.5, "cpu")                 # span 2: everything times 0.25
    centres = torch.linalg.inv(sample["w2c"])[:, 0, 3]
    torch.testing.assert_close(centres, 0.25 * torch.tensor([0.0, 1.0, 2.0, 0.5, 1.5]))
    torch.testing.assert_close(sample["depth"][:3], torch.full((3, 1, SIDE, SIDE), 0.25 * 3 * MONO))


def test_exported_sample_returns_what_build_inputs_reads_with_the_images_unchanged(tmp_path, depth_pro):
    folder = write_exported(tmp_path / "set", *THREE_IN_TWO_OUT)
    sample = script.exported_sample(folder, 5.0, "cpu")
    assert set(sample) == {"images", "K", "w2c", "depth", "n_ref"} and sample["n_ref"] == 3
    expected = torch.stack([torch.full((3, SIDE, SIDE), 20 * j / 127.5 - 1) for j in range(5)])
    torch.testing.assert_close(sample["images"], expected)
    assert sample["K"][:, 0, 0].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0]


def test_exported_sample_reports_each_references_depth_alignment(tmp_path, depth_pro, capsys):
    folder = write_exported(tmp_path / "set", *THREE_IN_TWO_OUT, sparse_depth=(6.0, 6.0, 6.0, 6.0))
    script.exported_sample(folder, 5.0, "cpu")
    printed = capsys.readouterr().out
    assert printed.count("depth scaled to 4 COLMAP points, median disagreement 0.0%") == 3
    assert "camera extent 2.00, rescale 1.000" in printed


# ----------------------------------------------------------------------------- main, with recorders
@pytest.fixture
def recorded(monkeypatch) -> dict:
    """Replace the model, the sample, the VAE and the loss of the script with recorders; the losses come out
    as ``record["factor"]`` times the recorded ``EXPECTED`` values."""
    record = {"factor": 1.0, "losses": [], "loaded": None, "sample_from": None}
    recorded_losses = dict(script.EXPECTED)            # what the stand-in "measures", whatever a test compares with
    latents = torch.zeros(1, 5, 4, 2, 2)
    sample = {"images": torch.zeros(5, 3, SIDE, SIDE), "n_ref": 3}

    def load_mvgen(model_dir, device):
        record["loaded"] = (model_dir, device)
        return SimpleNamespace(config=SimpleNamespace(camera_longest_side=5.0))

    def exported_sample(folder, longest, device):
        record["sample_from"] = (folder, longest, device)
        return sample

    def encode_images(model, images, sample_posterior):
        record["posterior_sampled"] = sample_posterior
        return latents

    def loss(model, given_latents, inputs, timestep, noise, region, look, cfg, n_ref):
        record["losses"].append(dict(timestep=timestep, noise=noise.clone(), cfg=cfg, n_ref=n_ref, inputs=inputs,
                                     region=region, look=look, grad=torch.is_grad_enabled()))
        return torch.tensor(recorded_losses[timestep] * record["factor"]), None

    monkeypatch.setattr(script, "load_mvgen", load_mvgen)
    monkeypatch.setattr(script, "exported_sample", exported_sample)
    monkeypatch.setattr(script, "encode_images", encode_images)
    monkeypatch.setattr(script, "build_inputs", lambda model, given, given_latents: "inputs")
    monkeypatch.setattr(script, "v_prediction_loss", loss)
    record["latents"] = latents
    return record


def test_main_measures_one_loss_per_recorded_timestep_without_gradients(recorded):
    script.main([])
    assert [call["timestep"] for call in recorded["losses"]] == list(script.EXPECTED)
    assert not any(call["grad"] for call in recorded["losses"])
    assert all(call["inputs"] == "inputs" and call["n_ref"] == 3 for call in recorded["losses"])


def test_main_draws_each_timesteps_noise_from_a_generator_seeded_with_the_timestep(recorded):
    script.main([])
    for call in recorded["losses"]:
        expected = torch.randn(recorded["latents"].shape, generator=torch.Generator().manual_seed(call["timestep"]))
        torch.testing.assert_close(call["noise"], expected)


def test_main_uses_the_recordings_settings_fp32_label_0_no_region_no_look_posterior_mode(recorded):
    script.main([])
    cfg = recorded["losses"][0]["cfg"]
    assert (cfg.precision, cfg.class_label) == ("fp32", 0)
    assert all(call["region"] is None and call["look"] is None for call in recorded["losses"])
    assert recorded["posterior_sampled"] is False


def test_main_loads_the_model_and_sample_it_is_pointed_at(recorded, tmp_path):
    script.main(["--model-dir", "elsewhere/model", "--sample", str(tmp_path / "easy1")])
    assert recorded["loaded"] == ("elsewhere/model", "cuda")
    assert recorded["sample_from"] == (tmp_path / "easy1", 5.0, "cuda")


def test_main_defaults_to_the_exported_set_the_losses_were_recorded_on(recorded):
    script.main([])
    assert recorded["sample_from"][0] == script.REPO / "data/experiments/mvgen/samples/easy0"


def test_main_passes_losses_within_the_default_tolerance_of_one_percent(recorded, capsys):
    recorded["factor"] = 1.009
    script.main([])
    printed = capsys.readouterr().out
    assert "PASSED: all 5 losses within 1% of the recorded values" in printed
    assert printed.count("| ok") == len(script.EXPECTED) and "+0.90%" in printed


def test_main_fails_losses_beyond_the_default_tolerance_and_names_the_timesteps(recorded, capsys):
    recorded["factor"] = 0.98
    with pytest.raises(SystemExit, match=r"more than 1% at timesteps \[50, 300, 600, 900, 999\]"):
        script.main([])
    assert capsys.readouterr().out.count("-2.00% | MISMATCH") == len(script.EXPECTED)


def test_main_accepts_a_wider_tolerance(recorded, capsys):
    recorded["factor"] = 1.03
    script.main(["--tolerance", "0.05"])
    assert "PASSED: all 5 losses within 5%" in capsys.readouterr().out


def test_main_names_only_the_timesteps_that_differ(recorded, monkeypatch):
    monkeypatch.setattr(script, "EXPECTED", {**script.EXPECTED, 600: script.EXPECTED[600] * 1.5})
    with pytest.raises(SystemExit, match=r"at timesteps \[600\]"):
        script.main([])


def test_main_record_prints_the_measured_losses_rounded_to_five_digits(recorded, capsys):
    recorded["factor"] = 1.000004                       # below the fifth digit: rounds back to the record
    script.main(["--record"])
    printed = capsys.readouterr().out
    assert f"EXPECTED = {dict(script.EXPECTED)}" in printed
