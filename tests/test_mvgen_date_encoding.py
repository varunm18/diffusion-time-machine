"""The date arms where they touch MVGenMaster: the conditioner, the adapters and the checkpoints.

Run from MVGenMaster's checkout, in its environment (see ``timemachine/mvgen/__init__.py``); the
encodings themselves and everything about a checkpoint's date module are tested without it, in
``tests/test_era_encoding.py`` and ``tests/test_date_arms.py``. What is left, and is here:

* a conditioner with the era-knot encoding is the same exact no-op at step 0 as the Fourier one, and the
  interval width reaches the embedding through the hooks, in a guidance-doubled batch too;
* ``adapter_settings`` tells the encodings apart, so a run cannot start from another encoding's weights,
  and a Fourier run's record is byte for byte the one it has always been (every ms1 and ms2 checkpoint
  is compared against that record when it resumes);
* a checkpoint of a knot run saves, loads and reads back through ``timemachine.mvgen.date_arms``, which
  is the check that the hand-built checkpoints of ``tests/test_date_arms.py`` have the real shape.
"""
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from torch import nn

my_diffusers = pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# Under pytest the repo root is on the import path (its conftest.py), so ``src`` is the repo's own ``src``
# package and hides MVGenMaster's ``src`` folder, which ``timemachine.mvgen`` imports from. Let the package
# search that folder too.
import src  # noqa: E402

MVGEN_SRC = str(Path(my_diffusers.__file__).resolve().parents[1] / "src")
if MVGEN_SRC not in list(src.__path__):
    src.__path__.append(MVGEN_SRC)

from my_diffusers.models.resnet import ResnetBlock2D  # noqa: E402

from timemachine.conditioning.era_encoding import DateFeatureEmbedding, knot_years  # noqa: E402
from timemachine.mvgen import date_arms  # noqa: E402
from timemachine.mvgen.date import DateConditioner, DateEmbedding  # noqa: E402
from timemachine.mvgen.model import (  # noqa: E402
    FinetuneConfig, adapter_settings, load_trainable_state_dict, trainable_state_dict,
)

WIDTH = 32          # the stand-in UNet's timestep-embedding width
FRAMES = 8
YEARS = torch.tensor([1855.0, 1890.0, 1925.0, 1960.0, 1995.0, 2010.0, 2018.0, 2021.0])
# Intervals of the same dates: the old photographs vague, the modern ones exact to the day.
WIDTHS = torch.tensor([10.0, 5.0, 2.0, 1.0, 0.5, 0.01, 0.0027, 0.0027])
KNOTS = dict(encoding="knots", knot_spacing=10.0, knot_first=1840.0, knot_last=2030.0)


class TinyUNet(nn.Module):
    """MVGenMaster's calling convention around one real ResBlock, as in ``tests/test_mvgen_model.py``."""

    def __init__(self, channels: int = 8):
        super().__init__()
        self.time_embedding = nn.Linear(1, WIDTH)
        self.resnets = nn.ModuleList([ResnetBlock2D(in_channels=channels, temb_channels=WIDTH, groups=4)])

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        temb = self.time_embedding(timestep[:, None] / 1000.0).repeat_interleave(sample.shape[1], dim=0)
        hidden = sample.flatten(0, 1)
        for resnet in self.resnets:
            hidden = resnet(hidden, temb)
        return hidden


def tiny(trained: bool = False, **settings) -> tuple[TinyUNet, DateConditioner]:
    """A stand-in UNet with a date conditioner; ``trained``: the last layer is not zero any more."""
    torch.manual_seed(0)
    unet = TinyUNet()
    conditioner = DateConditioner(unet, DateEmbedding(WIDTH, 8, 16, **settings))
    if trained:
        nn.init.normal_(conditioner.embedding.mlp[-1].weight, std=0.5)
    return unet, conditioner


def inputs(batch: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    return torch.randn(1, FRAMES, 8, 4, 4).repeat(batch, 1, 1, 1, 1), torch.full((batch,), 500)


def changed_views(a: torch.Tensor, b: torch.Tensor) -> list[bool]:
    return (~torch.isclose(a, b, rtol=0, atol=1e-6)).flatten(1).any(1).tolist()


# ----------------------------------------------------------------------------
# the embedding is the module the checkpoints were always saved with
# ----------------------------------------------------------------------------
def test_the_date_embedding_is_the_shared_module_under_its_old_name():
    assert issubclass(DateEmbedding, DateFeatureEmbedding)
    assert sorted(DateEmbedding(WIDTH, 8, 16).state_dict()) == [
        "mlp.0.bias", "mlp.0.weight", "mlp.2.bias", "mlp.2.weight", "unknown"]


def test_the_knot_grid_is_a_buffer_and_not_a_saved_weight():
    # the grid comes from the settings, as the Fourier frequencies always have
    embedding = DateEmbedding(WIDTH, 8, 16, **KNOTS)
    assert "knots" not in embedding.state_dict() and "freqs" not in embedding.state_dict()
    assert torch.equal(embedding.knots, knot_years(1840.0, 2030.0, 10.0))


@pytest.mark.parametrize("settings", [{}, KNOTS, {**KNOTS, "knot_basis": "ramp"}])
def test_a_fresh_embedding_of_either_encoding_outputs_exactly_zero(settings):
    embedding = DateEmbedding(WIDTH, 8, 16, **settings)
    valid = torch.ones(FRAMES, dtype=torch.bool)
    assert float(embedding(YEARS, valid).abs().max()) == 0.0
    assert float(embedding(YEARS, valid, WIDTHS).abs().max()) == 0.0


# ----------------------------------------------------------------------------
# the conditioner
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("settings", [KNOTS, {**KNOTS, "knot_basis": "ramp"}])
def test_a_knot_conditioner_is_an_exact_noop_at_init(settings):
    sample, timestep = inputs()
    unet, conditioner = tiny(**settings)
    plain = unet(sample, timestep)
    with conditioner.dates(YEARS):
        dated = unet(sample, timestep)
    with conditioner.dates(YEARS, width=WIDTHS):
        averaged = unet(sample, timestep)
    assert torch.equal(plain, dated) and torch.equal(plain, averaged)
    conditioner.remove()
    assert torch.equal(plain, unet(sample, timestep))


def test_the_interval_width_reaches_the_embedding_and_changes_only_the_vague_dates():
    # The hat basis is piecewise linear between knots (every 10 years here), so its mean over an interval
    # equals its value at the centre unless the interval crosses a knot. These intervals cross one (the
    # vague old dates) or are a day wide (the modern ones): the first rows must move, the last two must not.
    years = torch.tensor([1855.0, 1890.0, 1921.0, 1960.0, 1995.0, 2010.0, 2018.0, 2021.0])
    widths = torch.tensor([12.0, 5.0, 4.0, 1.0, 0.5, 0.01, 0.0027, 0.0027])
    sample, timestep = inputs()
    unet, conditioner = tiny(trained=True, **KNOTS)
    with conditioner.dates(years):
        exact = unet(sample, timestep)
    with conditioner.dates(years, width=widths):
        averaged = unet(sample, timestep)
    moved = changed_views(exact, averaged)
    assert all(moved[:4]) and not any(moved[-2:])


def test_an_interval_inside_one_knot_segment_does_not_move_the_hat_encoding():
    # The mean of a linear function over an interval is its value at the centre: a decade-wide interval
    # that stays between two knots (1921-1929) reads exactly what its centre year reads, to rounding.
    sample, timestep = inputs()
    unet, conditioner = tiny(trained=True, **KNOTS)
    years = torch.full((FRAMES,), 1925.0)
    with conditioner.dates(years):
        exact = unet(sample, timestep)
    with conditioner.dates(years, width=torch.full((FRAMES,), 8.0)):
        averaged = unet(sample, timestep)
    assert not any(changed_views(exact, averaged))


def test_a_width_of_zero_is_the_encoding_at_the_year():
    sample, timestep = inputs()
    unet, conditioner = tiny(trained=True, **KNOTS)
    with conditioner.dates(YEARS):
        exact = unet(sample, timestep)
    with conditioner.dates(YEARS, width=torch.zeros(FRAMES)):
        zero = unet(sample, timestep)
    assert torch.equal(exact, zero)


def test_the_widths_fill_a_guidance_doubled_batch_like_the_dates():
    sample, timestep = inputs(batch=2)
    unet, conditioner = tiny(trained=True, **KNOTS)
    with conditioner.dates(YEARS, width=WIDTHS):
        doubled = unet(sample, timestep)
    one = sample[:1], timestep[:1]
    with conditioner.dates(YEARS, width=WIDTHS):
        single = unet(*one)
    # the two halves of the batch are the same sample, so each half equals the single pass
    torch.testing.assert_close(doubled[:FRAMES], single)
    torch.testing.assert_close(doubled[FRAMES:], single)


def test_the_unconditional_half_still_sees_unknown_dates_when_asked_with_widths():
    sample, timestep = inputs(batch=2)
    unet, conditioner = tiny(trained=True, **KNOTS)
    with conditioner.dates(YEARS, uncond="unknown", width=WIDTHS):
        out = unet(sample, timestep)
    # the unconditional half (first) sees every date as unknown, whatever its width; the conditional half
    # sees the dates averaged over their intervals
    one = sample[:1], timestep[:1]
    with conditioner.dates(YEARS, valid=torch.zeros(FRAMES, dtype=torch.bool)):
        all_unknown = unet(*one)
    with conditioner.dates(YEARS, width=WIDTHS):
        dated = unet(*one)
    torch.testing.assert_close(out[:FRAMES], all_unknown)
    torch.testing.assert_close(out[FRAMES:], dated)
    assert any(changed_views(all_unknown, dated))


@pytest.mark.parametrize("width, message", [
    (torch.zeros(3), "one entry per date"),
    (torch.full((FRAMES,), -1.0), "at least zero years wide"),
    (torch.full((FRAMES,), float("nan")), "finite"),
    (torch.full((FRAMES,), float("inf")), "finite"),
])
def test_a_bad_width_is_refused_before_the_forward_pass(width, message):
    _, conditioner = tiny(**KNOTS)
    with pytest.raises(ValueError, match=message):
        with conditioner.dates(YEARS, width=width):
            pass


def test_the_date_sizes_are_still_recorded_with_an_interval():
    sample, timestep = inputs()
    unet, conditioner = tiny(trained=True, **KNOTS)
    with conditioner.dates(YEARS, width=WIDTHS):
        unet(sample, timestep)
    assert set(conditioner.last_stats) == {"date_rms", "temb_rms"}
    assert conditioner.last_stats["date_rms"] > 0


# ----------------------------------------------------------------------------
# the settings a run records
# ----------------------------------------------------------------------------
def test_a_fourier_runs_adapter_record_is_exactly_what_it_has_always_been():
    # Every ms1 and ms2 checkpoint is compared against this record when it resumes or is started from.
    record = adapter_settings(FinetuneConfig(lora_rank=32, look=True))
    assert record == {"date": True, "lora": True, "date_freqs": 8, "date_hidden": 512, "lora_rank": 32,
                      "lora_alpha": 32.0, "lora_targets": sorted(FinetuneConfig.lora_targets),
                      "look": True, "look_hidden": 512, "look_injection": "temb"}


def test_a_knot_run_records_its_grid_and_not_the_octaves():
    record = adapter_settings(FinetuneConfig(date_encoding="knots", date_knot_spacing=5.0))
    assert record["date_encoding"] == "knots" and record["date_knot_spacing"] == 5.0
    assert "date_freqs" not in record          # the octaves do not exist in this arm


def test_the_two_encodings_cannot_be_mistaken_for_one_another():
    fourier = adapter_settings(FinetuneConfig())
    knots = adapter_settings(FinetuneConfig(date_encoding="knots"))
    assert fourier != knots
    bases = adapter_settings(FinetuneConfig(date_encoding="knots", date_knot_basis="ramp"))
    assert knots != bases                      # and the two bases are different weights too


@pytest.mark.parametrize("field, value", [("date_encoding", "era"), ("date_knot_basis", "tent"),
                                          ("date_knot_spacing", 0.0), ("date_knot_last", 1800.0)])
def test_a_bad_date_setting_is_refused_at_the_config(field, value):
    with pytest.raises(ValueError):
        FinetuneConfig(**{"date_encoding": "knots", field: value})


def test_the_default_config_is_unchanged_so_a_launch_without_the_new_flags_trains_what_it_did():
    config = FinetuneConfig()
    assert config.date_encoding == "fourier" and config.date_knot_basis == "hat"
    assert asdict(config)["date_freqs"] == 8


# ----------------------------------------------------------------------------
# checkpoints: what a knot run saves is what date_arms reads back
# ----------------------------------------------------------------------------
def tiny_mvgen(**settings):
    """A stand-in with the pieces ``trainable_state_dict`` needs, carrying a date conditioner."""
    from types import SimpleNamespace
    unet, conditioner = tiny(trained=True, **settings)
    return SimpleNamespace(unet=unet, date=conditioner, has_look=False, look_stats=None)


@pytest.mark.parametrize("settings", [{}, KNOTS, {**KNOTS, "knot_basis": "ramp"}])
def test_a_runs_date_weights_read_back_through_date_arms(settings):
    model = tiny_mvgen(**settings)
    fields = {"date_hidden": 16}
    if settings:
        fields.update(date_encoding="knots", date_knot_spacing=settings["knot_spacing"],
                      date_knot_first=settings["knot_first"], date_knot_last=settings["knot_last"],
                      date_knot_basis=settings.get("knot_basis", "hat"))
    checkpoint = {"finetune_config": asdict(FinetuneConfig(**fields)), "step": 1000,
                  "trainable": trainable_state_dict(model)}
    rebuilt = date_arms.embedding_from_checkpoint(checkpoint)
    valid = torch.ones(FRAMES, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(rebuilt(YEARS, valid).float(), model.date.embedding(YEARS, valid))
    assert rebuilt.settings() == model.date.embedding.settings()


def test_the_state_of_a_knot_run_loads_back_onto_a_model_of_the_same_settings():
    saved = trainable_state_dict(tiny_mvgen(**KNOTS))
    target = tiny_mvgen(**KNOTS)
    load_trainable_state_dict(target, saved)
    valid = torch.ones(FRAMES, dtype=torch.bool)
    with torch.no_grad():
        assert torch.equal(target.date.embedding(YEARS, valid),
                           date_arms.embedding_from_checkpoint(
                               {"finetune_config": asdict(FinetuneConfig(date_hidden=16, date_encoding="knots")),
                                "trainable": saved})(YEARS, valid).float())


def test_the_state_of_a_fourier_run_does_not_fit_a_knot_model():
    saved = trainable_state_dict(tiny_mvgen())
    with pytest.raises(RuntimeError):           # torch's own shape complaint, not a silent partial load
        load_trainable_state_dict(tiny_mvgen(**KNOTS), saved)


def test_a_fork_of_a_real_checkpoint_loads_onto_the_arms_model():
    """The whole path: a run's weights -> fork_for_arm -> a model of the arm's settings."""
    model = tiny_mvgen()
    checkpoint = {"finetune_config": asdict(FinetuneConfig(date_hidden=16)), "step": 360_000,
                  "trainable": trainable_state_dict(model)}
    fork, record = date_arms.fork_for_arm(checkpoint, date_arms.ArmSettings(hidden_dim=16, **{
        "encoding": "knots", "knot_spacing": 10.0, "knot_first": 1840.0, "knot_last": 2030.0}))
    assert record["features_before"] == 17 and record["features_after"] == 20
    arm = tiny_mvgen(**KNOTS)
    load_trainable_state_dict(arm, fork["trainable"])
    valid = torch.ones(FRAMES, dtype=torch.bool)
    with torch.no_grad():                       # the arm starts as the checkpoint it forked: zero date
        assert float(arm.date.embedding(YEARS, valid).abs().max()) == 0.0
