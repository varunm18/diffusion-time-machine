"""Unit tests of ``scripts/seva/seva_on_sample.py``: plain SEVA on an exported 8-view sample.

SEVA's sampler (``get_value_dict``, ``create_samplers``, ``do_sample``) and the model loader are replaced by
recorders; ``do_sample`` hands back the frames it was given plus a known offset, so the PSNR is known. Covered,
one behaviour per test: inputs must come first; images resized to ``--resolution`` and mapped to [-1, 1];
pixel intrinsics at the sample's size turned into intrinsics normalised by the image size; cameras normalised
as the dataset does (camera scale 2), the unpadded set as SEVA's reference cameras; ``--frames 21`` padding by
repeating the last target, ``--frames 8`` the views alone, never truncated; the sampler made for the padded
frame count with the steps asked for; ``do_sample`` given the plain model and SEVA's latent layout and guidance;
each seed seeding torch; the PSNR of each target against the real photo; one PNG per target per seed at the
sample's size (inputs not written); ``results.json``; plain SEVA undated in eval mode.

The sample is written by the test as ``export_nvs_samples.py`` writes it (16-pixel views); renders run at
8 pixels. Runs in the core environment (SEVA installed; no weights are loaded)::

    .venv/bin/python -m pytest tests/scripts/test_seva_seva_on_sample.py
"""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("seva.eval", reason="SEVA not installed (scripts/seva/setup_seva.sh)")

from tests.helpers import load_script  # noqa: E402
from tests.scripts.seva_stand_ins import EvalRecorder  # noqa: E402
from timemachine.data.cameras import normalize_cameras  # noqa: E402

script = load_script("seva/seva_on_sample")

# The script wraps PIL's read-only arrays in tensors (only ever read, so harmless); torch warns once about it.
pytestmark = pytest.mark.filterwarnings("ignore:The given NumPy array is not writable:UserWarning")

SIZE = 16                       # the exported views' side
RES = 8                         # the render resolution in these tests
OFFSET = 0.2                    # do_sample's output = its input frames + OFFSET -> PSNR 20 dB
N_IN = 3


def c2w(i: int) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = [0.5 * i, 0.1 * i * i, -3.0]
    return m


def write_sample(folder, is_input=None):
    """8 views: view j a flat grey of level 60 + 10 j, focal 8 + j, a camera per view, years 1900 + j."""
    is_input = is_input or [True] * N_IN + [False] * (8 - N_IN)
    folder.mkdir(parents=True)
    views = []
    for j, given in enumerate(is_input):
        Image.fromarray(np.full((SIZE, SIZE, 3), 60 + 10 * j, dtype=np.uint8)).save(folder / f"view_{j}.png")
        K = [[8.0 + j, 0.0, SIZE / 2], [0.0, 8.0 + j, SIZE / 2 - 1], [0.0, 0.0, 1.0]]
        views.append({"file_key": f"{j}.jpg", "is_input": given, "year": 1900.0 + j, "K": K, "c2w": c2w(j).tolist()})
    (folder / "sample.json").write_text(json.dumps({"size": SIZE, "views": views}))
    return folder


@pytest.fixture
def seva(monkeypatch) -> SimpleNamespace:
    """The loader and SEVA's sampler functions as recorders."""
    rec = SimpleNamespace(loaded=[], value_dicts=[], samplers=[], samples=[], model=EvalRecorder())
    rec.components = SimpleNamespace(model=rec.model, ae="ae", conditioner="conditioner",
                                     denoiser=SimpleNamespace(discretization="discretization"))

    def load_components(dated):
        rec.loaded.append(dated)
        return rec.components

    def get_value_dict(**kwargs):
        rec.value_dicts.append(kwargs)
        return {"frames": kwargs["curr_imgs"]}

    def create_samplers(*args):
        rec.samplers.append(args)
        return [f"sampler {len(rec.samplers)}"]

    def do_sample(model, ae, conditioner, denoiser, sampler, value_dict, H, W, C, F, T, cfg, verbose=True):
        rec.samples.append(dict(model=model, ae=ae, conditioner=conditioner, denoiser=denoiser, sampler=sampler,
                                H=H, W=W, C=C, F=F, T=T, cfg=cfg, verbose=verbose, seed=torch.initial_seed()))
        return value_dict["frames"] + OFFSET

    monkeypatch.setattr(script, "load_components", load_components)
    monkeypatch.setattr(script, "get_value_dict", get_value_dict)
    monkeypatch.setattr(script, "create_samplers", create_samplers)
    monkeypatch.setattr(script, "do_sample", do_sample)
    return rec


def run_main(monkeypatch, sample, out, *args):
    monkeypatch.setattr(sys, "argv", ["seva_on_sample.py", str(sample), str(out), "--resolution", str(RES),
                                      *map(str, args)])
    script.main()


@pytest.fixture
def sample(tmp_path):
    return write_sample(tmp_path / "easy0")


# ----------------------------------------------------------------------------- reading the sample
def test_inputs_must_come_first(monkeypatch, seva, tmp_path):
    sample = write_sample(tmp_path / "bad", is_input=[True, False, True, False, False, False, False, False])
    with pytest.raises(AssertionError, match="inputs must come first"):
        run_main(monkeypatch, sample, tmp_path / "out")
    assert seva.loaded == []


def test_images_are_resized_to_the_resolution_and_mapped_to_minus_one_one(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--frames", "8")
    images = seva.value_dicts[0]["curr_imgs"]
    assert images.shape == (8, 3, RES, RES) and images.dtype == torch.float32
    torch.testing.assert_close(images[2], torch.full((3, RES, RES), 80 / 127.5 - 1))


def test_pixel_intrinsics_become_intrinsics_normalised_by_the_image_size(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--frames", "8")
    K = seva.value_dicts[0]["curr_Ks"]
    for j in range(8):
        torch.testing.assert_close(K[j], torch.tensor([[(8.0 + j) / SIZE, 0.0, 0.5],
                                                       [0.0, (8.0 + j) / SIZE, (SIZE / 2 - 1) / SIZE],
                                                       [0.0, 0.0, 1.0]]))


def test_cameras_are_normalised_as_the_dataset_does_and_unpadded_as_seva_reference(monkeypatch, seva, sample,
                                                                                    tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out")
    vd = seva.value_dicts[0]
    expected = torch.from_numpy(normalize_cameras(np.stack([c2w(j) for j in range(8)]), camera_scale=2.0)).float()
    torch.testing.assert_close(vd["all_c2ws"], expected)
    torch.testing.assert_close(vd["curr_c2ws"][:8], expected)
    assert vd["camera_scale"] == 2.0


def test_the_input_indices_are_the_leading_views(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out")
    vd = seva.value_dicts[0]
    assert vd["curr_input_frame_indices"] == vd["curr_input_camera_indices"] == [0, 1, 2]


# ----------------------------------------------------------------------------- frames
def test_21_frames_pad_the_batch_by_repeating_the_last_target(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--frames", "21")
    vd = seva.value_dicts[0]
    assert vd["curr_imgs"].shape[0] == vd["curr_c2ws"].shape[0] == vd["curr_Ks"].shape[0] == 21
    assert all(torch.equal(vd["curr_imgs"][i], vd["curr_imgs"][7]) for i in range(8, 21))
    assert torch.equal(vd["curr_c2ws"][20], vd["all_c2ws"][7]) and vd["all_c2ws"].shape[0] == 8


def test_by_default_seva_runs_its_native_21_frames(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out")
    assert seva.samples[0]["T"] == 21
    assert json.loads((tmp_path / "out" / "results.json").read_text())["frames"] == 21


def test_8_frames_run_the_views_alone(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--frames", "8")
    assert seva.value_dicts[0]["curr_imgs"].shape[0] == 8 and seva.samples[0]["T"] == 8


def test_fewer_frames_than_views_never_drop_a_view(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--frames", "4")
    assert seva.value_dicts[0]["curr_imgs"].shape[0] == 8


# ----------------------------------------------------------------------------- sampling
def test_the_sampler_is_made_for_the_padded_frame_count_and_the_steps_asked_for(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--steps", "10", "--seeds", "0")
    assert seva.samplers == [(1, "discretization", [21], 10, 1.2)]


def test_do_sample_gets_the_plain_model_seva_latent_layout_and_the_guidance(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--guidance", "3.5", "--seeds", "0")
    call, = seva.samples
    assert (call["model"], call["ae"], call["conditioner"]) == (seva.model, "ae", "conditioner")
    assert call["denoiser"] is seva.components.denoiser and call["sampler"] == "sampler 1"
    assert (call["H"], call["W"], call["C"], call["F"], call["T"]) == (RES, RES, 4, 8, 21)
    assert (call["cfg"], call["verbose"]) == (3.5, False)


def test_by_default_seeds_0_and_1_run_25_steps_at_guidance_2(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out")
    assert [s["seed"] for s in seva.samples] == [0, 1] and [s["cfg"] for s in seva.samples] == [2.0, 2.0]
    assert [args[3] for args in seva.samplers] == [25, 25]


def test_each_seed_seeds_torch_before_sampling(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--seeds", "7", "3")
    assert [s["seed"] for s in seva.samples] == [7, 3]


def test_plain_seva_is_loaded_undated_and_in_eval_mode(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out")
    assert seva.loaded == [False] and seva.model.eval_calls == 1


# ----------------------------------------------------------------------------- outputs
def test_each_target_is_scored_by_psnr_against_the_real_photo(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--seeds", "0")
    result = json.loads((tmp_path / "out" / "results.json").read_text())["seed0"]
    assert result["psnr_per_target"] == pytest.approx([20.0] * 5, abs=1e-4)      # offset 0.2 = 0.1 in [0, 1] units
    assert result["psnr"] == pytest.approx(20.0, abs=1e-4)


def test_renders_are_clamped_to_the_image_range_before_scoring(monkeypatch, seva, sample, tmp_path):
    monkeypatch.setattr(script, "do_sample", lambda *args, **kwargs: torch.full((21, 3, RES, RES), 5.0))
    run_main(monkeypatch, sample, tmp_path / "out", "--seeds", "0")
    scores = json.loads((tmp_path / "out" / "results.json").read_text())["seed0"]["psnr_per_target"]
    expected = [10 * np.log10(1 / ((1 - ((60 + 10 * j) / 127.5 - 1)) / 2) ** 2) for j in range(N_IN, 8)]
    assert scores == pytest.approx(expected, abs=1e-4)


def test_one_png_per_target_and_seed_is_written_at_the_samples_size(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--seeds", "0", "4")
    written = sorted(p.name for p in (tmp_path / "out").glob("*.png"))
    assert written == sorted(f"seed{s}_view{j}.png" for s in (0, 4) for j in range(N_IN, 8))
    image = np.asarray(Image.open(tmp_path / "out" / "seed0_view5.png"))
    assert image.shape == (SIZE, SIZE, 3)
    assert np.abs(image.astype(int) - (110 + 25.5)).max() <= 1                    # level 110 + OFFSET * 127.5


def test_the_results_record_the_settings_and_each_seed(monkeypatch, seva, sample, tmp_path):
    run_main(monkeypatch, sample, tmp_path / "out", "--seeds", "0", "1", "--steps", "5", "--frames", "8")
    results = json.loads((tmp_path / "out" / "results.json").read_text())
    assert {k: results[k] for k in ("sample", "guidance", "steps", "resolution", "frames")} == {
        "sample": str(sample), "guidance": 2.0, "steps": 5, "resolution": RES, "frames": 8}
    assert set(results) - {"sample", "guidance", "steps", "resolution", "frames"} == {"seed0", "seed1"}


def test_each_seeds_mean_psnr_is_printed(monkeypatch, seva, sample, tmp_path, capsys):
    run_main(monkeypatch, sample, tmp_path / "out", "--seeds", "2")
    assert capsys.readouterr().out.strip() == "seed 2: 20.00 dB"
