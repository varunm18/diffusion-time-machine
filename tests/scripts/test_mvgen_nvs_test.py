"""Unit tests for ``scripts/mvgen/nvs_test.py``: the released MVGenMaster on our exported view sets.

Covered, each on tiny synthetic inputs written to ``tmp_path`` (no weights are loaded, nothing is downloaded):

* ``load_sample``: the exported-set format (``sample.json``, ``view_j.png``, ``sparse_j.npy``): images in [-1, 1],
  world-to-camera as the inverse of the stored camera-to-world, intrinsics, input flags, years, COLMAP points;
* ``reference_depth``: Depth-Pro's depth (a stand-in returning a known map) scaled to the COLMAP points by the
  median ratio, points outside the frame read at its border, a zero monocular depth not divided by, the stats;
* ``normalise_scale``: MVGenMaster's longest-side rule (shrink only when the cameras span more), depth scaled with
  the translations, the caller's tensor left alone;
* ``psnr``: known values, the 100 dB cap for identical images, no uint8 wrap-around;
* ``load_pipeline``: with the diffusers / MVGenMaster loaders replaced by recorders: local files only, the EMA
  weights loaded into the UNet, fp16 and frozen modules, the DDIM scheduler;
* ``main``: with the pipeline, Depth-Pro and the prior warp replaced by recorders and ``Tensor.cuda`` by the
  identity (so it runs on a CPU): which sets it reads, what the pipeline is given (targets' pixels zeroed,
  float64 depth, seeded generator, every scale / domain label / seed), the files it writes and the PSNR records.

Runs in MVGenMaster's environment, from its checkout::

    cd external/MVGenMaster && .venv/bin/python -m pytest -o addopts="" -q ../../tests/scripts/test_mvgen_nvs_test.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

# Importing the trainer's tests first lets the ``src`` package find MVGenMaster's modules (the script imports them).
import tests.test_mvgen_trainer  # noqa: E402, F401
from easydict import EasyDict  # noqa: E402
from tests.helpers import load_script  # noqa: E402

script = load_script("mvgen/nvs_test")

SIDE = 16                   # the exported views' side, in pixels
MONO = 2.0                  # the stand-in Depth-Pro's depth everywhere


# ----------------------------------------------------------------------------- an exported view set
def write_exported(folder: Path, is_input, centres, sparse_depth=(6.0, 6.0, 6.0)) -> Path:
    """An exported set as ``scripts/seva/export_nvs_samples.py`` writes it: per view an image (grey level 20 j), a
    camera (identity rotation, centre ``centres[j]``, focal 10 + j), a year (2000 + j) and COLMAP points
    ``[u, v, depth]`` at ``sparse_depth``."""
    folder.mkdir(parents=True)
    views = []
    for j, (given, centre) in enumerate(zip(is_input, centres)):
        Image.fromarray(np.full((SIDE, SIDE, 3), 20 * j, dtype=np.uint8)).save(folder / f"view_{j}.png")
        c2w = np.eye(4)
        c2w[:3, 3] = centre
        K = [[10.0 + j, 0.0, SIDE / 2], [0.0, 10.0 + j, SIDE / 2], [0.0, 0.0, 1.0]]
        views.append({"c2w": c2w.tolist(), "K": K, "is_input": bool(given), "year": 2000.0 + j})
        points = np.array([[1.0 + k, 2.0 + k, z] for k, z in enumerate(sparse_depth)], dtype=np.float32)
        np.save(folder / f"sparse_{j}.npy", points)
    (folder / "sample.json").write_text(json.dumps({"views": views}))
    return folder


THREE_IN_TWO_OUT = ([True, True, True, False, False], [(0.0, 0, 0), (1.0, 0, 0), (2.0, 0, 0), (0.5, 0, 0), (1.5, 0, 0)])


class FakeDepthPro:
    """Depth-Pro's interface: ``infer`` returns ``depth`` (a map, or ``MONO`` everywhere) and records its inputs."""

    def __init__(self, depth: np.ndarray | None = None):
        self.depth, self.inputs, self.focals, self.evaluated = depth, [], [], False

    def eval(self):
        self.evaluated = True
        return self

    def infer(self, x, f_px):
        self.inputs.append(x)
        self.focals.append(float(f_px))
        depth = np.full(x.shape[:2], MONO) if self.depth is None else self.depth
        return {"depth": torch.from_numpy(np.asarray(depth, dtype=np.float64))}


def identity(x):
    return x


# ----------------------------------------------------------------------------- load_sample
def test_load_sample_reads_images_into_minus_one_to_one(tmp_path):
    s = script.load_sample(write_exported(tmp_path / "set", *THREE_IN_TWO_OUT))
    assert s["images"].shape == (5, 3, SIDE, SIDE) and s["images"].dtype == torch.float32
    torch.testing.assert_close(s["images"][:, 0, 0, 0], torch.tensor([20.0 * j / 127.5 - 1 for j in range(5)]))


def test_load_sample_inverts_the_stored_camera_to_world(tmp_path):
    s = script.load_sample(write_exported(tmp_path / "set", *THREE_IN_TWO_OUT))
    torch.testing.assert_close(s["w2c"][:, 0, 3], -torch.tensor([0.0, 1.0, 2.0, 0.5, 1.5]))
    torch.testing.assert_close(s["w2c"][:, :3, :3], torch.eye(3).expand(5, 3, 3))


def test_load_sample_keeps_intrinsics_input_flags_and_years_per_view(tmp_path):
    s = script.load_sample(write_exported(tmp_path / "set", *THREE_IN_TWO_OUT))
    assert s["K"].shape == (5, 3, 3) and s["K"][:, 0, 0].tolist() == [10.0, 11.0, 12.0, 13.0, 14.0]
    assert s["is_input"] == [True, True, True, False, False]
    assert s["years"] == [2000.0, 2001.0, 2002.0, 2003.0, 2004.0]


def test_load_sample_reads_every_views_colmap_points(tmp_path):
    s = script.load_sample(write_exported(tmp_path / "set", *THREE_IN_TWO_OUT, sparse_depth=(4.0, 5.0)))
    assert len(s["sparse"]) == 5
    np.testing.assert_array_equal(s["sparse"][4], [[1.0, 2.0, 4.0], [2.0, 3.0, 5.0]])


# ----------------------------------------------------------------------------- reference_depth
def image_and_K(level: float = 0.0):
    image = torch.full((3, SIDE, SIDE), level)
    K = torch.tensor([[12.5, 0.0, SIDE / 2], [0.0, 12.5, SIDE / 2], [0.0, 0.0, 1.0]])
    return image, K


def test_reference_depth_scales_the_monocular_depth_by_the_median_ratio_to_the_points():
    image, K = image_and_K()
    sparse = np.array([[1, 1, 4.0], [2, 2, 6.0], [3, 3, 6.0], [4, 4, 8.0], [5, 5, 200.0]])   # ratios 2, 3, 3, 4, 100
    depth, stats = script.reference_depth(FakeDepthPro(), identity, image, K, sparse)
    np.testing.assert_allclose(depth, np.full((SIDE, SIDE), 3 * MONO))
    assert stats["scale"] == pytest.approx(3.0) and stats["points"] == 5


def test_reference_depth_reports_the_median_disagreement_after_scaling():
    image, K = image_and_K()
    sparse = np.array([[1, 1, 4.0], [2, 2, 6.0], [3, 3, 6.0], [4, 4, 8.0], [5, 5, 200.0]])
    _, stats = script.reference_depth(FakeDepthPro(), identity, image, K, sparse)
    # |ratio / 3 - 1| = 1/3, 0, 0, 1/3, 97/3: the median is 1/3
    assert stats["median_rel_error"] == pytest.approx(1 / 3)


def test_reference_depth_reads_points_outside_the_frame_at_its_border():
    image, K = image_and_K()
    columns = np.tile(1.0 + np.arange(SIDE), (SIDE, 1))           # the depth map says 1 + column
    sparse = np.array([[100.0, 3.0, 2.0 * SIDE], [-7.0, 3.0, 2.0]])     # beyond the right edge, left of the left edge
    _, stats = script.reference_depth(FakeDepthPro(columns), identity, image, K, sparse)
    assert stats["scale"] == pytest.approx(2.0) and stats["median_rel_error"] == pytest.approx(0.0)


def test_reference_depth_rounds_point_positions_to_the_nearest_pixel():
    image, K = image_and_K()
    rows = np.tile((1.0 + np.arange(SIDE))[:, None], (1, SIDE))   # the depth map says 1 + row
    sparse = np.array([[0.0, 4.6, 6.0]])                            # row 5: depth 6, ratio 1
    _, stats = script.reference_depth(FakeDepthPro(rows), identity, image, K, sparse)
    assert stats["scale"] == pytest.approx(1.0)


def test_reference_depth_does_not_divide_by_a_zero_monocular_depth():
    image, K = image_and_K()
    zeros = np.zeros((SIDE, SIDE))
    depth, stats = script.reference_depth(FakeDepthPro(zeros), identity, image, K, np.array([[1, 1, 1e-3]]))
    assert np.isfinite(stats["scale"]) and stats["scale"] == pytest.approx(1e3)
    assert np.all(depth == 0)


def test_reference_depth_gives_depth_pro_the_uint8_picture_and_the_focal_length():
    image, K = image_and_K(level=0.6)                               # (0.6 + 1) * 127.5 = 204
    model = FakeDepthPro()
    script.reference_depth(model, identity, image, K, np.array([[1, 1, 2.0]]))
    picture = model.inputs[0]
    assert picture.dtype == np.uint8 and picture.shape == (SIDE, SIDE, 3) and np.all(picture == 204)
    assert model.focals == [12.5]


def test_reference_depth_clips_the_picture_to_the_eight_bit_range():
    image, K = image_and_K(level=1.5)                               # outside [-1, 1]
    model = FakeDepthPro()
    script.reference_depth(model, identity, image, K, np.array([[1, 1, 2.0]]))
    assert np.all(model.inputs[0] == 255)


# ----------------------------------------------------------------------------- normalise_scale
def cameras(xs):
    c2w = torch.eye(4).repeat(len(xs), 1, 1)
    c2w[:, 0, 3] = torch.tensor(xs)
    return torch.linalg.inv(c2w)


def test_normalise_scale_leaves_cameras_within_the_longest_side_unchanged():
    w2c, depth = cameras([0.0, 1.0, 3.0]), torch.ones(3, 1, 4, 4)
    out, out_depth, size, rescale = script.normalise_scale(w2c, depth, 5.0)
    assert (size, rescale) == (pytest.approx(3.0), 1.0)
    torch.testing.assert_close(out, w2c)
    torch.testing.assert_close(out_depth, depth)


def test_normalise_scale_shrinks_translations_and_depth_of_cameras_that_span_more():
    w2c, depth = cameras([0.0, 4.0, 10.0]), torch.ones(3, 1, 4, 4)
    out, out_depth, size, rescale = script.normalise_scale(w2c, depth, 5.0)
    assert (size, rescale) == (pytest.approx(10.0), pytest.approx(0.5))
    torch.testing.assert_close(torch.linalg.inv(out)[:, 0, 3], torch.tensor([0.0, 2.0, 5.0]))
    torch.testing.assert_close(out_depth, torch.full((3, 1, 4, 4), 0.5))


def test_normalise_scale_measures_the_largest_span_along_one_axis_not_the_diagonal():
    c2w = torch.eye(4).repeat(2, 1, 1)
    c2w[1, :3, 3] = torch.tensor([3.0, 4.0, 0.0])                   # diagonal 5, longest axis span 4
    _, _, size, rescale = script.normalise_scale(torch.linalg.inv(c2w), torch.ones(2, 1, 2, 2), 2.0)
    assert size == pytest.approx(4.0) and rescale == pytest.approx(0.5)


def test_normalise_scale_does_not_change_the_given_cameras():
    w2c = cameras([0.0, 10.0])
    before = w2c.clone()
    script.normalise_scale(w2c, torch.ones(2, 1, 2, 2), 5.0)
    torch.testing.assert_close(w2c, before)


# ----------------------------------------------------------------------------- psnr
def test_psnr_of_identical_images_is_capped_at_100_db():
    image = np.full((4, 4, 3), 77, dtype=np.uint8)
    assert script.psnr(image, image) == pytest.approx(100.0)


def test_psnr_of_a_known_difference():
    a, b = np.zeros((4, 4, 3), dtype=np.uint8), np.full((4, 4, 3), 51, dtype=np.uint8)     # 0.2: MSE 0.04
    assert script.psnr(a, b) == pytest.approx(10 * np.log10(1 / 0.04), rel=1e-5)


def test_psnr_does_not_wrap_around_in_uint8():
    a, b = np.zeros((4, 4, 3), dtype=np.uint8), np.full((4, 4, 3), 255, dtype=np.uint8)
    assert script.psnr(a, b) == pytest.approx(0.0, abs=1e-6) == script.psnr(b, a)


# ----------------------------------------------------------------------------- load_pipeline
@pytest.fixture
def loaders(tmp_path, monkeypatch) -> dict:
    """A model folder (``config.yaml``, ``ema_unet.pt`` of fp16 weights) and recorders in place of the loaders."""
    (tmp_path / "config.yaml").write_text("pretrained_model_name_or_path: check_points/sd\n"
                                          "camera_longest_side: 5.0\nmodel_cfg:\n  prior_type: 3dpe+pixel\n")
    ema = {"weight": torch.full((2, 2), 0.25, dtype=torch.float16), "bias": torch.full((2,), -0.5, dtype=torch.float16)}
    torch.save(ema, tmp_path / "ema_unet.pt")
    seen = {"folder": tmp_path}

    def vae(path, **kwargs):
        seen["vae"] = (path, kwargs)
        seen["vae_module"] = nn.Linear(2, 2)
        return seen["vae_module"]

    def unet(path, **kwargs):
        seen["unet"] = (path, kwargs)
        seen["unet_module"] = nn.Linear(2, 2)
        return seen["unet_module"]

    def scheduler(config, name):
        seen["scheduler"] = (config, name)
        return SimpleNamespace(config=SimpleNamespace(prediction_type="v_prediction", beta_schedule="snr_rescale"))

    class Pipeline:
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            seen["pipeline"] = (path, kwargs)
            pipeline = cls()
            pipeline.scheduler, pipeline.moved_to = kwargs["scheduler"], None
            return pipeline

        def to(self, device):
            self.moved_to = device
            return self

    monkeypatch.setattr(script, "AutoencoderKL", SimpleNamespace(from_pretrained=vae))
    monkeypatch.setattr(script, "UNet2DConditionModel", SimpleNamespace(from_pretrained=unet))
    monkeypatch.setattr(script, "StableDiffusionMultiViewPipeline", Pipeline)
    monkeypatch.setattr(script, "get_diffusion_scheduler", scheduler)
    return seen


def test_load_pipeline_reads_the_vae_and_unet_from_local_files_only(loaders):
    config, _ = script.load_pipeline(str(loaders["folder"]), device="cpu")
    assert loaders["vae"] == ("check_points/sd", {"subfolder": "vae", "local_files_only": True})
    path, kwargs = loaders["unet"]
    assert path == "check_points/sd" and kwargs["subfolder"] == "unet" and kwargs["local_files_only"]
    assert kwargs["model_cfg"] == {"prior_type": "3dpe+pixel"} and kwargs["ignore_mismatched_sizes"]
    assert isinstance(config, EasyDict) and config.camera_longest_side == 5.0


def test_load_pipeline_loads_the_released_ema_weights_into_the_unet(loaders):
    script.load_pipeline(str(loaders["folder"]), device="cpu")
    unet = loaders["unet_module"]
    torch.testing.assert_close(unet.weight, torch.full((2, 2), 0.25, dtype=torch.float16))
    torch.testing.assert_close(unet.bias, torch.full((2,), -0.5, dtype=torch.float16))


def test_load_pipeline_casts_both_networks_to_frozen_fp16_and_the_unet_to_eval(loaders):
    script.load_pipeline(str(loaders["folder"]), device="cpu")
    for module in (loaders["vae_module"], loaders["unet_module"]):
        assert all(p.dtype == torch.float16 and not p.requires_grad for p in module.parameters())
    assert not loaders["unet_module"].training


def test_load_pipeline_builds_the_multiview_pipeline_with_ddim_in_fp16(loaders, capsys):
    _, pipeline = script.load_pipeline(str(loaders["folder"]), device="cpu")
    path, kwargs = loaders["pipeline"]
    assert path == "check_points/sd" and loaders["scheduler"][1] == "DDIM"
    assert kwargs["vae"] is loaders["vae_module"] and kwargs["unet"] is loaders["unet_module"]
    assert kwargs["safety_checker"] is None and kwargs["torch_dtype"] == torch.float16 and kwargs["local_files_only"]
    assert pipeline.moved_to == "cpu"
    printed = capsys.readouterr().out
    assert "scheduler: v_prediction snr_rescale" in printed and "{'torch.float16'}" in printed


# ----------------------------------------------------------------------------- main, on a CPU
class RecordingPipeline:
    """The sampling pipeline's call: records its arguments and returns every frame at grey level ``LEVEL``."""

    LEVEL = 0.5

    def __init__(self):
        self.calls, self.vae = [], object()

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        n, height, width = kwargs["nframe"], kwargs["height"], kwargs["width"]
        return SimpleNamespace(images=np.full((n, height, width, 3), self.LEVEL, dtype=np.float32))


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Run ``main`` with the given arguments on a CPU; returns the pipeline, the warp's calls and the output folder."""
    pipeline, warps = RecordingPipeline(), []
    config = EasyDict({"camera_longest_side": 5.0, "model_cfg": {"coord_dim": 192}})
    monkeypatch.setattr(script, "load_pipeline", lambda model_dir: (config, pipeline))
    monkeypatch.setattr(script, "create_model_and_transforms", lambda device: (FakeDepthPro(), identity))

    def warp(cfg, depth, K, w2c, n_in, nframe, device, pe_scale, embed_dim, colors):
        warps.append(dict(nframe=nframe, n_in=n_in, depth=depth, embed_dim=embed_dim))
        return [np.full((SIDE, SIDE * nframe, 3), 9.0)]
    monkeypatch.setattr(script, "global_position_encoding_3d", warp)
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)

    def run(*argv, samples=None):
        out = tmp_path / "out"
        monkeypatch.setattr(sys, "argv", ["nvs_test.py", "--samples", str(samples), "--out", str(out), *argv])
        script.main()
        return SimpleNamespace(pipeline=pipeline, warps=warps, out=out)
    return run


@pytest.fixture
def samples(tmp_path) -> Path:
    """Two exported sets (3 inputs + 2 targets, 2 inputs + 1 target) and a folder that is not a set."""
    root = tmp_path / "samples"
    write_exported(root / "b_set", *THREE_IN_TWO_OUT)
    write_exported(root / "a_set", [True, True, False], [(0, 0, 0), (1, 0, 0), (0.5, 0, 0)])
    (root / "notes").mkdir()
    return root


def test_main_reads_every_exported_set_in_name_order_by_default(run_main, samples):
    run = run_main("--seeds", "0", "--class-labels", "0", samples=samples)
    assert [call["nframe"] for call in run.pipeline.calls] == [3, 5]          # a_set, then b_set; notes skipped
    assert sorted(p.name for p in run.out.iterdir()) == ["a_set", "b_set", "results.json"]


def test_main_reads_only_the_sets_it_is_given(run_main, samples):
    run = run_main("--sets", "b_set", "--seeds", "0", "--class-labels", "0", samples=samples)
    assert [call["nframe"] for call in run.pipeline.calls] == [5]


def test_main_renders_every_scale_domain_label_and_seed(run_main, samples):
    run = run_main("--sets", "a_set", "--seeds", "3", "4", "--class-labels", "0", "1", "--scales", "1", "0.5",
                   samples=samples)
    calls = [(c["class_label"], c["generator"].initial_seed()) for c in run.pipeline.calls]
    assert calls == [(0, 3), (0, 4), (1, 3), (1, 4)] * 2


def test_main_gives_the_pipeline_the_inputs_only_and_zeros_for_the_targets(run_main, samples):
    run = run_main("--sets", "b_set", "--seeds", "0", "--class-labels", "1", samples=samples)
    call = run.pipeline.calls[0]
    assert call["cond_num"] == 3 and call["nframe"] == 5 and call["tag"] == ["custom"] * 5
    assert not call["images"][3:].any() and call["images"][:3].abs().sum() > 0
    assert call["config"].nframe == 5 and call["key_rescale"] is None and call["output_type"] == "np"


def test_main_passes_depth_as_float64_with_the_references_depth_only(run_main, samples):
    run = run_main("--sets", "b_set", "--seeds", "0", "--class-labels", "0", samples=samples)
    depth = run.pipeline.calls[0]["depth"]
    assert depth.dtype == torch.float64 and depth.shape == (5, 1, SIDE, SIDE)
    assert torch.all(depth[:3] == 3 * MONO) and not depth[3:].any()


def test_main_passes_guidance_and_step_settings(run_main, samples):
    run = run_main("--sets", "a_set", "--seeds", "0", "--class-labels", "0", "--cfg", "3.5", "--steps", "7",
                   samples=samples)
    call = run.pipeline.calls[0]
    assert (call["guidance_scale"], call["num_inference_steps"]) == (3.5, 7) and call["vae"] is run.pipeline.vae


def test_main_multiplies_translations_and_depth_by_each_extra_scale(run_main, samples):
    run = run_main("--sets", "b_set", "--seeds", "0", "--class-labels", "0", "--scales", "1", "0.5", samples=samples)
    whole, half = run.pipeline.calls
    torch.testing.assert_close(half["extrinsics"][:, :3, 3], 0.5 * whole["extrinsics"][:, :3, 3])
    torch.testing.assert_close(half["extrinsics"][:, :3, :3], whole["extrinsics"][:, :3, :3])
    torch.testing.assert_close(half["depth"], 0.5 * whole["depth"])


def test_main_saves_the_generated_targets_named_by_label_seed_view_and_scale(run_main, samples):
    run = run_main("--sets", "b_set", "--seeds", "2", "--class-labels", "1", "--scales", "1", "0.5", samples=samples)
    names = sorted(p.name for p in (run.out / "b_set").glob("label*.png"))
    assert names == ["label1_seed2_view3.png", "label1_seed2_view3_scale0.5.png",
                     "label1_seed2_view4.png", "label1_seed2_view4_scale0.5.png"]
    assert np.all(np.asarray(Image.open(run.out / "b_set" / "label1_seed2_view3.png")) == 127)


def test_main_records_the_psnr_against_the_real_targets_only(run_main, samples):
    run = run_main("--sets", "b_set", "--seeds", "0", "--class-labels", "0", samples=samples)
    results = json.loads((run.out / "results.json").read_text())
    # the real targets (grey 60 and 80) as the script reads them back from [-1, 1]: truncated to 8 bits, 60 -> 59
    real = [np.full((SIDE, SIDE, 3), level, dtype=np.uint8) for level in (59, 80)]
    expected = np.mean([script.psnr(np.full((SIDE, SIDE, 3), 127, dtype=np.uint8), r) for r in real])
    assert results == [{"set": "b_set", "class_label": 0, "seed": 0, "scale": 1.0, "psnr": pytest.approx(expected)}]


def test_main_writes_the_warped_inputs_and_a_contact_sheet_per_set(run_main, samples):
    run = run_main("--sets", "a_set", "--seeds", "0", "1", "--class-labels", "0", samples=samples)
    assert run.warps[0]["nframe"] == 3 and run.warps[0]["n_in"] == 2 and run.warps[0]["embed_dim"] == 192
    assert np.all(np.asarray(Image.open(run.out / "a_set" / "warped_inputs.png")) == 9)
    sheet = Image.open(run.out / "a_set" / "sheet.jpg")
    assert sheet.size == (230 + 3 * 128, 16 + 3 * 128)              # the real row and one row per seed


def test_main_prints_the_mean_psnr_per_scale_and_domain_label(run_main, samples, capsys):
    run_main("--seeds", "0", "--class-labels", "0", "1", samples=samples)
    printed = capsys.readouterr().out
    assert "mean PSNR vs the real targets (dB):" in printed
    assert "scale 1 domain 0: a_set" in printed and "scale 1 domain 1: a_set" in printed and "| mean" in printed
