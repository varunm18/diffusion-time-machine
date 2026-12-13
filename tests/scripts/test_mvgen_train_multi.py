"""Unit tests of ``scripts/mvgen/train_multi.py``, the multi-scene, multi-GPU training script.

Its loop wires parts tested elsewhere (the mixture, ``tests/test_mvgen_multiscene.py``; the training step,
``tests/test_mvgen_step.py``; checkpoints and the EMA, ``tests/test_mvgen_trainer.py``). Tested here are the
script's own parts, one behaviour per test:

* the command line and the scenes file;
* the data-parallel bookkeeping: every rank's stream of sample numbers (disjoint, complete, continued exactly
  on resume), the per-rank generators, the gradient average over ranks (flatten, all-reduce, unflatten,
  missing gradients as zeros) and the check that the ranks' weights agree;
* the warm-up, the gradient clip, the check that ``--init-from`` weights fit this launch's adapters, and the
  record every checkpoint carries in the form ``render.py`` reads.

No GPU and no model: collectives run in a one-process gloo group or are replaced by a stand-in. Runs in
MVGenMaster's environment, from its checkout:

    cd external/MVGenMaster && .venv/bin/python -m pytest ../../tests/scripts/test_mvgen_train_multi.py
"""
import json
import sys
from argparse import Namespace
from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("my_diffusers", reason="runs in MVGenMaster's environment, from its checkout")

import tests.test_mvgen_trainer  # noqa: E402, F401  (lets the ``src`` package find MVGenMaster's modules)
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from tests.helpers import load_script  # noqa: E402
from timemachine.mvgen.model import FinetuneConfig  # noqa: E402
from timemachine.mvgen.step import LossConfig  # noqa: E402

train_multi = load_script("mvgen/train_multi")


# ----------------------------------------------------------------------------- command line and scenes file
def test_the_command_line_needs_a_run_folder_and_a_scenes_file():
    with pytest.raises(SystemExit):
        train_multi.parse_args(["--run-dir", "run"])


def test_the_command_line_defaults_are_the_multi_scene_runs_recipe(tmp_path):
    args = train_multi.parse_args(["--run-dir", str(tmp_path), "--scenes-file", "s.txt"])
    assert (args.lr, args.warmup, args.ema_decay, args.lora_rank) == (1e-4, 100, 0.999, 32)
    assert (args.notre_dame_share, args.old_anchor_share, args.look, args.resume) == (0.15, None, False, False)
    assert (args.date_encoding, args.date_interval) == ("fourier", "draw")
    assert isinstance(args.run_dir, Path) and isinstance(args.scenes_file, Path)


def test_the_command_line_refuses_an_unknown_date_encoding(tmp_path):
    with pytest.raises(SystemExit):
        train_multi.parse_args(["--run-dir", "r", "--scenes-file", "s", "--date-encoding", "decades"])


def test_the_scenes_file_skips_blank_lines_and_comments(tmp_path):
    scenes = tmp_path / "scenes.txt"
    scenes.write_text("# training scenes\n/a/25512_model0_v2\n\n  /b/209_model0  \n   # indented comment\n/c/x\n")
    assert train_multi.read_scene_list(scenes) == [Path("/a/25512_model0_v2"), Path("/b/209_model0"), Path("/c/x")]


def test_an_empty_scenes_file_lists_no_scene(tmp_path):
    (tmp_path / "s.txt").write_text("\n# nothing yet\n")
    assert train_multi.read_scene_list(tmp_path / "s.txt") == []


# ----------------------------------------------------------------------------- sample numbers per rank
def numbers(step, grad_accum, world, rank, n=12):
    return list(islice(train_multi.sample_numbers(step, grad_accum, world, rank), n))


def test_a_single_gpu_trains_on_every_number_in_order():
    assert numbers(0, 1, 1, 0, 5) == [0, 1, 2, 3, 4]


def test_ranks_take_disjoint_numbers_that_together_cover_every_number():
    world = 4
    streams = [numbers(0, 2, world, rank, 25) for rank in range(world)]
    together = sorted(n for stream in streams for n in stream)
    assert together == list(range(100))
    assert all(stream == list(range(rank, 100, world)) for rank, stream in enumerate(streams))


@pytest.mark.parametrize("grad_accum, world", [(1, 1), (2, 1), (1, 4), (3, 2)])
def test_a_resumed_run_continues_each_ranks_stream_where_it_stopped(grad_accum, world):
    step = 5
    for rank in range(world):
        uninterrupted = numbers(0, grad_accum, world, rank, step * grad_accum + 10)
        assert numbers(step, grad_accum, world, rank, 10) == uninterrupted[step * grad_accum:]


def test_rank_generators_are_reproducible_and_differ_by_rank_step_and_seed():
    def first(seed, rank, step):
        return torch.rand(3, generator=train_multi.rank_generator(seed, rank, step))

    assert torch.equal(first(0, 1, 7), first(0, 1, 7))
    assert not torch.equal(first(0, 0, 7), first(0, 1, 7))
    assert not torch.equal(first(0, 0, 7), first(0, 0, 8))
    assert not torch.equal(first(0, 0, 7), first(1, 0, 7))


# ----------------------------------------------------------------------------- the optimiser step
def test_the_warmup_rises_linearly_then_stays_at_one():
    factor = train_multi.warmup_factor(4)
    assert [factor(s) for s in range(6)] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]


def test_no_warmup_is_full_rate_from_the_first_step():
    assert train_multi.warmup_factor(0)(0) == 1.0


def test_the_gradient_clip_waits_for_twenty_norms():
    assert train_multi.clip_limit([1.0] * 19) == float("inf")


def test_the_gradient_clip_is_ten_times_the_median_norm():
    norms = [1.0] * 10 + [3.0] * 11
    assert train_multi.clip_limit(norms) == pytest.approx(30.0)


def params_with_grads(*grads):
    params = []
    for grad in grads:
        p = torch.nn.Parameter(torch.zeros(np.shape(grad) if grad is not None else (2,)))
        p.grad = None if grad is None else torch.tensor(grad, dtype=torch.float32)
        params.append(p)
    return params


def test_on_one_gpu_gradients_are_left_alone_and_a_missing_one_stays_missing(monkeypatch):
    monkeypatch.setattr(train_multi.dist, "all_reduce", lambda tensor: pytest.fail("no collective on one GPU"))
    params = params_with_grads([1.0, 2.0], None)
    train_multi.average_gradients(params, world=1, on_cpu=False)
    assert params[0].grad.tolist() == [1.0, 2.0] and params[1].grad is None      # the optimiser skips it


def test_gradients_are_averaged_over_ranks_and_put_back_in_their_shapes(monkeypatch):
    # A stand-in all-reduce: the other rank's gradients are 10 x this rank's, so the sum is 11 x.
    seen = []

    def all_reduce(tensor):
        seen.append(tensor.clone())
        tensor.mul_(11.0)

    monkeypatch.setattr(train_multi.dist, "all_reduce", all_reduce)
    params = params_with_grads([[1.0, 2.0], [3.0, 4.0]], [5.0], None)
    train_multi.average_gradients(params, world=2, on_cpu=False)
    assert seen[0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 0.0, 0.0]       # one flat all-reduce
    assert params[0].grad.tolist() == [[5.5, 11.0], [16.5, 22.0]]
    assert params[1].grad.tolist() == [27.5] and params[2].grad.tolist() == [0.0, 0.0]


@pytest.fixture
def gloo(tmp_path):
    """A one-process gloo group (all-reduce of one rank is the identity)."""
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    yield
    dist.destroy_process_group()


@pytest.mark.parametrize("on_cpu", [False, True])
def test_all_reduce_mean_divides_the_sum_by_the_number_of_ranks(gloo, on_cpu):
    flat = torch.tensor([2.0, 4.0])
    out = train_multi.all_reduce_mean(flat, world=2, on_cpu=on_cpu)
    assert out.tolist() == [1.0, 2.0] and out.device == flat.device


def test_ranks_weights_agree_within_a_relative_tolerance():
    assert train_multi.weights_agree(1000.0, [1000.0, 1000.5])
    assert not train_multi.weights_agree(1000.0, [1000.0, 1002.0])


def test_small_weight_checksums_are_compared_with_an_absolute_tolerance():
    assert train_multi.weights_agree(0.0, [0.0009])
    assert not train_multi.weights_agree(0.0, [0.002])


# ----------------------------------------------------------------------------- --init-from and the checkpoint record
def test_a_checkpoint_of_the_same_adapters_can_start_the_run():
    finetune = FinetuneConfig(lora_rank=32, lora_targets=train_multi.LORA_TARGETS, look=True)
    source = {"lora_rank": 32, "lora_targets": list(train_multi.LORA_TARGETS), "look": True}
    assert train_multi.init_differences(source, finetune) == []


def test_a_checkpoint_of_other_adapters_is_named_setting_by_setting():
    finetune = FinetuneConfig(lora_rank=32, lora_targets=train_multi.LORA_TARGETS, look=True)
    source = {"lora_rank": 16, "lora_targets": list(train_multi.LORA_TARGETS), "look": True}
    differing = train_multi.init_differences(source, finetune)
    assert any(d.startswith("lora_rank: 16 -> 32") for d in differing)
    assert all("look" not in d.split(":")[0] for d in differing)


def test_a_checkpoint_of_another_date_encoding_cannot_start_a_knot_run():
    knots = FinetuneConfig(date_encoding="knots")
    assert any(d.startswith("date_encoding") for d in train_multi.init_differences({}, knots))


def test_the_checkpoint_record_has_what_render_reads_for_a_multi_scene_checkpoint(tmp_path):
    args = Namespace(run_dir=tmp_path, lr=1e-4, look=True)
    mixture = SimpleNamespace(names=["25512_model0_v2", "209_model0"], shares=np.array([0.15, 0.85]),
                              sampling=SimpleNamespace(n_ref=3), resolution=512)
    loss = LossConfig(precision="bf16")
    record = train_multi.checkpoint_record(args, mixture, loss, world=4)
    assert record["scale"] == "scene" and record["scale_factor"] is None
    assert record["train_config"]["multi_scene"] is True
    assert record["train_config"]["sampling"] == {"n_ref": 3} and record["train_config"]["resolution"] == 512
    assert record["train_config"]["loss"]["precision"] == "bf16"
    assert record["scenes"] == mixture.names and record["shares"] == [0.15, 0.85] and record["world_size"] == 4
    assert record["train_args"] == {"run_dir": str(tmp_path), "lr": "0.0001", "look": "True"}


def test_numbered_samples_come_from_the_mixture_by_number():
    mixture = {5: "five", 9: "nine"}
    dataset = train_multi.Numbered(mixture)
    assert dataset[9] == "nine" and len(dataset) == 2 ** 62


# ----------------------------------------------------------------------------- main, on stand-ins
# The training loop itself, a few steps on CPU: the released model is the stand-in of tests/test_mvgen_trainer.py,
# the scenes are its 24-view folders (one named as the Notre-Dame folder, so the probes run), and the two CUDA
# calls of the loop are replaced. One process, so no collective runs.
@pytest.fixture
def multi_run(tmp_path, monkeypatch):
    from functools import partial

    from tests.test_mvgen_trainer import SIZE, tiny_model, write_folder
    from timemachine.mvgen.multiscene import SceneMixture

    scenes = [write_folder(tmp_path / "scenes" / train_multi.NOTRE_DAME, size=SIZE),
              write_folder(tmp_path / "scenes" / "209_model0", size=SIZE)]
    scenes_file = tmp_path / "scenes.txt"
    scenes_file.write_text("# test scenes\n" + "".join(f"{s}\n" for s in scenes))
    monkeypatch.setattr(train_multi, "load_mvgen", lambda model_dir, device: tiny_model())
    monkeypatch.setattr(train_multi, "assert_exact_matmul", lambda: None)
    monkeypatch.setattr(train_multi, "SceneMixture", partial(SceneMixture, resolution=SIZE))
    monkeypatch.setattr(train_multi.torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(train_multi.torch.cuda, "max_memory_allocated", lambda device=None: 0)
    for name in ("WORLD_SIZE", "RANK", "LOCAL_RANK", "DTM_DDP_SAME_GPU"):
        monkeypatch.delenv(name, raising=False)
    run = SimpleNamespace(run_dir=tmp_path / "run")         # the run folder of the next main(); tests may change it

    def main(*extra: str) -> None:
        monkeypatch.setattr(sys, "argv", ["train_multi.py", "--run-dir", str(run.run_dir), "--scenes-file", str(scenes_file),
                                          "--lora-rank", "2", "--num-workers", "0", "--warmup", "1",
                                          "--log-every", "2", "--probe-every", "2", "--probe-samples", "2",
                                          "--save-every", "2", "--latest-every", "1", *extra])
        train_multi.main()

    run.main = main
    return run


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_main_trains_logs_probes_and_saves_checkpoints(multi_run, capsys):
    multi_run.main("--steps", "4")
    log = read_jsonl(multi_run.run_dir / "log.jsonl")
    assert [r["step"] for r in log if "probe" not in r] == [2, 4]
    assert all(np.isfinite(r["loss"]) for r in log if "probe" not in r)
    assert [r["step"] for r in log if r.get("probe") == "nd_train"] == [0, 2, 4]
    checkpoints = multi_run.run_dir / "checkpoints"
    assert sorted(p.name for p in checkpoints.iterdir()) == ["latest.pt", "step_000002.pt", "step_000004.pt"]
    latest = torch.load(checkpoints / "latest.pt", map_location="cpu", weights_only=False)
    assert latest["step"] == 4 and {"optimizer", "lr_scheduler", "raw_trainable", "ema_updates"} <= set(latest)
    config = json.loads((multi_run.run_dir / "config.json").read_text())
    assert config["scenes"] == [train_multi.NOTRE_DAME, "209_model0"] and config["train_config"]["multi_scene"]
    assert config["shares"][0] == pytest.approx(0.15)
    assert "[multi] 2 scenes" in capsys.readouterr().out


def test_main_resumes_from_the_latest_checkpoint(multi_run, capsys):
    multi_run.main("--steps", "2")
    multi_run.main("--steps", "4", "--resume")
    log = read_jsonl(multi_run.run_dir / "log.jsonl")
    assert [r["step"] for r in log if "probe" not in r] == [2, 4]          # no step trained twice
    assert "resumed from" in capsys.readouterr().out
    latest = torch.load(multi_run.run_dir / "checkpoints" / "latest.pt", map_location="cpu", weights_only=False)
    assert latest["step"] == 4


def test_main_starts_from_another_runs_weights_at_step_zero(multi_run, tmp_path, capsys):
    multi_run.main("--steps", "2")
    source = multi_run.run_dir / "checkpoints" / "step_000002.pt"
    multi_run.run_dir = tmp_path / "forked"
    multi_run.main("--steps", "2", "--init-from", str(source))
    assert "starting at step 0 from" in capsys.readouterr().out
    log = read_jsonl(tmp_path / "forked" / "log.jsonl")
    assert [r["step"] for r in log if "probe" not in r] == [2]


def test_main_refuses_to_start_from_weights_of_other_adapters(multi_run, tmp_path):
    multi_run.main("--steps", "2")
    source = multi_run.run_dir / "checkpoints" / "step_000002.pt"
    multi_run.run_dir = tmp_path / "other"
    with pytest.raises(SystemExit, match="lora_rank: 2 -> 4"):
        multi_run.main("--steps", "2", "--init-from", str(source), "--lora-rank", "4")
