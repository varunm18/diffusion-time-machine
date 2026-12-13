"""Unit tests for ``scripts/data/pose_with_vggt.py`` (pose old photos with VGGT-Omega against a COLMAP model).

Covered: ``view_c2ws`` (COLMAP world-to-camera columns to camera-to-world matrices); the DINOv2 embedding
cache ``load_or_compute_embeddings`` (first run embeds each file once and writes the cache, later runs embed
only new files, a full cache embeds nothing); and ``main`` in both modes: the required arguments, which views
are queries and anchors (COLMAP poses only; old = before ``--before``, anchors from 2000 on), the registration
settings and checkpoint passed on, retrieval embeddings in query / anchor order or none with
``--no-retrieval``, the files written (batches CSV, COLMAP-style poses with NaN for unplaced queries,
summary JSON without the checkpoint in eval mode, merged view rows in register mode) and the ``--tag``
suffix. VGGT-Omega, DINOv2, the registration itself, downloads and the candidate search are fakes; the
error evaluation is the real ``timemachine.posing.register`` code. No GPU, no network.

Runs in the core environment (``.venv``).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import pytest

from tests.helpers import load_script
from timemachine.config import DataPaths
from timemachine.data.cameras import colmap_to_c2w

vggt = load_script("data/pose_with_vggt")

SID, MODEL = 25512, 0


def quat_z(degrees: float) -> list[float]:
    """(w, x, y, z) of a rotation about the z axis."""
    half = np.radians(degrees) / 2
    return [np.cos(half), 0.0, 0.0, np.sin(half)]


def views_table() -> pd.DataFrame:
    """Six COLMAP views (two old, one 1985, three modern) and one earlier VGGT registration."""
    rows = []
    for i, (key, date, source) in enumerate([
        ("old_a", 1900.0, "megascenes_colmap"), ("old_b", 1950.0, "megascenes_colmap"),
        ("mid", 1985.0, "megascenes_colmap"), ("new_a", 2001.0, "megascenes_colmap"),
        ("new_b", 2010.0, "megascenes_colmap"), ("new_c", 2020.0, "megascenes_colmap"),
        ("vggt_old", 1920.0, "vggt_omega"),
    ]):
        qw, qx, qy, qz = quat_z(20.0 * i)
        rows.append({"file_key": key, "date_mid": date, "medium": "photograph", "pose_source": source,
                     "image_path": f"/img/{key}.jpg", "qw": qw, "qx": qx, "qy": qy, "qz": qz,
                     "tx": float(i), "ty": -1.0, "tz": 2.0 * i})
    return pd.DataFrame(rows)


class FakeDescriptor:
    """DINOv2 stand-in: a distinct unit vector per image path; records every batch it embeds."""

    calls: list[list[str]] = []

    def embed(self, paths):
        FakeDescriptor.calls.append(list(paths))
        return [np.array([len(p), sum(map(ord, p)) % 97, 1.0]) for p in paths]


class World:
    def __init__(self, paths: DataPaths):
        self.paths = paths
        self.runner_checkpoint = "unset"
        self.register_args = None
        self.truth = {row.image_path: c2w for row, c2w in zip(views_table().itertuples(), vggt.view_c2ws(views_table()))}

    def runner(self, checkpoint):
        self.runner_checkpoint = checkpoint
        return type("Runner", (), {"predict": "predict-fn"})()

    def register_images(self, predict, query_paths, anchor_paths, anchor_c2ws, config, query_emb, anchor_emb):
        self.register_args = dict(predict=predict, queries=query_paths, anchors=anchor_paths,
                                  anchor_c2ws=anchor_c2ws, config=config, query_emb=query_emb, anchor_emb=anchor_emb)
        # the first query is placed exactly at its COLMAP pose, the others never
        c2ws = [self.truth.get(query_paths[0], np.eye(4))] + [None] * (len(query_paths) - 1)
        results = pd.DataFrame({"query": range(len(query_paths)), "c2w": c2ws,
                                "focal": [500.0] + [np.nan] * (len(query_paths) - 1)})
        return results, pd.DataFrame({"used": [True, False], "n_inliers": [7, 3]})


@pytest.fixture
def world(tmp_path, monkeypatch):
    paths = DataPaths(tmp_path)
    paths.dataset_dir(SID, MODEL).mkdir(parents=True)
    views_table().to_parquet(paths.dataset_dir(SID, MODEL) / "views.parquet")
    w = World(paths)
    FakeDescriptor.calls = []
    monkeypatch.setattr(vggt, "DataPaths", lambda: paths)
    monkeypatch.setattr(vggt, "GlobalDescriptor", FakeDescriptor)
    monkeypatch.setattr(vggt, "VGGTOmegaRunner", w.runner)
    monkeypatch.setattr(vggt, "register_images", w.register_images)
    return w


def run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["pose_with_vggt.py", "--scene", str(SID), "--model", str(MODEL), *argv])
    vggt.main()


# --- view_c2ws --------------------------------------------------------------------------------------------------
def test_view_c2ws_of_an_unrotated_camera_puts_its_centre_at_minus_t():
    views = pd.DataFrame({"qw": [1.0], "qx": [0.0], "qy": [0.0], "qz": [0.0], "tx": [1.0], "ty": [2.0], "tz": [3.0]})
    c2w = vggt.view_c2ws(views)
    assert c2w.shape == (1, 4, 4)
    np.testing.assert_allclose(c2w[0, :3, 3], [-1.0, -2.0, -3.0])
    np.testing.assert_allclose(c2w[0, :3, :3], np.eye(3))


def test_view_c2ws_inverts_the_world_to_camera_rotation():
    views = pd.DataFrame([dict(zip(("qw", "qx", "qy", "qz"), quat_z(90.0)), tx=1.0, ty=0.0, tz=0.0)])
    c2w = vggt.view_c2ws(views)[0]
    R_w2c = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(c2w[:3, :3], R_w2c.T, atol=1e-12)
    np.testing.assert_allclose(c2w[:3, 3], -R_w2c.T @ [1.0, 0.0, 0.0], atol=1e-12)


# --- load_or_compute_embeddings ---------------------------------------------------------------------------------
def test_embeddings_are_computed_once_per_file_and_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(vggt, "GlobalDescriptor", FakeDescriptor)
    FakeDescriptor.calls = []
    images = pd.DataFrame({"file_key": ["a", "b", "a"], "image_path": ["/a.jpg", "/b.jpg", "/a.jpg"]})
    emb = vggt.load_or_compute_embeddings(tmp_path / "emb.npz", images)
    assert FakeDescriptor.calls == [["/a.jpg", "/b.jpg"]]
    assert sorted(emb) == ["a", "b"]
    assert sorted(np.load(tmp_path / "emb.npz").files) == ["a", "b"]


def test_only_files_missing_from_the_cache_are_embedded(tmp_path, monkeypatch):
    monkeypatch.setattr(vggt, "GlobalDescriptor", FakeDescriptor)
    FakeDescriptor.calls = []
    np.savez(tmp_path / "emb.npz", a=np.array([9.0, 9.0, 9.0]))
    images = pd.DataFrame({"file_key": ["a", "c"], "image_path": ["/a.jpg", "/c.jpg"]})
    emb = vggt.load_or_compute_embeddings(tmp_path / "emb.npz", images)
    assert FakeDescriptor.calls == [["/c.jpg"]]
    np.testing.assert_array_equal(emb["a"], [9.0, 9.0, 9.0])          # the cached vector is kept
    assert sorted(np.load(tmp_path / "emb.npz").files) == ["a", "c"]


def test_a_full_cache_embeds_nothing(tmp_path, monkeypatch):
    def no_descriptor():
        raise AssertionError("DINOv2 must not be loaded when every file is cached")

    monkeypatch.setattr(vggt, "GlobalDescriptor", no_descriptor)
    np.savez(tmp_path / "emb.npz", a=np.ones(3))
    emb = vggt.load_or_compute_embeddings(tmp_path / "emb.npz", pd.DataFrame({"file_key": ["a"], "image_path": ["/a"]}))
    assert list(emb) == ["a"]


# --- main: arguments -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("missing", ["--scene", "--model", "--mode"])
def test_scene_model_and_mode_are_required(monkeypatch, missing):
    argv = {"--scene": "1", "--model": "0", "--mode": "eval"}
    argv.pop(missing)
    monkeypatch.setattr(sys, "argv", ["pose_with_vggt.py", *[x for kv in argv.items() for x in kv]])
    with pytest.raises(SystemExit):
        vggt.main()


def test_an_unknown_mode_is_rejected(world, monkeypatch):
    with pytest.raises(SystemExit):
        run(monkeypatch, "--mode", "train")


# --- main: eval mode -------------------------------------------------------------------------------------------
def test_eval_queries_are_old_colmap_views_and_anchors_modern_colmap_views(world, monkeypatch):
    run(monkeypatch, "--mode", "eval", "--no-retrieval")
    assert world.register_args["queries"] == ["/img/old_a.jpg", "/img/old_b.jpg"]
    assert world.register_args["anchors"] == ["/img/new_a.jpg", "/img/new_b.jpg", "/img/new_c.jpg"]
    assert world.register_args["anchor_c2ws"].shape == (3, 4, 4)


def test_before_moves_the_old_threshold(world, monkeypatch):
    run(monkeypatch, "--mode", "eval", "--no-retrieval", "--before", "1990")
    assert world.register_args["queries"] == ["/img/old_a.jpg", "/img/old_b.jpg", "/img/mid.jpg"]


def test_the_registration_settings_and_checkpoint_come_from_the_command_line(world, monkeypatch, tmp_path):
    run(monkeypatch, "--mode", "eval", "--no-retrieval", "--queries-per-batch", "4", "--anchors-per-batch", "10",
        "--repeats", "2", "--alignment", "centers", "--center-threshold", "0.3", "--seed", "7",
        "--checkpoint", str(tmp_path / "ckpt.pt"))
    config = world.register_args["config"]
    assert (config.queries_per_batch, config.anchors_per_batch, config.repeats) == (4, 10, 2)
    assert (config.alignment, config.center_threshold, config.seed) == ("centers", 0.3, 7)
    assert world.runner_checkpoint == tmp_path / "ckpt.pt"
    assert world.register_args["predict"] == "predict-fn"


def test_no_retrieval_passes_no_embeddings(world, monkeypatch):
    run(monkeypatch, "--mode", "eval", "--no-retrieval")
    assert world.register_args["query_emb"] is None and world.register_args["anchor_emb"] is None
    assert FakeDescriptor.calls == []


def test_retrieval_embeddings_follow_the_query_and_anchor_order(world, monkeypatch):
    run(monkeypatch, "--mode", "eval")
    embedded = FakeDescriptor.calls[0]
    assert set(embedded) == {"/img/old_a.jpg", "/img/old_b.jpg", "/img/new_a.jpg", "/img/new_b.jpg", "/img/new_c.jpg"}
    vectors = dict(zip(embedded, FakeDescriptor().embed(embedded)))
    np.testing.assert_array_equal(world.register_args["query_emb"],
                                  np.stack([vectors["/img/old_a.jpg"], vectors["/img/old_b.jpg"]]))
    np.testing.assert_array_equal(world.register_args["anchor_emb"][2], vectors["/img/new_c.jpg"])
    assert (world.paths.posing_dir(SID, MODEL) / "dinov2_embeddings.npz").exists()


def test_eval_poses_are_stored_colmap_style_with_nan_for_unplaced_queries(world, monkeypatch):
    run(monkeypatch, "--mode", "eval", "--no-retrieval")
    poses = pd.read_parquet(world.paths.posing_dir(SID, MODEL) / "eval_poses.parquet")
    truth = views_table().set_index("file_key")
    assert poses["file_key"].tolist() == ["old_a", "old_b"]
    assert "c2w" not in poses and set(poses["pose_source"]) == {"vggt_omega"}
    placed = poses.iloc[0]
    q, q_true = placed[["qw", "qx", "qy", "qz"]].to_numpy(float), truth.loc["old_a", ["qw", "qx", "qy", "qz"]].to_numpy(float)
    assert abs(np.dot(q, q_true)) == pytest.approx(1.0)                # same rotation (up to the quaternion sign)
    np.testing.assert_allclose(placed[["tx", "ty", "tz"]].to_numpy(float),
                               truth.loc["old_a", ["tx", "ty", "tz"]].to_numpy(float), atol=1e-9)
    assert poses.iloc[1][["qw", "qx", "qy", "qz", "tx", "ty", "tz"]].isna().all()


def test_eval_writes_a_summary_of_errors_without_the_checkpoint(world, monkeypatch, tmp_path):
    run(monkeypatch, "--mode", "eval", "--no-retrieval", "--checkpoint", str(tmp_path / "ckpt.pt"))
    summary = json.loads((world.paths.posing_dir(SID, MODEL) / "eval_summary.json").read_text())
    assert summary["n_queries"] == 2 and summary["placed"] == 0.5
    assert summary["rot_err_median_deg"] == pytest.approx(0.0, abs=1e-6)
    assert "checkpoint" not in summary["config"] and summary["config"]["mode"] == "eval"


def test_the_tag_is_appended_to_every_output_name(world, monkeypatch):
    run(monkeypatch, "--mode", "eval", "--no-retrieval", "--tag", "t1")
    out = world.paths.posing_dir(SID, MODEL)
    assert sorted(p.name for p in out.iterdir()) == ["eval_t1_batches.csv", "eval_t1_poses.parquet",
                                                     "eval_t1_summary.json"]
    assert pd.read_csv(out / "eval_t1_batches.csv")["n_inliers"].tolist() == [7, 3]


# --- main: register mode ---------------------------------------------------------------------------------------
def test_register_poses_downloaded_unposed_candidates_and_writes_view_rows(world, monkeypatch):
    seen = {}
    candidates = pd.DataFrame({"file_key": ["cand_1", "cand_2"], "date_mid": [1910.0, 1930.0],
                               "medium": ["photograph", "postcard"]})

    def unposed(paths, scene, model, before):
        seen["unposed"] = (scene, model, before)
        return candidates

    def download(bucket, paths, queries):
        seen["download"] = queries["file_key"].tolist()
        return queries.assign(image_path=[f"/dl/{k}.jpg" for k in queries["file_key"]]).iloc[::-1]

    def to_views(queries, table, model):
        seen["to_views"] = (queries["file_key"].tolist(), table["file_key"].tolist(), model)
        return table[["file_key", "qw", "tx"]].assign(model=model)

    monkeypatch.setattr(vggt, "unposed_candidates", unposed)
    monkeypatch.setattr(vggt, "download_view_images", download)
    monkeypatch.setattr(vggt, "MegaScenesBucket", lambda: "bucket")
    monkeypatch.setattr(vggt, "registered_to_views", to_views)
    monkeypatch.setattr(vggt, "confident_registrations", lambda v: v.head(1))
    run(monkeypatch, "--mode", "register", "--no-retrieval", "--before", "1940")

    out = world.paths.posing_dir(SID, MODEL)
    assert seen["unposed"] == (SID, MODEL, 1940.0)
    assert world.register_args["queries"] == ["/dl/cand_2.jpg", "/dl/cand_1.jpg"]   # download order, re-indexed
    assert seen["to_views"] == (["cand_2", "cand_1"], ["cand_2", "cand_1"], MODEL)
    assert pd.read_parquet(out / "register_views.parquet")["file_key"].tolist() == ["cand_2", "cand_1"]
    assert not (out / "register_summary.json").exists()
