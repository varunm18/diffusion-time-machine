#!/usr/bin/env python
"""A DENSE Neural Scene Chronology scene for Notre-Dame: every photo our model trained on, tested on held-out ones.

The sparse benchmark (``benchmark_to_nsc.py``) gives NSC the same 3 photos our model gets. Here NSC gets its natural
setting instead: all of the scene's usable photos that ms1 did NOT hold out (``SceneMixture``'s hold-out by
component, ``LOOK1_HOLDOUT``, recomputed here exactly), with their COLMAP cameras and capture dates. It is tested on
the held-out photos that our Notre-Dame evaluation scores (``eval_look1/<run>/results.json``: every set's scored
targets, each photo once), so NSC and our renders can be scored on the same unseen photos.

Every photo is the same 512 x 512 crop our model sees (``timemachine.data.dataset.load_view``, which also undistorts),
with the crop's intrinsics and the camera scaled by the scene's scale factor. Writes, under ``<workspace>``:

* ``chronology/<name>/dense/images/<YYYY-MM-DD>_<row>.jpg``, ``semantic_maps/``, ``annots/cam_dict.json`` (training
  photos first, so their embeddings are rows 0..n_train-1; ``--to-npy``, run with NSC's Python, writes the
  ``cam_dict.npy`` NSC reads), ``annots/train.txt``, ``annots/test.txt``,
  ``dense/meshed-poisson-clean.ply`` (2nd-98th percentile box of the points the training photos observe);
* ``configs/<name>.yaml`` (NSC's ``5pointz.yaml`` with the scene's date range and ``--iters`` iterations);
* ``chronology/<name>/test_rows.json``: the view-table row of every test image, in ``test.txt`` order.

    .venv/bin/python scripts/nsc/scene_to_nsc.py --workspace data/benchmark/nsc/nsc_ws \\
        --eval data/experiments/mvgen/eval_look1/ms1_step220000/results.json --iters 120000
    external/NeuSC/.venv/bin/python scripts/nsc/scene_to_nsc.py --workspace data/benchmark/nsc/nsc_ws --eval x --to-npy
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
import unicodedata
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_to_nsc import NSC, as_date, near_far, segmentation, write_ply  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def cam_dict_to_npy(scene_dir: Path) -> None:
    """``annots/cam_dict.json`` -> ``annots/cam_dict.npy`` as NSC reads it. Run with NSC's own Python: a pickle
    written by numpy 2 (our environment) does not load under NSC's numpy 1.23."""
    stored = json.loads((scene_dir / "annots" / "cam_dict.json").read_text())
    cams = {int(k): {**v, "ext": np.array(v["ext"]), "ixt": np.array(v["ixt"]), "near_far": np.array(v["near_far"])}
            for k, v in stored.items()}
    np.save(scene_dir / "annots" / "cam_dict.npy", cams)
    print(f"wrote {scene_dir / 'annots' / 'cam_dict.npy'} ({len(cams)} cameras)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=REPO / "data" / "datasets" / "25512_model0_v2")
    p.add_argument("--eval", type=Path, required=True, help="an eval_dates.py results.json (its scored targets)")
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--name", default="notre_dame_dense")
    p.add_argument("--iters", type=int, default=120000)
    p.add_argument("--to-npy", action="store_true", help="only convert cam_dict.json to .npy (in NSC's Python)")
    args = p.parse_args()
    if args.to_npy:
        cam_dict_to_npy(args.workspace / "chronology" / args.name)
        return
    from timemachine.data.dataset import load_view
    from timemachine.data.holdout import HoldoutConfig
    from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig
    from timemachine.mvgen.multiscene import LOOK1_HOLDOUT, scene_edges

    folder = args.dataset
    config = replace(ViewSamplingConfig(), period_edges=scene_edges(folder))
    scene = MVGenScene(folder, config, require_depth=True, scale="scene")
    held = scene.holdout_rows(HoldoutConfig(**{**LOOK1_HOLDOUT, "era_edges": config.period_edges}))
    held_mask = np.zeros(len(scene.views), dtype=bool)
    held_mask[held] = True
    train_rows = np.flatnonzero(scene.usable & ~held_mask)
    sets = json.loads(args.eval.read_text())["sets"]
    test_rows = sorted({int(r) for s in sets for r, ok in zip(s["rows"][s["n_ref"]:], s["scored"]) if ok})
    leaked = [r for r in test_rows if not held_mask[r]]
    if leaked:
        raise SystemExit(f"test rows not held out by ms1: {leaked}")
    print(f"{len(train_rows)} training photos (usable, not held out; {int(held_mask.sum())} held out), "
          f"{len(test_rows)} test photos")

    scene_dir = args.workspace / "chronology" / args.name
    for sub in ("dense/images", "semantic_maps", "annots"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)
    factor = scene.scale_factor
    sparse = np.load(folder / "sparse_points.npz")
    names = {unicodedata.normalize("NFC", Path(str(k)).name): i for i, k in enumerate(sparse["view_names"])}
    seen = set()
    for key in scene.views.file_key.iloc[train_rows]:
        key = unicodedata.normalize("NFC", key)
        if key in names:
            i = names[key]
            seen.update(sparse["view_pid"][sparse["view_starts"][i]:sparse["view_starts"][i + 1]].tolist())
    print(f"{len(seen)} COLMAP points seen by the training photos")
    ids = sparse["p3d_ids"]
    xyz = sparse["p3d_xyz"][np.isin(ids, np.fromiter(seen, dtype=ids.dtype))] * factor
    lo, hi = np.percentile(xyz, 2, axis=0), np.percentile(xyz, 98, axis=0)
    write_ply(scene_dir / "dense" / "meshed-poisson-clean.ply", xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)])

    cam_dict, train, test = {}, [], []
    for j, row in enumerate(list(train_rows) + test_rows):
        view = next(scene.views.iloc[[row]].itertuples())
        image, K = load_view(view, 512)
        stem = f"{as_date(float(view.date_mid)).isoformat()}_{row:05d}"
        rgb = ((image.permute(1, 2, 0).numpy() + 1) * 127.5).round().clip(0, 255).astype(np.uint8)
        Image.fromarray(rgb).save(scene_dir / "dense" / "images" / f"{stem}.jpg", quality=97)
        np.savez_compressed(scene_dir / "semantic_maps" / f"{stem}.npz", segmentation(folder, view.file_key))
        c2w = scene.c2ws[row].copy()
        c2w[:3, 3] *= factor
        w2c = np.linalg.inv(c2w)
        K = np.asarray(K, dtype=np.float64)
        cam_dict[j] = {"img_path": f"{stem}.jpg", "ext": w2c.tolist(), "ixt": K.tolist(),
                       "near_far": list(near_far(xyz, w2c, K)), "h": 512, "w": 512}
        (train if j < len(train_rows) else test).append(f"{stem}.jpg")
    (scene_dir / "annots" / "cam_dict.json").write_text(json.dumps(cam_dict))
    (scene_dir / "annots" / "train.txt").write_text("\n".join(train) + "\n")
    (scene_dir / "annots" / "test.txt").write_text("\n".join(test) + "\n")
    (scene_dir / "test_rows.json").write_text(json.dumps({"n_train": len(train_rows), "test_rows": test_rows}))

    dates = scene.dates[np.concatenate([train_rows, test_rows])]
    first, last = as_date(float(dates.min())), as_date(float(dates.max())) + datetime.timedelta(days=1)
    cfg = yaml.safe_load((NSC / "configs" / "exps" / "nsc" / "5pointz.yaml").read_text())
    # NSC restarts its data loader every "epoch" (about 2.5 minutes with ~1,000 photos), so epochs are made 5,000
    # iterations long; the learning-rate decay, counted in epochs, is rescaled to stay the same per iteration.
    ep_iter = 5000
    cfg.update(scene=args.name, exp_name="dense", start_date=[first.year, first.month, first.day],
               end_date=[last.year, last.month, last.day], ep_iter=ep_iter, save_ep=2, save_latest_ep=1)
    cfg["train"]["epoch"] = max(1, args.iters // ep_iter)
    cfg["train"]["scheduler"]["decay_epochs"] = cfg["train"]["scheduler"]["decay_epochs"] * 1000 // ep_iter
    cfg["test_dataset"].update(ann_file="test.txt", input_ratio=1.0, input_sample=[0, -1, 1])
    cfg["train_dataset"].update(ann_file="train.txt")
    (args.workspace / "configs").mkdir(parents=True, exist_ok=True)
    (args.workspace / "configs" / f"{args.name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"wrote {scene_dir} and {args.workspace / 'configs' / (args.name + '.yaml')}: dates {first} to {last}")


if __name__ == "__main__":
    main()
