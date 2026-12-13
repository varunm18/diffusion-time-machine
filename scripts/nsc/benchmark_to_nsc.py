#!/usr/bin/env python
"""Turn the benchmark's view sets into Neural Scene Chronology (NSC, Lin et al. CVPR 2023) scenes: same inputs.

NSC (``external/NeuSC``) is fitted per scene to dated photos with COLMAP cameras. Here every benchmark set becomes one
NSC scene trained on ONLY the set's 3 input photos and evaluated at its 5 target cameras and dates, exactly what our
model gets: the same 512 x 512 crops (``benchmark_render.py``'s ``inputs/`` and ``gt/``), intrinsics, world-to-camera
matrices (scene units times the scale factor) and capture dates. Per set, under ``<workspace>/chronology/<set>/``:

* ``dense/images/<YYYY-MM-DD>_r<j>.jpg`` (inputs) and ``<YYYY-MM-DD>_t<j>.jpg`` (targets; NSC reads them for its own
  metrics only, ours are computed by ``benchmark_score.py`` from the PNG ground truth);
* ``semantic_maps/<image>.npz``: ADE20K labels (SegFormer-B2, our ``class_maps.npz``, made on the same 512 crops at
  128 px, upsampled): sky (2) trains NSC's environment map, people (12) and cars (20) are not sampled;
* ``annots/cam_dict.npy`` (inputs first, so the per-image embeddings 0, 1, 2 are the inputs'), ``annots/train.txt``
  (inputs), ``annots/test.txt`` (targets);
* ``dense/meshed-poisson-clean.ply``: the COLMAP points that the set's cameras observe (2nd-98th percentile box);
  NSC uses it only for its scene bounding box (``query_octree`` stays False);
* ``near_far`` of every camera: 0.8 x the 1st and 1.2 x the 99th percentile depth of the scene points in front of it
  and inside its image.

And ``<workspace>/configs/<set>.yaml``: ``configs/exps/nsc/5pointz.yaml`` with the scene, the date range (the set's
earliest and latest dates), ``test.txt`` as test list at full resolution, and ``--iters`` training iterations.

    python scripts/nsc/benchmark_to_nsc.py --root data/benchmark/nsc --workspace data/benchmark/nsc/nsc_ws
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
NSC = REPO / "external" / "NeuSC"


def as_date(year: float) -> datetime.date:
    whole = int(np.floor(year))
    start = datetime.date(whole, 1, 1)
    days = (datetime.date(whole + 1, 1, 1) - start).days
    return start + datetime.timedelta(days=min(days - 1, int((year - whole) * days)))


def write_ply(path: Path, points: np.ndarray) -> None:
    """An ASCII PLY of vertices only (NSC reads it with trimesh, for the vertices' bounding box)."""
    header = f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nend_header\n"
    path.write_text(header + "".join(f"{x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in points))


def segmentation(folder: Path, file_key: str) -> np.ndarray:
    """ADE20K labels of the view's 512 crop, 512 x 512 (nearest upsampling of the stored 128 px map)."""
    with np.load(folder / "class_maps.npz") as stored:
        keys = list(stored["file_keys"])
        labels = stored["labels"][keys.index(file_key)]
    return np.asarray(Image.fromarray(labels).resize((512, 512), Image.NEAREST), dtype=np.uint8)


def near_far(points: np.ndarray, w2c: np.ndarray, K: np.ndarray, size: int = 512) -> tuple[float, float]:
    cam = points @ w2c[:3, :3].T + w2c[:3, 3]
    front = cam[cam[:, 2] > 1e-6]
    uv = front @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    inside = front[(uv[:, 0] >= 0) & (uv[:, 0] < size) & (uv[:, 1] >= 0) & (uv[:, 1] < size)]
    z = (inside if len(inside) >= 50 else front)[:, 2]
    return float(0.8 * np.percentile(z, 1)), float(1.2 * np.percentile(z, 99))


def convert(cams: dict, root: Path, workspace: Path, iters: int) -> str:
    name = Path(cams["set"].replace("/", "__")).name
    scene_dir = workspace / "chronology" / name
    for sub in ("dense/images", "semantic_maps", "annots"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)
    folder, n_ref, scale = Path(cams["dataset"]), cams["n_ref"], cams["scale"]
    sparse = np.load(folder / "sparse_points.npz")
    names = list(sparse["view_names"])
    seen = set()
    for key in cams["file_keys"]:              # the points the set's views observe
        if key in names:
            i = names.index(key)
            seen.update(sparse["view_pid"][sparse["view_starts"][i]:sparse["view_starts"][i + 1]].tolist())
    ids = sparse["p3d_ids"]
    xyz = sparse["p3d_xyz"][np.isin(ids, np.fromiter(seen, dtype=ids.dtype))] if seen else sparse["p3d_xyz"]
    xyz = xyz * scale
    lo, hi = np.percentile(xyz, 2, axis=0), np.percentile(xyz, 98, axis=0)
    box = xyz[np.all((xyz >= lo) & (xyz <= hi), axis=1)]
    write_ply(scene_dir / "dense" / "meshed-poisson-clean.ply", box)
    cam_dict, train, test = {}, [], []
    for j, (date, key) in enumerate(zip(cams["dates"], cams["file_keys"])):
        is_ref = j < n_ref
        stem = f"{as_date(date).isoformat()}_{'r' if is_ref else 't'}{j if is_ref else j - n_ref}"
        src = root / ("inputs" if is_ref else "gt") / cams["set"].replace("/", "__") / (
            f"r{j}.png" if is_ref else f"t{j - n_ref}.png")
        Image.open(src).convert("RGB").save(scene_dir / "dense" / "images" / f"{stem}.jpg", quality=97)
        np.savez_compressed(scene_dir / "semantic_maps" / f"{stem}.npz", segmentation(folder, key))
        K, w2c = np.asarray(cams["K"][j], dtype=np.float64), np.asarray(cams["w2c"][j], dtype=np.float64)
        cam_dict[j] = {"img_path": f"{stem}.jpg", "ext": w2c, "ixt": K, "near_far": np.array(near_far(xyz, w2c, K)),
                       "h": 512, "w": 512}
        (train if is_ref else test).append(f"{stem}.jpg")
    np.save(scene_dir / "annots" / "cam_dict.npy", cam_dict)
    (scene_dir / "annots" / "train.txt").write_text("\n".join(train) + "\n")
    (scene_dir / "annots" / "test.txt").write_text("\n".join(test) + "\n")
    config = yaml.safe_load((NSC / "configs" / "exps" / "nsc" / "5pointz.yaml").read_text())
    first, last = as_date(min(cams["dates"])), as_date(max(cams["dates"])) + datetime.timedelta(days=1)
    config.update(scene=name, exp_name="sparse3", start_date=[first.year, first.month, first.day],
                  end_date=[last.year, last.month, last.day], ep_iter=1000, save_ep=max(1, iters // 1000),
                  save_latest_ep=max(1, iters // 4000))
    config["train"]["epoch"] = max(1, iters // 1000)
    config["test_dataset"].update(ann_file="test.txt", input_ratio=1.0, input_sample=[0, -1, 1])
    config["train_dataset"].update(ann_file="train.txt")
    (workspace / "configs").mkdir(parents=True, exist_ok=True)
    (workspace / "configs" / f"{name}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return name


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="benchmark_render.py's output folder")
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--iters", type=int, default=20000)
    args = p.parse_args()
    args.workspace.mkdir(parents=True, exist_ok=True)
    names = [convert(json.loads(f.read_text()), args.root, args.workspace, args.iters)
             for f in sorted((args.root / "cameras").glob("*.json"))]
    (args.workspace / "scenes.txt").write_text("\n".join(names) + "\n")
    print(f"{len(names)} NSC scenes in {args.workspace}: {names}")


if __name__ == "__main__":
    main()
