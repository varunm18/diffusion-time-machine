#!/usr/bin/env python
"""Append the old photos we posed ourselves (``scripts/data/pose_old_photos.py``) to a scene folder.

The folder is one ``scripts/mvgen/build_scene.py`` built from the same COLMAP model the photos were posed against.
Each posed photo becomes a view (``pose_source = "loftr_pnp"``): its pose, a pinhole camera with the estimated focal
length (principal point at the centre, no distortion) at the size of its harvested image, its dates and medium from
``data/iconic/<scene>/old_photos.parquet``, and color statistics. Its PnP inliers are real observations of the model's
3D points, so they join ``sparse_points.npz`` like a COLMAP view's, and ``covisibility.npy`` is recomputed: the view
then gets a depth scale (``prepare_depth.py``) and co-visible partners like any other.

Left out: photos already in the table (COLMAP registered them), stereo cards (``likely_stereo_cards``), and the keys
listed in ``--exclude`` (one per line; e.g. photos whose pose looked wrong on the check sheet). Rows are only appended,
so depth already computed for the folder stays valid. Runs in ``.venv``:

    .venv/bin/python scripts/iconic/add_posed_views.py --scene-dir <datasets_iconic>/537_model0 \\
        --poses data/posing/pnp2_537 --place-dir data/iconic/537
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from timemachine.analysis.census import assign_era
from timemachine.data.images import MONOCHROME_CHROMA, color_stats
from timemachine.data.views import likely_stereo_cards

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "mvgen"))
from build_dataset import shared_point_counts, write_together  # noqa: E402

POSE_SOURCE = "loftr_pnp"


def load_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def new_rows(poses: pd.DataFrame, old: pd.DataFrame, place_dir: Path, template: pd.DataFrame) -> pd.DataFrame:
    """One view-table row per posed photo, with the table's columns and dtypes."""
    rows = []
    for p in poses.itertuples():
        o = old.loc[p.key]
        image_path = (place_dir / o.image).resolve()
        with Image.open(image_path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        w, h = image.size
        scale = w / p.width                         # the pose was solved on the image shrunk to the posing side
        stats = color_stats(image)
        rows.append({"scene_id": int(template.scene_id.iloc[0]), "model": int(template.model.iloc[0]),
                     "file_key": p.key, "path": f"iconic/{p.key}", "title": str(o.title),
                     "camera_width": w, "camera_height": h, "fx": p.focal * scale, "fy": p.focal * scale,
                     "cx": w / 2, "cy": h / 2, "k1": 0.0, "k2": 0.0,
                     "qw": p.qw, "qx": p.qx, "qy": p.qy, "qz": p.qz, "tx": p.tx, "ty": p.ty, "tz": p.tz,
                     "date_lo": o.date_lo, "date_hi": o.date_hi, "date_mid": o.date_mid,
                     "date_confidence": o.date_confidence, "medium": str(o.medium), "color_hint": str(o.color_hint),
                     "pose_source": POSE_SOURCE, "image_path": str(image_path), "image_width": w, "image_height": h,
                     "saturation": stats["saturation"], "chroma_minor": stats["chroma_minor"],
                     "is_monochrome": stats["chroma_minor"] < MONOCHROME_CHROMA, "rolled": False, "duplicate_of": -1,
                     "excluded": "", "usable": True, "date_width": o.date_hi - o.date_lo})
    if not rows:                                    # nothing to add (all left out): no columns to assign an era to
        return template.iloc[:0].copy()
    out = pd.DataFrame(rows)
    out["era"] = assign_era(out["date_mid"], out["date_width"]).astype(str)
    return out[template.columns].astype(template.dtypes.to_dict())


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scene-dir", type=Path, required=True)
    p.add_argument("--poses", type=Path, required=True, help="output folder of pose_old_photos.py")
    p.add_argument("--place-dir", type=Path, required=True)
    p.add_argument("--exclude", type=Path, help="file keys to leave out, one per line")
    args = p.parse_args()
    pop = load_module(REPO / "scripts" / "data" / "pose_old_photos.py")
    views = pd.read_parquet(args.scene_dir / "views.parquet")
    if (views.pose_source == POSE_SOURCE).any():
        raise SystemExit(f"{args.scene_dir} already has {POSE_SOURCE} views")
    poses = pd.read_parquet(args.poses / "poses.parquet")
    poses = poses[poses.ok & ~poses.key.isin(views.file_key)]
    if args.exclude is not None:
        excluded = {line.strip() for line in args.exclude.read_text().splitlines() if line.strip()}
        poses = poses[~poses.key.isin(excluded)]
    old = pd.read_parquet(args.place_dir / "old_photos.parquet").drop_duplicates("file_key").set_index("file_key")
    added = new_rows(poses, old, args.place_dir, views)
    stereo = likely_stereo_cards(added)
    added = added[~stereo.to_numpy()].reset_index(drop=True)
    inliers = dict(np.load(args.poses / "observations.npz"))

    # sparse points: the folder's, plus the posed photos' inliers (and the model's points they add)
    sp = dict(np.load(args.scene_dir / "sparse_points.npz"))
    model = int(views.model.iloc[0])
    sid = int(views.scene_id.iloc[0])
    colmap = REPO / "data" / "megascenes" / "reconstruct" / f"{sid // 1000:03d}/{sid % 1000:03d}" / "colmap" / str(model)
    all_ids, all_xyz = pop.read_points3d_xyz((colmap / "points3D.bin").read_bytes())
    per_view = [sp["view_pid"][sp["view_starts"][i]:sp["view_starts"][i + 1]] for i in range(len(views))]
    per_view += [np.unique(inliers[k]).astype(np.int64) for k in added.file_key]
    used = np.unique(np.concatenate([sp["p3d_ids"]] + per_view[len(views):]))
    xyz = all_xyz[np.searchsorted(all_ids, used)]
    starts = np.concatenate([[0], np.cumsum([len(v) for v in per_view])]).astype(np.int64)
    points = {"p3d_ids": used, "p3d_xyz": xyz, "view_starts": starts,
              "view_pid": np.concatenate(per_view).astype(np.int64),
              "view_names": np.concatenate([sp["view_names"], added["path"].to_numpy().astype(str)])}
    table = pd.concat([views, added], ignore_index=True)
    covis = shared_point_counts(points["view_starts"], points["view_pid"])
    write_together({args.scene_dir / "sparse_points.npz": lambda path: np.savez(path, **points),
                    args.scene_dir / "covisibility.npy": lambda path: np.save(path, covis),
                    args.scene_dir / "views.parquet": lambda path: table.to_parquet(path, index=False)})
    linked = (covis[len(views):, :len(views)] >= 20).sum(1)
    summary = {"added": len(added), "stereo_cards_left_out": int(stereo.sum()),
               "already_in_table": int((pd.read_parquet(args.poses / "poses.parquet").ok
                                        & pd.read_parquet(args.poses / "poses.parquet").key.isin(views.file_key)).sum()),
               "years": [int(y) for y in sorted(added.date_mid.round())],
               "partners_20_shared_median": float(np.median(linked)) if len(linked) else 0.0}
    (args.scene_dir / "iconic_views.json").write_text(json.dumps(summary, indent=1))
    print(f"{args.scene_dir.name}: {json.dumps(summary)}")


if __name__ == "__main__":
    main()
