#!/usr/bin/env python
"""Pose old photos in a MegaScenes COLMAP model: retrieve anchors, match with LoFTR, PnP on the model's 3D points.

Every query photo gets the ``--anchors`` most similar posed photos of the model (DINOv2-large CLS cosine), is matched
to each with LoFTR and posed from the lifted 2D-3D pairs (``timemachine.posing.pnp``). Two modes:

``eval``   a scene folder (``views.parquet`` + its COLMAP model): its old views COLMAP did register are posed as if
           unknown, from modern anchors only (2000 on), and compared with their COLMAP poses (rotation error, camera
           centre error in units of the median anchor-to-scene-centre distance, focal error). Measures the method.
``place``  a harvested place (``data/iconic/<scene_id>/``: ``old_photos.parquet`` + images, ``modern.parquet`` +
           images): its old photos are posed against the modern photos of its largest model.

Writes ``<out>/poses.parquet`` (one row per query: ok, reason, focal, qvec, tvec, inliers, anchors used, errors in
eval mode) and ``<out>/observations.npz`` (the inlier 3D point ids of each posed query). Runs in the project's
environment (``.venv``: torch, transformers, kornia, opencv-python-headless) on one GPU:

    .venv/bin/python scripts/data/pose_old_photos.py eval --scene-dir data/datasets/25512_model0_v2 \\
        --colmap-dir data/audit_2026-11-19/data_cameras/colmap_25512_0 --out data/posing/pnp_eval_nd
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from timemachine.data.cameras import colmap_to_c2w
from timemachine.posing.pnp import LoFTRMatcher, PnPConfig, pose_query, read_observations

DINO = next(Path("/fs/nexus-projects/wildnvs/liger/weights/hf/hub/models--facebook--dinov2-large/snapshots").iterdir())


def load_rgb(path: Path, side: int) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image.thumbnail((side, side), Image.LANCZOS)
    return np.asarray(image)


def embed(paths: list[Path], device: str) -> np.ndarray:
    """L2-normalized DINOv2-large CLS features."""
    from transformers import AutoImageProcessor, AutoModel
    proc, model = AutoImageProcessor.from_pretrained(DINO), AutoModel.from_pretrained(DINO).eval().to(device)
    feats = []
    for i in range(0, len(paths), 32):
        images = [Image.open(p).convert("RGB") for p in paths[i:i + 32]]
        with torch.no_grad():
            f = model(**proc(images=images, return_tensors="pt").to(device)).last_hidden_state[:, 0]
        feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.concatenate(feats)


def read_points3d_xyz(data: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Sorted point ids and positions of a COLMAP ``points3D.bin``."""
    import struct
    header, track = struct.Struct("<QdddBBBd"), 8
    (n,) = struct.unpack_from("<Q", data, 0)
    ids, xyz, offset = np.empty(n, np.int64), np.empty((n, 3)), 8
    for i in range(n):
        ids[i], x, y, z, *_ = header.unpack_from(data, offset)
        xyz[i] = x, y, z
        (length,) = struct.unpack_from("<Q", data, offset + header.size)
        offset += header.size + 8 + track * length
    order = np.argsort(ids)
    return ids[order], xyz[order]


def fetch_colmap(scene_id: int, model: int, dest: Path) -> Path:
    """The model's cameras.bin, images.bin and points3D.bin from the MegaScenes bucket (generic User-Agent), cached."""
    import timemachine.megascenes.s3 as s3
    s3.USER_AGENT = "research-data-client/0.1"
    bucket = s3.MegaScenesBucket()
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (dest / name).exists():
            bucket.download(s3.reconstruction_key(scene_id, model, name), dest / name)
    return dest


def camera_sizes(colmap_dir: Path) -> dict[str, tuple[int, int]]:
    """COLMAP (width, height) of every registered image, by name."""
    from timemachine.megascenes.colmap import read_cameras_bin, read_images_bin
    cams = {c.camera_id: c for c in read_cameras_bin((colmap_dir / "cameras.bin").read_bytes())}
    return {im.name: (cams[im.camera_id].width, cams[im.camera_id].height)
            for im in read_images_bin((colmap_dir / "images.bin").read_bytes())}


def pose_all(queries: pd.DataFrame, anchors: pd.DataFrame, colmap_dir: Path, k: int, side: int, cfg: PnPConfig,
             device: str, min_confidence: float = 0.5) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Pose every query (columns ``key``, ``image``) from its ``k`` most similar anchors (``name``, ``image``)."""
    images_bin = (colmap_dir / "images.bin").read_bytes()
    observations = read_observations(images_bin, set(anchors.name))
    sizes = camera_sizes(colmap_dir)
    anchors = anchors[anchors.name.isin(observations)].reset_index(drop=True)
    p3d_ids, p3d_xyz = read_points3d_xyz((colmap_dir / "points3D.bin").read_bytes())
    q_emb, a_emb = embed(list(queries.image), device), embed(list(anchors.image), device)
    similarity = q_emb @ a_emb.T
    matcher = LoFTRMatcher(device=device, min_confidence=min_confidence)
    cache: dict[int, np.ndarray] = {}
    rows, inliers = [], {}
    for i, q in enumerate(queries.itertuples()):
        order = [j for j in np.argsort(-similarity[i]) if anchors.name[j] != getattr(q, "name", None)][:k]
        for j in order:
            if j not in cache:
                cache[j] = load_rgb(Path(anchors.image[j]), side)
        query = load_rgb(Path(q.image), side)
        result = pose_query(query, [(cache[j], observations[anchors.name[j]], sizes[anchors.name[j]]) for j in order],
                            matcher, p3d_ids, p3d_xyz, cfg)
        h, w = query.shape[:2]
        rows.append({"key": q.key, "ok": result.ok, "reason": result.reason, "width": w, "height": h,
                     "focal": result.focal, "qw": result.qvec[0], "qx": result.qvec[1], "qy": result.qvec[2],
                     "qz": result.qvec[3], "tx": result.tvec[0], "ty": result.tvec[1], "tz": result.tvec[2],
                     "pairs": result.n_pairs, "inliers": result.n_inliers, "inlier_anchors": result.inlier_anchors,
                     "median_error_px": result.median_error, "best_similarity": float(similarity[i, order[0]]),
                     "anchors": json.dumps([anchors.name[j] for j in order])})
        if result.ok:
            inliers[q.key] = result.inlier_pids
        print(f"[{i + 1}/{len(queries)}] {q.key[:60]}: {'POSED' if result.ok else 'no'} "
              f"({result.n_inliers}/{result.n_pairs} inliers, {result.inlier_anchors} anchors"
              f"{', ' + result.reason if result.reason else ''})", flush=True)
    return pd.DataFrame(rows), inliers


def rotation_error(q_est: np.ndarray, q_true: np.ndarray) -> np.ndarray:
    """Angle (degrees) between world-to-camera rotations given as (w, x, y, z) quaternions, row-wise."""
    dot = np.abs(np.sum(q_est / np.linalg.norm(q_est, axis=1, keepdims=True)
                        * q_true / np.linalg.norm(q_true, axis=1, keepdims=True), axis=1))
    return np.degrees(2 * np.arccos(np.clip(dot, -1, 1)))


def image_error(poses: pd.DataFrame, truth: pd.DataFrame, colmap_dir: Path) -> np.ndarray:
    """Median distance, as a fraction of the image's longest side, between where the estimated camera projects the
    3D points COLMAP saw in each query and COLMAP's own keypoints of them (what a render at that camera is compared
    with). The focal / distance trade-off along the optical axis barely changes it."""
    import cv2
    t = truth.loc[poses.key]
    obs = read_observations((colmap_dir / "images.bin").read_bytes(), set(t.path))
    p3d_ids, p3d_xyz = read_points3d_xyz((colmap_dir / "points3D.bin").read_bytes())
    out = []
    for row, (_, tv) in zip(poses.itertuples(), t.iterrows()):
        o = obs.get(tv.path)
        if o is None or not np.isfinite(row.focal) or len(o.pid) == 0:
            out.append(np.nan)
            continue
        idx = np.searchsorted(p3d_ids, o.pid)
        s = row.width / tv.camera_width                     # COLMAP pixels -> query pixels
        K = np.array([[row.focal, 0, row.width / 2], [0, row.focal, row.height / 2], [0, 0, 1]])
        from scipy.spatial.transform import Rotation
        R = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw]).as_matrix()
        proj, _ = cv2.projectPoints(p3d_xyz[idx], cv2.Rodrigues(R)[0], np.array([row.tx, row.ty, row.tz]), K, None)
        out.append(float(np.median(np.linalg.norm(proj[:, 0] - o.xy * s, axis=1))) / max(row.width, row.height))
    return np.array(out)


def evaluate(poses: pd.DataFrame, truth: pd.DataFrame, scale: float) -> pd.DataFrame:
    """Add rotation, centre and focal errors against the COLMAP poses (``truth`` indexed by key)."""
    t = truth.loc[poses.key]
    q_est, q_true = poses[["qw", "qx", "qy", "qz"]].to_numpy(), t[["qw", "qx", "qy", "qz"]].to_numpy()
    c_est = colmap_to_c2w(q_est, poses[["tx", "ty", "tz"]].to_numpy())[:, :3, 3]
    c_true = colmap_to_c2w(q_true, t[["tx", "ty", "tz"]].to_numpy())[:, :3, 3]
    out = poses.copy()
    out["rot_err_deg"] = rotation_error(q_est, q_true)
    out["centre_err"] = np.linalg.norm(c_est - c_true, axis=1) / scale
    # COLMAP focal in the query's pixels (the query image is the view's image, shrunk to --side)
    out["focal_err"] = out.focal / (t.fx.to_numpy() * out.width.to_numpy() / t.camera_width.to_numpy()) - 1
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("eval", "place"))
    p.add_argument("--scene-dir", type=Path, help="eval: a scene folder")
    p.add_argument("--place-dir", type=Path, help="place: data/iconic/<scene_id>")
    p.add_argument("--colmap-dir", type=Path, help="cameras.bin, images.bin, points3D.bin (place mode: fetched "
                   "into data/megascenes/reconstruct/<scene>/colmap/<model>/ when not given)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--anchors", type=int, default=6)
    p.add_argument("--side", type=int, default=960, help="longest side of query and anchor images")
    p.add_argument("--old-before", type=float, default=1960.0)
    p.add_argument("--limit", type=int, help="only the first N queries (a quick test)")
    p.add_argument("--lift-radius", type=float, default=PnPConfig.lift_radius,
                   help="COLMAP pixels between a matched anchor pixel and the keypoint it is lifted to (sparse models "
                        "need more than dense ones)")
    p.add_argument("--min-confidence", type=float, default=0.5, help="LoFTR matches below this are dropped")
    p.add_argument("--min-inliers", type=int, default=PnPConfig.min_inliers)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = PnPConfig(lift_radius=args.lift_radius, min_inliers=args.min_inliers)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "eval":
        views = pd.read_parquet(args.scene_dir / "views.parquet")
        views = views[views.image_path.map(lambda s: isinstance(s, str) and Path(s).exists())]
        queries = views[views.date_mid < args.old_before].rename(columns={"file_key": "key", "image_path": "image"})
        queries = queries.assign(name=queries.path)
        anchors = views[views.date_lo >= 2000].rename(columns={"path": "name", "image_path": "image"})
    else:
        old = pd.read_parquet(args.place_dir / "old_photos.parquet")
        old = old[old.downloaded.astype(bool) & old.date_hi.le(args.old_before)]
        queries = pd.DataFrame({"key": old.file_key, "image": [str(args.place_dir / i) for i in old.image]})
        modern = pd.read_parquet(args.place_dir / "modern.parquet")
        if args.colmap_dir is None:
            scene_id, model = int(args.place_dir.name), int(modern.model.mode()[0])
            args.colmap_dir = fetch_colmap(scene_id, model, Path("data/megascenes/reconstruct")
                                           / f"{scene_id // 1000:03d}/{scene_id % 1000:03d}/colmap/{model}")
        anchors = pd.DataFrame({"name": modern.bucket_path.str.replace(" ", "_"),
                                "image": [str(args.place_dir / i) for i in modern.image]})
    if args.limit:
        queries = queries.head(args.limit)
    print(f"{len(queries)} queries, {len(anchors)} anchors", flush=True)
    poses, inliers = pose_all(queries.reset_index(drop=True), anchors.reset_index(drop=True), args.colmap_dir,
                              args.anchors, args.side, cfg, device, args.min_confidence)
    if args.mode == "eval":
        truth = views.set_index("file_key")
        centres = colmap_to_c2w(anchors[["qw", "qx", "qy", "qz"]].to_numpy(), anchors[["tx", "ty", "tz"]].to_numpy())[:, :3, 3]
        scale = float(np.median(np.linalg.norm(centres - np.median(centres, axis=0), axis=1)))
        poses = evaluate(poses, truth, scale)
        poses["image_err"] = image_error(poses, truth, args.colmap_dir)
        ok = poses[poses.ok]
        print(f"posed {len(ok)} of {len(poses)}; rotation error median {ok.rot_err_deg.median():.1f} deg "
              f"(<5 deg: {(ok.rot_err_deg < 5).mean():.0%}); centre error median {ok.centre_err.median():.3f} "
              f"scene radii (<0.1: {(ok.centre_err < 0.1).mean():.0%}); focal error median "
              f"{ok.focal_err.abs().median():.1%}; image error median {ok.image_err.median():.2%} of the longest side "
              f"(<2%: {(ok.image_err < 0.02).mean():.0%})", flush=True)
    poses.to_parquet(args.out / "poses.parquet", index=False)
    np.savez(args.out / "observations.npz", **{k: v for k, v in inliers.items()})
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
