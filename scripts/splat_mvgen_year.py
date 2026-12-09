#!/usr/bin/env python
"""Run 3D Gaussian Splatting (MSplat / GSplat) and Rerun on one or more years of MVGenMaster renders.

Supports single-year viewing or aligned multi-year 4D timeline scrubbing in Rerun:
1. ``--use_dust3r`` (recommended): Runs mini-DUSt3R on evenly spaced keyframes of the anchor year
   to build a dense surface point cloud (eliminating ray streaks on narrow camera paths).
2. Multi-year (``--years 2016 2021``): Reuses the anchor year's exact camera poses and initial
   point cloud across all target years with ``keep_crs=True``, so the 3DGS splats stay locked in
   identical world coordinates when scrubbing the ``year`` slider in Rerun.

Example:
    python scripts/splat_mvgen_year.py --year 2016 --use_dust3r --visualize
    python scripts/splat_mvgen_year.py --years 2016 2021 --use_dust3r --visualize
    python scripts/splat_mvgen_year.py --years 2016 2021 --use_dust3r --save_rrd data/workspaces/nd_4d.rrd
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from scipy.spatial.transform import Rotation, Slerp

from src.viz import DUST3R, GSplat, MSplat, visualize, visualize_timeline


def _seed_frustum_point_cloud(
    cameras: list[dict],
    num_points: int = 20_000,
    min_depth: float = 0.4,
    max_depth: float = 3.5,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample initial 3D points inside the camera viewing frustums for 3DGS initialization."""
    rng = np.random.default_rng(seed)
    per_cam = max(1, num_points // len(cameras))
    pts_list = []

    for cam in cameras:
        c2w = np.array(cam["c2w"], dtype=np.float32)
        K = np.array(cam["K"], dtype=np.float32)
        w, h = cam["width"], cam["height"]

        u = rng.uniform(0, w, size=per_cam)
        v = rng.uniform(0, h, size=per_cam)
        z = rng.uniform(min_depth, max_depth, size=per_cam)

        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        pts_cam = np.stack([x, y, z, np.ones_like(z)], axis=-1)
        pts_world = (pts_cam @ c2w.T)[:, :3]
        pts_list.append(pts_world)

    pts = np.concatenate(pts_list, axis=0).astype(np.float32)
    colors = np.full((len(pts), 3), 128, dtype=np.uint8)
    return pts, colors


def _write_points3d_ply(ply_path: Path, pts: np.ndarray, colors: np.ndarray) -> None:
    """Write an initial XYZ+RGB point cloud in standard PLY format."""
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    vertex = np.empty(
        len(pts),
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")],
    )
    vertex["x"], vertex["y"], vertex["z"] = pts[:, 0], pts[:, 1], pts[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(ply_path))


def _subsample_ply(ply_path: Path, max_points: int, seed: int = 0) -> None:
    """Subsample a dense PLY point cloud in-place to speed up 3DGS initialization."""
    if max_points <= 0 or not ply_path.exists():
        return
    ply = PlyData.read(str(ply_path))
    vertex = ply["vertex"]
    if len(vertex) <= max_points:
        return
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(vertex), size=max_points, replace=False)
    PlyData([PlyElement.describe(vertex.data[idx], "vertex")]).write(str(ply_path))
    print(f"[mvgen->3dgs] Subsampled points3D.ply from {len(vertex):,} to {max_points:,} points")


def _flip_transforms_to_opengl(transforms_path: Path) -> None:
    """Convert OpenCV (+Y down, +Z forward) c2w poses in transforms.json to OpenGL (+Y up, -Z forward) for msplat."""
    with open(transforms_path, "r") as f:
        meta = json.load(f)
    flip = np.diag([1.0, -1.0, -1.0, 1.0])
    for frame in meta.get("frames", []):
        c2w = np.array(frame["transform_matrix"], dtype=np.float32) @ flip
        frame["transform_matrix"] = c2w.tolist()
    meta["camera_convention"] = "OPENGL"
    with open(transforms_path, "w") as f:
        json.dump(meta, f, indent=2)


def prepare_workspace(
    path_dir: Path,
    year: str,
    workspace: Path,
    include_refs: bool = False,
    opengl_poses: bool = True,
) -> Path:
    """Build a 3DGS-compatible workspace from cameras.json and <path_dir>/<year>/."""
    cameras_file = path_dir / "cameras.json"
    year_dir = path_dir / year
    if not cameras_file.exists():
        raise FileNotFoundError(f"cameras.json not found in {path_dir}")
    if not year_dir.exists():
        raise FileNotFoundError(f"Year folder not found: {year_dir}")

    with open(cameras_file, "r") as f:
        meta = json.load(f)

    images_dir = workspace / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    used_cams = []
    for cam in meta["cameras"]:
        kind = cam["kind"]
        idx = cam["index"]
        if kind == "reference" and not include_refs:
            continue
        fname = f"ref_{idx}.png" if kind == "reference" else f"frame_{idx:02d}.png"
        src_img = year_dir / fname
        if not src_img.exists():
            continue

        dst_img = images_dir / fname
        shutil.copy2(src_img, dst_img)

        K = cam["K"]
        c2w = np.array(cam["c2w"], dtype=np.float32)
        if opengl_poses:
            # msplat reads transforms.json in OpenGL convention (+Y up, -Z forward),
            # whereas cameras.json is in OpenCV convention (+Y down, +Z forward).
            c2w = c2w @ np.diag([1.0, -1.0, -1.0, 1.0])
        frames.append({
            "file_path": f"images/{fname}",
            "fl_x": float(K[0][0]),
            "fl_y": float(K[1][1]),
            "cx": float(K[0][2]),
            "cy": float(K[1][2]),
            "w": int(cam["width"]),
            "h": int(cam["height"]),
            "transform_matrix": c2w.tolist(),
        })
        used_cams.append(cam)

    if not frames:
        raise FileNotFoundError(f"No matching images found in {year_dir}")

    transforms = {
        "camera_model": "OPENCV",
        "camera_convention": "OPENGL" if opengl_poses else "OPENCV",
        "fl_x": frames[0]["fl_x"],
        "fl_y": frames[0]["fl_y"],
        "cx": frames[0]["cx"],
        "cy": frames[0]["cy"],
        "w": frames[0]["w"],
        "h": frames[0]["h"],
        "frames": frames,
    }
    with open(workspace / "transforms.json", "w") as f:
        json.dump(transforms, f, indent=2)

    pts, colors = _seed_frustum_point_cloud(used_cams)
    _write_points3d_ply(workspace / "sparse" / "0" / "points3D.ply", pts, colors)
    print(f"[mvgen->3dgs] Prepared workspace at {workspace} ({len(frames)} views, {len(pts):,} seed points)")
    return workspace


def _expand_and_fix_dust3r_transforms(
    transforms_path: Path,
    all_frames: list[Path],
    workspace: Path,
    expand_all: bool = True,
) -> None:
    """Fix DUSt3R's cropped principal point/size to match actual images and SLERP-fill remaining frames."""
    with open(transforms_path, "r") as f:
        meta = json.load(f)

    actual_w, actual_h = Image.open(all_frames[0]).size
    solved_by_name = {Path(fr["file_path"]).name: fr for fr in meta.get("frames", [])}

    key_indices, key_c2ws, key_flx, key_fly = [], [], [], []
    for idx, p in enumerate(all_frames):
        fr = solved_by_name.get(p.name)
        if fr is not None:
            key_indices.append(idx)
            key_c2ws.append(np.array(fr["transform_matrix"], dtype=np.float64))
            key_flx.append(float(fr.get("fl_x", meta.get("fl_x", 800.0))))
            key_fly.append(float(fr.get("fl_y", meta.get("fl_y", 800.0))))

    if not key_indices:
        return

    key_indices_arr = np.array(key_indices, dtype=float)
    key_pos = np.array([m[:3, 3] for m in key_c2ws])
    # Fit SLERP across DUSt3R-solved keyframe rotations so intermediate views interpolate smoothly.
    slerp = Slerp(key_indices_arr, Rotation.from_matrix([m[:3, :3] for m in key_c2ws])) if len(key_indices) > 1 else None

    target_entries = list(enumerate(all_frames)) if expand_all else [(i, all_frames[i]) for i in key_indices]
    new_frames = []
    for idx, src_path in target_entries:
        if src_path.name in solved_by_name:
            fr = solved_by_name[src_path.name]
            c2w = np.array(fr["transform_matrix"], dtype=np.float64)
            fl_x = float(fr.get("fl_x", key_flx[0]))
            fl_y = float(fr.get("fl_y", key_fly[0]))
        else:
            # Interpolate position, orientation, and intrinsics for skipped intermediate frames.
            clamped = float(np.clip(idx, key_indices_arr[0], key_indices_arr[-1]))
            c2w = np.eye(4, dtype=np.float64)
            c2w[:3, 3] = [np.interp(clamped, key_indices_arr, key_pos[:, d]) for d in range(3)]
            c2w[:3, :3] = slerp([clamped]).as_matrix()[0] if slerp is not None else key_c2ws[0][:3, :3]
            fl_x = float(np.interp(clamped, key_indices_arr, key_flx))
            fl_y = float(np.interp(clamped, key_indices_arr, key_fly))

        # Restore principal point and canvas size to match the full uncropped render resolution.
        new_frames.append({
            "file_path": f"images/{src_path.name}",
            "fl_x": fl_x,
            "fl_y": fl_y,
            "cx": actual_w / 2.0,
            "cy": actual_h / 2.0,
            "w": actual_w,
            "h": actual_h,
            "transform_matrix": c2w.tolist(),
        })

    if expand_all and len(new_frames) > len(key_indices):
        images_dir = workspace / "images"
        if images_dir.is_symlink():
            images_dir.unlink()
        elif images_dir.exists():
            shutil.rmtree(images_dir)
        images_dir.mkdir(parents=True, exist_ok=True)
        for _, src_path in target_entries:
            shutil.copy2(src_path, images_dir / src_path.name)

    meta["fl_x"], meta["fl_y"] = new_frames[0]["fl_x"], new_frames[0]["fl_y"]
    meta["cx"], meta["cy"] = actual_w / 2.0, actual_h / 2.0
    meta["w"], meta["h"] = actual_w, actual_h
    meta["frames"] = new_frames
    with open(transforms_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[mvgen->3dgs] Updated transforms.json to {actual_w}x{actual_h} across {len(new_frames)} views")


def prepare_dust3r_workspace(
    path_dir: Path,
    year: str,
    workspace: Path,
    keyframes: int = 12,
    max_points: int = 200_000,
    expand_all: bool = True,
    opengl_poses: bool = True,
    device: str | None = None,
) -> Path:
    """Run mini-DUSt3R on evenly spaced keyframes to produce a dense surface point cloud."""
    year_dir = path_dir / year
    if not year_dir.exists():
        raise FileNotFoundError(f"Year folder not found: {year_dir}")

    all_frames = sorted(year_dir.glob("frame_*.png"))
    if not all_frames:
        raise FileNotFoundError(f"No frame_*.png files found in {year_dir}")

    if keyframes > 0 and len(all_frames) > keyframes:
        indices = np.linspace(0, len(all_frames) - 1, keyframes, dtype=int)
        selected = [all_frames[i] for i in indices]
    else:
        selected = all_frames

    keyframe_dir = workspace / "_keyframes"
    if keyframe_dir.exists():
        shutil.rmtree(keyframe_dir)
    keyframe_dir.mkdir(parents=True, exist_ok=True)
    for src in selected:
        shutil.copy2(src, keyframe_dir / src.name)

    images_dir = workspace / "images"
    if images_dir.is_dir() and not images_dir.is_symlink():
        shutil.rmtree(images_dir)

    dust3r = DUST3R(device=device)
    dust3r.run(image_dir=keyframe_dir, output_workspace=workspace)
    _subsample_ply(workspace / "sparse" / "0" / "points3D.ply", max_points=max_points)
    _expand_and_fix_dust3r_transforms(
        workspace / "transforms.json", all_frames, workspace, expand_all=expand_all
    )
    if opengl_poses:
        _flip_transforms_to_opengl(workspace / "transforms.json")
    return workspace


def prepare_aligned_year_workspace(
    path_dir: Path,
    year: str,
    workspace: Path,
    anchor_workspace: Path,
) -> Path:
    """Build a workspace for ``year`` sharing ``anchor_workspace``'s exact poses and seed point cloud."""
    year_dir = path_dir / year
    if not year_dir.exists():
        raise FileNotFoundError(f"Year folder not found: {year_dir}")

    anchor_transforms = anchor_workspace / "transforms.json"
    anchor_ply = anchor_workspace / "sparse" / "0" / "points3D.ply"
    if not anchor_transforms.exists() or not anchor_ply.exists():
        raise FileNotFoundError(f"Anchor workspace {anchor_workspace} is missing transforms.json or points3D.ply")

    workspace.mkdir(parents=True, exist_ok=True)
    shutil.copy2(anchor_transforms, workspace / "transforms.json")
    dst_ply = workspace / "sparse" / "0" / "points3D.ply"
    dst_ply.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(anchor_ply, dst_ply)

    images_dir = workspace / "images"
    if images_dir.is_symlink():
        images_dir.unlink()
    elif images_dir.exists():
        shutil.rmtree(images_dir)
    images_dir.mkdir(parents=True, exist_ok=True)

    with open(anchor_transforms, "r") as f:
        meta = json.load(f)
    copied = 0
    for frame in meta.get("frames", []):
        fname = Path(frame["file_path"]).name
        src_img = year_dir / fname
        if not src_img.exists():
            raise FileNotFoundError(f"Expected frame {src_img} missing for aligned year {year}")
        shutil.copy2(src_img, images_dir / fname)
        copied += 1

    print(f"[mvgen->3dgs] Prepared aligned workspace at {workspace} ({copied} frames from {year}, anchor={anchor_workspace.name})")
    return workspace


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for per-year and aligned 4D MVGenMaster -> 3DGS training and visualization."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path_dir", type=Path, default=Path("data/experiments/mvgen/multi/ms1"),
                        help="Directory containing cameras.json and year folders")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--year", type=str, help="Single year folder to splat (e.g. 2016)")
    group.add_argument("--years", nargs="+", type=str,
                       help="Multiple years to splat in one aligned coordinate frame (e.g. 2016 2021)")
    parser.add_argument("--workspace", type=Path, default=None,
                        help="Output 3DGS workspace for --year, or base folder for --years (default: data/workspaces/mvgen_<year>)")
    parser.add_argument("--use_dust3r", action="store_true",
                        help="Use mini-DUSt3R on keyframes of the anchor year for a dense surface point cloud")
    parser.add_argument("--dust3r_keyframes", type=int, default=12,
                        help="Max keyframes for DUSt3R to avoid OOM (default: 12)")
    parser.add_argument("--no_expand_all", action="store_true",
                        help="Train only on DUSt3R keyframes instead of SLERP-interpolating all frames")
    parser.add_argument("--max_points", type=int, default=200_000,
                        help="Subsample DUSt3R point cloud to at most this many points (default: 200000)")
    parser.add_argument("--include_refs", action="store_true",
                        help="Also include ref_0..2.png input photos (non-DUSt3R mode)")
    parser.add_argument("--iterations", type=int, default=3000, help="3DGS training iterations (default: 3000)")
    parser.add_argument("--num_downscales", type=int, default=1,
                        help="Coarse-to-fine downscale levels for MSplat (default: 1)")
    parser.add_argument("--eval_mode", action="store_true",
                        help="Hold out test views during MSplat training (default: train on all views)")
    parser.add_argument("--backend", choices=["auto", "msplat", "gsplat"], default="auto",
                        help="3DGS backend (default: auto-select msplat on macOS, gsplat elsewhere)")
    parser.add_argument("--device", type=str, default=None, help="Device override for DUSt3R/GSplat")
    parser.add_argument("--visualize", action="store_true", help="Launch Rerun 3D/4D viewer after training")
    parser.add_argument("--save_rrd", type=Path, default=None, help="Save Rerun recording (.rrd) instead of GUI")
    parser.add_argument("--opacity_mult", type=float, default=1.0, help="Rerun opacity multiplier (default: 1.0)")
    parser.add_argument("--scale_mult", type=float, default=1.0, help="Rerun scale multiplier")
    args = parser.parse_args(argv)

    years = args.years if args.years else [args.year]
    path_dir = args.path_dir.resolve()
    use_backend = args.backend
    if use_backend == "auto":
        use_backend = "msplat" if platform.system() == "Darwin" else "gsplat"
    opengl_poses = use_backend == "msplat"
    keep_crs = len(years) > 1 or opengl_poses

    workspaces: list[tuple[int, Path]] = []
    anchor_ws: Path | None = None
    for idx, year in enumerate(years):
        if args.workspace is not None:
            ws = args.workspace.resolve() if len(years) == 1 else (args.workspace / f"mvgen_{year}").resolve()
        else:
            ws = Path(f"data/workspaces/mvgen_{year}").resolve()

        if idx == 0:
            if args.use_dust3r:
                prepare_dust3r_workspace(
                    path_dir,
                    year,
                    ws,
                    keyframes=args.dust3r_keyframes,
                    max_points=args.max_points,
                    expand_all=not args.no_expand_all,
                    opengl_poses=opengl_poses,
                    device=args.device,
                )
            else:
                prepare_workspace(
                    path_dir,
                    year,
                    ws,
                    include_refs=args.include_refs,
                    opengl_poses=opengl_poses,
                )
            anchor_ws = ws
        else:
            prepare_aligned_year_workspace(path_dir, year, ws, anchor_workspace=anchor_ws)

        splatter = (
            MSplat(
                iterations=args.iterations,
                num_downscales=args.num_downscales,
                eval_mode=args.eval_mode,
                keep_crs=keep_crs,
            )
            if use_backend == "msplat"
            else GSplat(iterations=args.iterations, device=args.device)
        )
        splatter.train(workspace_dir=ws, callback_every=500)
        # Preserve integer timeline keys for whole years while supporting fractional years (e.g. 2019.5)
        y_num = float(year)
        workspaces.append((int(y_num) if y_num.is_integer() else y_num, ws))

    if args.visualize or args.save_rrd is not None:
        if len(workspaces) == 1:
            visualize(
                workspaces[0][1],
                opacity_mult=args.opacity_mult,
                scale_mult=args.scale_mult,
                save_rrd=args.save_rrd,
            )
        else:
            visualize_timeline(
                workspaces,
                opacity_mult=args.opacity_mult,
                scale_mult=args.scale_mult,
                save_rrd=args.save_rrd,
            )


if __name__ == "__main__":
    main()
