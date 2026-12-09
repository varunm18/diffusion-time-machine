"""
Interactive 3D/4D Gaussian Splatting and Scene Visualizer using Rerun.

Renders 3D Gaussian Splats (with native EWA splatting), sparse/dense point clouds,
camera frustums, intrinsics, and aligned input images in a unified coordinate frame,
with optional multi-year timeline scrubbing and 3D temporal change (--show_diff) layers.

Example CLI usage:
    python -m src.viz.viewer workspace/riverview --opacity_mult 3.0
    python -m src.viz.viewer --timeline 2016:ws_2016 2021:ws_2021 --show_diff --save_rrd out.rrd

Example Python usage:
    from src.viz.viewer import visualize_timeline
    visualize_timeline([(2016, "ws_2016"), (2021, "ws_2021")], show_diff=True)
"""

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from plyfile import PlyData
import rerun as rr
from scipy.spatial import cKDTree

# Degree-0 Spherical Harmonics normalizer: sqrt(1 / (4 * pi))
SH_C0 = 0.28209479177387814


def _resolve_target(target_path: str | Path) -> tuple[Path, Path]:
    """Resolve a workspace directory or .ply path into (ply_file, workspace_dir)."""
    target = Path(target_path).resolve()
    if target.is_dir():
        workspace = target
        ply_file = workspace / "scene_3dgs.ply"
        if not ply_file.exists():
            ply_file = workspace / "sparse" / "0" / "points3D.ply"
    else:
        ply_file = target
        workspace = target.parent

    if not ply_file.exists():
        raise FileNotFoundError(f"Could not find 3D PLY file at {ply_file}")
    return ply_file, workspace


def _init_rerun(app_id: str = "3dgs_visualizer", save_rrd: str | Path | None = None) -> None:
    """Initialize a clean Rerun recording session (spawns GUI unless save_rrd is given)."""
    try:
        from rerun import bindings
        bindings.disconnect_orphaned_recordings()
    except Exception:
        pass
    try:
        rr.disconnect()
    except Exception:
        pass

    spawn = save_rrd is None
    try:
        rr.init(app_id, spawn=spawn)
    except RuntimeError:
        from rerun import bindings
        try:
            bindings.disconnect_orphaned_recordings()
            bindings.new_recording(
                application_id=app_id,
                recording_id=None,
                make_default=True,
                make_thread_default=False,
                default_enabled=True,
                send_properties=True,
                batcher_config=None,
            )
            if spawn:
                from rerun.sinks import spawn as _spawn
                _spawn(default_blueprint=None)
        except Exception as e:
            print(f"[Rerun] Fallback init warning: {e}")

    if save_rrd is not None:
        rrd_path = Path(save_rrd).resolve()
        rrd_path.parent.mkdir(parents=True, exist_ok=True)
        rr.save(str(rrd_path))
        print(f"[Rerun] Recording will be saved to {rrd_path}")


def _filter_streak_mask(
    centers: np.ndarray,
    scales: np.ndarray,
    raw_opacity: np.ndarray,
    max_rel_scale: float = 0.035,
    max_aspect_ratio: float = 30.0,
    min_opacity: float = 0.02,
) -> np.ndarray:
    """Return a boolean mask keeping valid surface splats and dropping giant needle/haze outliers."""
    if len(centers) < 100:
        return np.ones(len(centers), dtype=bool)
    p5, p95 = np.percentile(centers, 5, axis=0), np.percentile(centers, 95, axis=0)
    extent = float(np.linalg.norm(p95 - p5))
    if extent <= 1e-8:
        return np.ones(len(centers), dtype=bool)

    max_s = scales.max(axis=-1)
    min_s = np.maximum(scales.min(axis=-1), 1e-8)
    ratio = max_s / min_s
    med_scale = float(np.median(max_s))

    keep = (max_s <= max_rel_scale * extent) & (raw_opacity > min_opacity)
    if med_scale > 0:
        keep &= ~((ratio > max_aspect_ratio) & (max_s > 5.0 * med_scale))
    return keep


def _read_ply_data(
    ply_file: Path,
    opacity_mult: float = 3.0,
    scale_mult: float = 1.0,
    clean_streaks: bool = True,
) -> dict[str, Any]:
    """Load 3DGS or point cloud arrays from a PLY file with optional streak filtering."""
    print(f"[Rerun] Reading {ply_file.name}...")
    plydata = PlyData.read(str(ply_file))
    v = plydata["vertex"]
    prop_names = [p.name for p in v.properties]

    if "scale_0" in prop_names and "rot_0" in prop_names:
        print(f"[Rerun] Detected 3D Gaussian Splats ({len(v):,} splats).")
        centers = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
        scales = (np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1)) * scale_mult).astype(np.float32)

        # Convert quaternion (rot_0=w, rot_1=x, rot_2=y, rot_3=z) to Rerun xyzw
        quats = np.stack([v["rot_1"], v["rot_2"], v["rot_3"], v["rot_0"]], axis=-1).astype(np.float32)
        norms = np.linalg.norm(quats, axis=-1, keepdims=True)
        quats = np.where(norms > 1e-8, quats / norms, np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32))

        # Base RGB from spherical harmonics degree 0
        r = np.clip(0.5 + SH_C0 * v["f_dc_0"], 0.0, 1.0) * 255.0
        g = np.clip(0.5 + SH_C0 * v["f_dc_1"], 0.0, 1.0) * 255.0
        b = np.clip(0.5 + SH_C0 * v["f_dc_2"], 0.0, 1.0) * 255.0

        # Clamp logits before sigmoid to prevent float32 overflow warnings on large negative values
        raw_opacity = (1.0 / (1.0 + np.exp(-np.clip(v["opacity"], -50.0, 50.0)))).astype(np.float32)
        if clean_streaks:
            keep = _filter_streak_mask(centers, scales, raw_opacity)
            dropped = int((~keep).sum())
            if dropped > 0:
                centers, scales, quats = centers[keep], scales[keep], quats[keep]
                r, g, b, raw_opacity = r[keep], g[keep], b[keep], raw_opacity[keep]
                print(f"[Rerun] Filtered {dropped:,} outlier streak/haze splats ({len(centers):,} kept).")

        boosted_opacity = np.clip(raw_opacity * opacity_mult, 0.0, 1.0) * 255.0
        rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
        colors = np.stack([r, g, b, boosted_opacity], axis=-1).astype(np.uint8)
        return {
            "is_3dgs": True,
            "centers": centers,
            "scales": scales,
            "quats": quats,
            "rgb": rgb,
            "raw_opacity": raw_opacity,
            "colors": colors,
        }

    print(f"[Rerun] Detected point cloud ({len(v):,} points).")
    pts = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    if "red" in prop_names and "green" in prop_names and "blue" in prop_names:
        rgb = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.uint8)
    else:
        rgb = np.full((len(pts), 3), 200, dtype=np.uint8)

    bbox_diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)) if len(pts) > 0 else 1.0
    radius = max(0.005, float(bbox_diag / 400.0))
    return {
        "is_3dgs": False,
        "centers": pts,
        "scales": np.full((len(pts), 3), radius, dtype=np.float32),
        "quats": np.broadcast_to(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (len(pts), 4)).copy(),
        "rgb": rgb,
        "raw_opacity": np.ones(len(pts), dtype=np.float32),
        "colors": rgb,
        "radius": radius,
    }


def log_ply_file(
    ply_file: Path,
    opacity_mult: float = 3.0,
    scale_mult: float = 1.0,
    static: bool = True,
    clean_streaks: bool = True,
) -> dict[str, Any]:
    """
    Log a 3DGS PLY or point cloud PLY to Rerun and return the loaded scene arrays.
    """
    scene = _read_ply_data(
        ply_file,
        opacity_mult=opacity_mult,
        scale_mult=scale_mult,
        clean_streaks=clean_streaks,
    )
    if scene["is_3dgs"]:
        rr.log(
            "world/gaussians",
            rr.GaussianSplats3D(
                centers=scene["centers"],
                scales=scene["scales"],
                quaternions=scene["quats"],
                colors=scene["colors"],
            ),
            static=static,
        )
    else:
        rr.log(
            "world/pointcloud",
            rr.Points3D(
                positions=scene["centers"],
                colors=scene["colors"],
                radii=scene["radius"],
            ),
            static=static,
        )
    return scene


def compute_temporal_diff(
    prev_scene: dict[str, Any],
    curr_scene: dict[str, Any],
    diff_threshold: float | None = None,
    rel_threshold: float = 0.015,
    min_opacity: float = 0.05,
) -> dict[str, Any]:
    """
    Compute 3D structural differences between two aligned scene snapshots using
    bidirectional nearest-neighbor distances (cKDTree).

    Returns a dictionary containing ``removed`` (splats present in prev_scene far
    from any splat in curr_scene), ``added`` (splats present in curr_scene far
    from any splat in prev_scene), and summary ``stats``.
    """
    p_mask = prev_scene["raw_opacity"] >= min_opacity
    c_mask = curr_scene["raw_opacity"] >= min_opacity

    p_centers = prev_scene["centers"][p_mask]
    c_centers = curr_scene["centers"][c_mask]

    def _subset(scene: dict[str, Any], idx_mask: np.ndarray, pick: np.ndarray) -> dict[str, Any]:
        return {
            "is_3dgs": scene["is_3dgs"],
            "centers": scene["centers"][idx_mask][pick],
            "scales": scene["scales"][idx_mask][pick],
            "quats": scene["quats"][idx_mask][pick],
            "radius": scene.get("radius", 0.01),
        }

    if len(p_centers) == 0 or len(c_centers) == 0:
        r_pick = np.ones(len(p_centers), dtype=bool)
        a_pick = np.ones(len(c_centers), dtype=bool)
        thresh = float(diff_threshold) if diff_threshold is not None else 0.0
        return {
            "removed": _subset(prev_scene, p_mask, r_pick),
            "added": _subset(curr_scene, c_mask, a_pick),
            "stats": {
                "threshold": thresh,
                "n_prev": len(p_centers),
                "n_curr": len(c_centers),
                "n_removed": int(r_pick.sum()),
                "n_added": int(a_pick.sum()),
                "median_chamfer": float("nan"),
            },
        }

    if diff_threshold is None:
        all_pts = np.concatenate([p_centers, c_centers], axis=0)
        p5, p95 = np.percentile(all_pts, 5, axis=0), np.percentile(all_pts, 95, axis=0)
        extent = float(np.linalg.norm(p95 - p5))
        thresh = max(1e-6, rel_threshold * extent)
    else:
        thresh = float(diff_threshold)

    tree_curr = cKDTree(c_centers)
    tree_prev = cKDTree(p_centers)
    d_prev_to_curr, _ = tree_curr.query(p_centers, workers=-1)
    d_curr_to_prev, _ = tree_prev.query(c_centers, workers=-1)

    rem_pick = d_prev_to_curr > thresh
    add_pick = d_curr_to_prev > thresh
    med_chamfer = 0.5 * (float(np.median(d_prev_to_curr)) + float(np.median(d_curr_to_prev)))

    return {
        "removed": _subset(prev_scene, p_mask, rem_pick),
        "added": _subset(curr_scene, c_mask, add_pick),
        "stats": {
            "threshold": thresh,
            "n_prev": len(p_centers),
            "n_curr": len(c_centers),
            "n_removed": int(rem_pick.sum()),
            "n_added": int(add_pick.sum()),
            "median_chamfer": med_chamfer,
        },
    }


def _log_diff_subset(entity_path: str, subset: dict[str, Any], rgba: tuple[int, int, int, int]) -> None:
    """Log a highlighted diff layer to Rerun, clearing stale points if empty."""
    centers = subset["centers"]
    if len(centers) == 0:
        rr.log(entity_path, rr.Clear(recursive=False), static=False)
        return

    colors = np.broadcast_to(np.array(rgba, dtype=np.uint8), (len(centers), 4)).copy()
    if subset["is_3dgs"]:
        rr.log(
            entity_path,
            rr.GaussianSplats3D(
                centers=centers,
                scales=subset["scales"],
                quaternions=subset["quats"],
                colors=colors,
            ),
            static=False,
        )
    else:
        rr.log(
            entity_path,
            rr.Points3D(
                positions=centers,
                colors=colors[:, :3],
                radii=subset.get("radius", 0.01),
            ),
            static=False,
        )


def log_temporal_diff(
    prev_scene: dict[str, Any],
    curr_scene: dict[str, Any],
    prev_year: int | float,
    curr_year: int | float,
    diff_threshold: float | None = None,
    rel_threshold: float = 0.015,
    min_opacity: float = 0.05,
) -> dict[str, Any]:
    """Compute and log 3D temporal change layers (added / removed) to Rerun."""
    diff = compute_temporal_diff(
        prev_scene,
        curr_scene,
        diff_threshold=diff_threshold,
        rel_threshold=rel_threshold,
        min_opacity=min_opacity,
    )
    _log_diff_subset("world/diff/removed", diff["removed"], (255, 80, 60, 230))
    _log_diff_subset("world/diff/added", diff["added"], (40, 220, 255, 230))

    st = diff["stats"]
    summary = (
        f"{prev_year} -> {curr_year}: removed={st['n_removed']:,} ({st['n_prev']:,} vis), "
        f"added={st['n_added']:,} ({st['n_curr']:,} vis), "
        f"thresh={st['threshold']:.4f}, median_chamfer={st['median_chamfer']:.4f}"
    )
    rr.log("world/diff/summary", rr.TextLog(summary), static=False)
    print(f"[Rerun] Diff {summary}")
    return diff


def log_cameras(workspace: Path, static: bool = True) -> None:
    """Log camera poses, pinhole intrinsics, and aligned RGB images from transforms.json."""
    transforms_file = workspace / "transforms.json"
    if not transforms_file.exists():
        return

    print(f"[Rerun] Logging camera poses from {transforms_file.name}...")
    with open(transforms_file, "r") as f:
        data = json.load(f)

    # Convert OpenGL (+Y up, -Z forward) back to OpenCV RDF for Rerun if tagged
    is_opengl = data.get("camera_convention") == "OPENGL"
    flip = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)

    for i, frame in enumerate(data.get("frames", [])):
        cam_path = f"world/cameras/camera_{i}"
        c2w = np.array(frame["transform_matrix"], dtype=np.float32)
        if is_opengl:
            c2w = c2w @ flip

        rr.log(
            cam_path,
            rr.Transform3D(
                translation=c2w[:3, 3],
                mat3x3=c2w[:3, :3],
                relation=rr.TransformRelation.ParentFromChild,
            ),
            static=static,
        )

        fl_x = float(frame.get("fl_x", data.get("fl_x", 800.0)))
        fl_y = float(frame.get("fl_y", data.get("fl_y", 800.0)))
        cx = float(frame.get("cx", data.get("cx", 400.0)))
        cy = float(frame.get("cy", data.get("cy", 300.0)))
        w = int(frame.get("w", data.get("w", 800)))
        h = int(frame.get("h", data.get("h", 600)))

        K = np.array([
            [fl_x, 0, cx],
            [0, fl_y, cy],
            [0, 0, 1],
        ], dtype=np.float32)

        rr.log(
            f"{cam_path}/pinhole",
            rr.Pinhole(
                image_from_camera=K,
                width=w,
                height=h,
                camera_xyz=rr.ViewCoordinates.RDF,
            ),
            static=static,
        )

        img_rel = frame.get("file_path", "")
        if img_rel:
            img_path = workspace / img_rel
            if img_path.is_file():
                img = cv2.imread(str(img_path))
                if img is not None:
                    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    rr.log(f"{cam_path}/pinhole/image", rr.Image(img_rgb), static=static)


def visualize(
    target_path: str | Path = "workspace",
    opacity_mult: float = 3.0,
    scale_mult: float = 1.0,
    save_rrd: str | Path | None = None,
    clean_streaks: bool = True,
) -> None:
    """
    Launch interactive 3D viewer in Rerun for a workspace folder or PLY file.

    Args:
        target_path: Path to workspace folder (containing scene_3dgs.ply and transforms.json)
                     or direct path to a .ply file.
        opacity_mult: Multiplier for splat opacity (default 3.0 to make surfaces solid).
        scale_mult: Multiplier for splat scales/radii (default 1.0).
        save_rrd: Optional path to save a .rrd recording instead of spawning the GUI.
        clean_streaks: Filter oversized needle/haze splats (default True).
    """
    ply_file, workspace = _resolve_target(target_path)

    print(f"[Rerun] Initializing viewer for: {ply_file.name}")
    _init_rerun("3dgs_visualizer", save_rrd=save_rrd)

    # Set coordinate system convention to RDF (Right, Down, Forward - OpenCV standard)
    rr.log("world", rr.ViewCoordinates.RDF, static=True)

    log_kwargs = {"opacity_mult": opacity_mult, "scale_mult": scale_mult}
    if not clean_streaks:
        log_kwargs["clean_streaks"] = False
    log_ply_file(ply_file, **log_kwargs)
    log_cameras(workspace, static=True)
    print("[Rerun] Scene loaded successfully! Displaying in Rerun viewer.")


def _set_year_time(year: int | float) -> None:
    """Set the Rerun 'year' timeline using integer sequence for whole years."""
    if float(year).is_integer():
        rr.set_time("year", sequence=int(year))
    else:
        rr.set_time("year", duration=float(year))


def visualize_timeline(
    year_targets: list[tuple[int | float, str | Path]],
    opacity_mult: float = 3.0,
    scale_mult: float = 1.0,
    save_rrd: str | Path | None = None,
    clean_streaks: bool = True,
    show_diff: bool = False,
    diff_threshold: float | None = None,
    rel_diff_threshold: float = 0.015,
    min_diff_opacity: float = 0.05,
) -> None:
    """
    Launch interactive 4D Rerun viewer scrubbing across multiple years on a ``year`` timeline.

    Args:
        year_targets: List of ``(year, workspace_or_ply_path)`` pairs.
        opacity_mult: Multiplier for splat opacity (default 3.0).
        scale_mult: Multiplier for splat scales/radii (default 1.0).
        save_rrd: Optional path to save a .rrd recording instead of spawning the GUI.
        clean_streaks: Filter oversized needle/haze splats (default True).
        show_diff: Compute and log toggleable 3D temporal change layers (world/diff/added
                   and world/diff/removed) between consecutive years.
        diff_threshold: Explicit Euclidean distance threshold for 3D diff; if None, uses
                        ``rel_diff_threshold`` * scene extent.
        rel_diff_threshold: Relative bounding-extent threshold when diff_threshold is None.
        min_diff_opacity: Minimum raw opacity for splats included in 3D diff matching.
    """
    if not year_targets:
        raise ValueError("year_targets must contain at least one (year, path) entry")

    resolved = [
        (int(y) if float(y).is_integer() else float(y), *_resolve_target(p))
        for y, p in sorted(year_targets, key=lambda item: float(item[0]))
    ]

    print(f"[Rerun] Initializing 4D timeline viewer for years: {[y for y, _, _ in resolved]}")
    _init_rerun("4d_time_machine_visualizer", save_rrd=save_rrd)
    rr.log("world", rr.ViewCoordinates.RDF, static=True)

    prev_year: int | float | None = None
    prev_scene: dict[str, Any] | None = None
    for year, ply_file, workspace in resolved:
        _set_year_time(year)
        log_kwargs: dict[str, Any] = {
            "opacity_mult": opacity_mult,
            "scale_mult": scale_mult,
            "static": False,
        }
        if not clean_streaks:
            log_kwargs["clean_streaks"] = False
        curr_scene = log_ply_file(ply_file, **log_kwargs)
        log_cameras(workspace, static=False)

        if show_diff:
            if prev_scene is None:
                rr.log("world/diff", rr.Clear(recursive=True), static=False)
            else:
                log_temporal_diff(
                    prev_scene,
                    curr_scene,
                    prev_year,
                    year,
                    diff_threshold=diff_threshold,
                    rel_threshold=rel_diff_threshold,
                    min_opacity=min_diff_opacity,
                )
            prev_year = year
            prev_scene = curr_scene

    print("[Rerun] 4D timeline loaded successfully! Use the 'year' timeline slider in Rerun to scrub.")


# Alias for backward compatibility
visualize_splats = visualize


def _parse_timeline_arg(entry: str) -> tuple[int | float, Path]:
    if ":" not in entry:
        raise argparse.ArgumentTypeError(f"Expected YEAR:PATH (e.g. 2016:ws_2016), got {entry!r}")
    year_str, path_str = entry.split(":", 1)
    y = float(year_str)
    return (int(y) if y.is_integer() else y), Path(path_str)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="3D/4D Gaussian Splatting Visualizer with Rerun")
    parser.add_argument("target", nargs="?", default="workspace",
                        help="Path to workspace folder or .ply file")
    parser.add_argument("--timeline", nargs="+", type=_parse_timeline_arg,
                        help="Multi-year timeline entries as YEAR:PATH (e.g. 2016:ws_2016 2021:ws_2021)")
    parser.add_argument("--opacity_mult", type=float, default=3.0,
                        help="Multiplier for splat opacity (default 3.0 to reduce transparency)")
    parser.add_argument("--scale_mult", type=float, default=1.0,
                        help="Multiplier for splat scale/size (default 1.0)")
    parser.add_argument("--save_rrd", type=Path, default=None,
                        help="Save recording to a .rrd file instead of spawning the GUI")
    parser.add_argument("--no_clean_streaks", action="store_true",
                        help="Disable oversized needle/haze outlier filtering")
    parser.add_argument("--show_diff", action="store_true",
                        help="Log 3D temporal change layers (world/diff/added and world/diff/removed)")
    parser.add_argument("--diff_threshold", type=float, default=None,
                        help="Explicit spatial distance threshold for 3D diff (default: adaptive 1.5%% of extent)")
    args = parser.parse_args()

    if args.timeline:
        visualize_timeline(
            args.timeline,
            opacity_mult=args.opacity_mult,
            scale_mult=args.scale_mult,
            save_rrd=args.save_rrd,
            clean_streaks=not args.no_clean_streaks,
            show_diff=args.show_diff,
            diff_threshold=args.diff_threshold,
        )
    else:
        visualize(
            args.target,
            opacity_mult=args.opacity_mult,
            scale_mult=args.scale_mult,
            save_rrd=args.save_rrd,
            clean_streaks=not args.no_clean_streaks,
        )
