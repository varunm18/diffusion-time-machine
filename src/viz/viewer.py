"""
Interactive 3D Gaussian Splatting and Scene Visualizer using Rerun.

Renders 3D Gaussian Splats (with native EWA splatting), sparse/dense point clouds,
camera frustums, intrinsics, and aligned input images in a unified coordinate frame,
with optional multi-year timeline scrubbing.
"""

import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from plyfile import PlyData
import rerun as rr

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


def log_ply_file(
    ply_file: Path,
    opacity_mult: float = 3.0,
    scale_mult: float = 1.0,
    static: bool = True,
    clean_streaks: bool = True,
) -> None:
    """
    Log a 3DGS PLY or point cloud PLY to Rerun.

    Automatically identifies Gaussian Splats vs standard point clouds:
    - For 3DGS: extracts positions, rotations (quaternions), scales, SH colors,
      and applies opacity scaling so splats appear solid and non-translucent.
    - For Point Clouds: computes an adaptive sphere radius so points render as
      solid 3D spheres instead of 1-pixel screen dots.
    """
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

        # Opacity (sigmoid) with opacity multiplier to prevent see-through output
        raw_opacity = 1.0 / (1.0 + np.exp(-v["opacity"]))
        if clean_streaks:
            keep = _filter_streak_mask(centers, scales, raw_opacity)
            dropped = int((~keep).sum())
            if dropped > 0:
                centers, scales, quats = centers[keep], scales[keep], quats[keep]
                r, g, b, raw_opacity = r[keep], g[keep], b[keep], raw_opacity[keep]
                print(f"[Rerun] Filtered {dropped:,} outlier streak/haze splats ({len(centers):,} kept).")

        boosted_opacity = np.clip(raw_opacity * opacity_mult, 0.0, 1.0) * 255.0
        colors = np.stack([r, g, b, boosted_opacity], axis=-1).astype(np.uint8)

        rr.log(
            "world/gaussians",
            rr.GaussianSplats3D(
                centers=centers,
                scales=scales,
                quaternions=quats,
                colors=colors,
            ),
            static=static,
        )
    else:
        print(f"[Rerun] Detected point cloud ({len(v):,} points).")
        pts = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
        if "red" in prop_names and "green" in prop_names and "blue" in prop_names:
            colors = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.uint8)
        else:
            colors = np.full((len(pts), 3), 200, dtype=np.uint8)

        bbox_diag = np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)) if len(pts) > 0 else 1.0
        radius = max(0.005, float(bbox_diag / 400.0))

        rr.log(
            "world/pointcloud",
            rr.Points3D(
                positions=pts,
                colors=colors,
                radii=radius,
            ),
            static=static,
        )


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
        img_path = workspace / img_rel
        if img_path.exists():
            img = cv2.imread(str(img_path))
            if img is not None:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                rr.log(f"{cam_path}/pinhole/image", rr.Image(img_rgb), static=static)


def visualize(
    target_path: str | Path = "workspace",
    opacity_mult: float = 3.0,
    scale_mult: float = 1.0,
    save_rrd: str | Path | None = None,
) -> None:
    """
    Launch interactive 3D viewer in Rerun for a workspace folder or PLY file.

    Args:
        target_path: Path to workspace folder (containing scene_3dgs.ply and transforms.json)
                     or direct path to a .ply file.
        opacity_mult: Multiplier for splat opacity (default 3.0 to make surfaces solid).
        scale_mult: Multiplier for splat scales/radii (default 1.0).
        save_rrd: Optional path to save a .rrd recording instead of spawning the GUI.
    """
    ply_file, workspace = _resolve_target(target_path)

    print(f"[Rerun] Initializing viewer for: {ply_file.name}")
    _init_rerun("3dgs_visualizer", save_rrd=save_rrd)

    # Set coordinate system convention to RDF (Right, Down, Forward - OpenCV standard)
    rr.log("world", rr.ViewCoordinates.RDF, static=True)

    log_ply_file(ply_file, opacity_mult=opacity_mult, scale_mult=scale_mult)
    log_cameras(workspace, static=True)
    print("[Rerun] Scene loaded successfully! Displaying in Rerun viewer.")


def visualize_timeline(
    year_targets: list[tuple[int, str | Path]],
    opacity_mult: float = 3.0,
    scale_mult: float = 1.0,
    save_rrd: str | Path | None = None,
) -> None:
    """
    Launch interactive 4D Rerun viewer scrubbing across multiple years on a ``year`` timeline.

    Args:
        year_targets: List of ``(year, workspace_or_ply_path)`` pairs.
        opacity_mult: Multiplier for splat opacity (default 3.0).
        scale_mult: Multiplier for splat scales/radii (default 1.0).
        save_rrd: Optional path to save a .rrd recording instead of spawning the GUI.
    """
    if not year_targets:
        raise ValueError("year_targets must contain at least one (year, path) entry")

    resolved = [(int(y), *_resolve_target(p)) for y, p in sorted(year_targets, key=lambda item: int(item[0]))]

    print(f"[Rerun] Initializing 4D timeline viewer for years: {[y for y, _, _ in resolved]}")
    _init_rerun("4d_time_machine_visualizer", save_rrd=save_rrd)
    rr.log("world", rr.ViewCoordinates.RDF, static=True)

    for year, ply_file, workspace in resolved:
        rr.set_time("year", sequence=year)
        log_ply_file(ply_file, opacity_mult=opacity_mult, scale_mult=scale_mult, static=False)
        log_cameras(workspace, static=False)

    print("[Rerun] 4D timeline loaded successfully! Use the 'year' timeline slider in Rerun to scrub.")


# Alias for backward compatibility
visualize_splats = visualize


def _parse_timeline_arg(entry: str) -> tuple[int, Path]:
    if ":" not in entry:
        raise argparse.ArgumentTypeError(f"Expected YEAR:PATH (e.g. 2016:ws_2016), got {entry!r}")
    year_str, path_str = entry.split(":", 1)
    return int(year_str), Path(path_str)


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
    args = parser.parse_args()

    if args.timeline:
        visualize_timeline(
            args.timeline,
            opacity_mult=args.opacity_mult,
            scale_mult=args.scale_mult,
            save_rrd=args.save_rrd,
        )
    else:
        visualize(
            args.target,
            opacity_mult=args.opacity_mult,
            scale_mult=args.scale_mult,
            save_rrd=args.save_rrd,
        )
