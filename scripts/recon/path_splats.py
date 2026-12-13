#!/usr/bin/env python
"""3D Gaussian splats of a generated camera path (``scripts/mvgen/render_path.py``), one per date, same cameras.

For each date folder of a path (``<path>/<date>/frame_XX.png``, cameras in ``<path>/cameras.json``):

1. **VGGT-Omega** (feed-forward; ``VGGT_OMEGA_ROOT``, checkpoint ``vggt_omega_1b_512.pt``) predicts a depth map,
   its confidence and a camera for every generated frame. The frames are unprojected with VGGT's own cameras into
   one coloured point cloud, which is moved into the path's world by the similarity that maps VGGT's cameras onto
   the path's known cameras (rotation from the camera orientations, scale and translation from the centres).
2. The confident points (``--conf-quantile``) initialise 3D Gaussians (colour, opacity 0.5, isotropic size of the
   pixel footprint), which **gsplat** refines on the frames with the path's exact cameras (``--iters``; L1 + 0.2 D-SSIM,
   no densification). ``--iters 0`` keeps the purely feed-forward splats.

Writes ``<out>/<date>/splats.ply`` (the usual 3DGS PLY: position, SH DC colour, opacity logit, log scales,
quaternion), ``points_vggt.ply`` (the raw feed-forward cloud), ``fit.json`` (alignment error, training-view PSNR);
and for all dates together ``<out>/flythrough.mp4`` / ``.gif`` (the dates side by side along a new camera path that
goes a little beyond both ends of the generated one and sways up and down) and ``<out>/splats.rrd`` (Rerun: Gaussian centres per date on a ``year`` timeline, and
the cameras). Runs in ``external/recon_env`` (torch 2.4, gsplat 1.4) on one GPU:

    VGGT_OMEGA_ROOT=/vulcanscratch/ltahboub/vggt-omega external/recon_env/.venv/bin/python scripts/recon/path_splats.py \\
        --path data/experiments/mvgen/multi/ms1/path_nd_apse_f21 --dates 2016 2021 --out data/recon/nd_apse
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CKPT_NAME = "vggt_omega_1b_512.pt"
HF_SNAPSHOTS = Path("/vulcanscratch/ltahboub/.hf-cache/hub/models--facebook--VGGT-Omega/snapshots")


# ----------------------------------------------------------------------------- geometry
def similarity(src_c2w: np.ndarray, dst_c2w: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """``(s, R, t)`` with ``dst ~ s R src + t`` for camera centres, R from the cameras' orientations."""
    M = sum(d[:3, :3] @ s[:3, :3].T for s, d in zip(src_c2w, dst_c2w))
    U, _, Vt = np.linalg.svd(M)
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    a, b = (R @ src_c2w[:, :3, 3].T).T, dst_c2w[:, :3, 3]
    ac, bc = a - a.mean(0), b - b.mean(0)
    s = float((ac * bc).sum() / (ac * ac).sum())
    t = b.mean(0) - s * a.mean(0)
    return s, R, t


def aligned_cloud(v: dict, path_c2w: np.ndarray, conf_quantile: float, max_points: int, rng: np.random.Generator
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """VGGT's cloud ``v`` (of :func:`vggt_points`) in the path's world: ``(points [P, 3], rgb [P, 3], footprint [P],
    s, align_err)``. The similarity ``s, R, t`` maps VGGT's cameras onto ``path_c2w``; ``align_err`` is the mean distance
    of the moved camera centres from the path's, as a share of the path's extent. The least confident
    ``conf_quantile`` of the pixels is dropped, and at most ``max_points`` of the rest are kept (drawn with ``rng``).
    ``footprint``: a pixel's size at its depth (depth / focal), in path units."""
    s, R, t = similarity(v["c2w"], path_c2w)
    aligned = s * np.einsum("ij,nhwj->nhwi", R, v["points"]) + t
    moved = s * np.einsum("ij,nj->ni", R, v["c2w"][:, :3, 3]) + t
    align_err = float(np.linalg.norm(moved - path_c2w[:, :3, 3], axis=1).mean()
                      / np.linalg.norm(np.ptp(path_c2w[:, :3, 3], 0)))
    keep = v["conf"] >= np.quantile(v["conf"], conf_quantile)
    pts, rgb = aligned[keep], v["rgb"][keep]
    # pixel footprint: depth / focal, in path units
    foot = (s * v["depth"] / v["K"][:, 0, 0][:, None, None])[keep]
    if len(pts) > max_points:
        pick = rng.choice(len(pts), max_points, replace=False)
        pts, rgb, foot = pts[pick], rgb[pick], foot[pick]
    return pts, rgb, foot, s, align_err


def vggt_points(frames: list[Path], device: str) -> dict:
    root = os.environ.get("VGGT_OMEGA_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    ckpt = next(HF_SNAPSHOTS.glob(f"*/{CKPT_NAME}"))
    model = VGGTOmega().to(device).eval()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    images = load_and_preprocess_images([str(f) for f in frames], image_resolution=512).to(device)
    with torch.inference_mode():
        pred = model(images[None] if images.dim() == 4 else images)
    H, W = pred["images"].shape[-2:]
    ext, K = encoding_to_camera(pred["pose_enc"], (H, W))
    depth = pred["depth"].reshape(len(frames), H, W).float().cpu().numpy()
    conf = pred["depth_conf"].reshape(len(frames), H, W).float().cpu().numpy()
    rgb = pred["images"].reshape(len(frames), 3, H, W).permute(0, 2, 3, 1).float().cpu().numpy()
    w2c = np.tile(np.eye(4), (len(frames), 1, 1))
    w2c[:, :3, :] = ext.reshape(-1, 3, 4).double().cpu().numpy()
    K = K.reshape(-1, 3, 3).double().cpu().numpy()
    c2w = np.linalg.inv(w2c)
    v, u = np.meshgrid(np.arange(H) + 0.5, np.arange(W) + 0.5, indexing="ij")
    pts = []
    for i in range(len(frames)):
        rays = np.stack([(u - K[i, 0, 2]) / K[i, 0, 0], (v - K[i, 1, 2]) / K[i, 1, 1], np.ones_like(u)], -1)
        cam = rays * depth[i][..., None]
        pts.append(cam @ c2w[i, :3, :3].T + c2w[i, :3, 3])
    del model
    torch.cuda.empty_cache()
    return {"points": np.stack(pts), "rgb": rgb, "conf": conf, "c2w": c2w, "K": K, "depth": depth, "hw": (H, W)}


# ----------------------------------------------------------------------------- splats
def ssim_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """1 - SSIM of two [3, H, W] images (Gaussian window 11, sigma 1.5)."""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / 4.5)
    w = (g[:, None] @ g[None]) / g.sum() ** 2
    w = w.expand(3, 1, 11, 11)
    blur = lambda x: F.conv2d(x[None], w, padding=5, groups=3)[0]
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return 1 - (((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))).mean()


def fit_splats(means, colors, sizes, images, viewmats, Ks, iters: int, device: str) -> dict:
    from gsplat import rasterization
    n = len(means)
    params = {
        "means": torch.tensor(means, dtype=torch.float32, device=device),
        "log_scales": torch.log(torch.tensor(sizes, dtype=torch.float32, device=device))[:, None].repeat(1, 3),
        "quats": torch.tensor([[1.0, 0, 0, 0]], device=device).repeat(n, 1),
        "opacity_logits": torch.zeros(n, device=device),
        "colors_logit": torch.logit(torch.tensor(colors, dtype=torch.float32, device=device).clamp(0.01, 0.99)),
    }
    spread = float(np.linalg.norm(np.ptp(means, 0)))
    lrs = {"means": 1.6e-4 * spread, "log_scales": 5e-3, "quats": 1e-3, "opacity_logits": 5e-2, "colors_logit": 1e-2}
    for p in params.values():
        p.requires_grad_(True)
    opt = torch.optim.Adam([{"params": [params[k]], "lr": lrs[k]} for k in params])
    H, W = images.shape[-2:]

    def render(view, K):
        out, alpha, _ = rasterization(params["means"], F.normalize(params["quats"], dim=-1), params["log_scales"].exp(),
                                      params["opacity_logits"].sigmoid(), params["colors_logit"].sigmoid(),
                                      view[None], K[None], W, H, render_mode="RGB")
        return out[0].permute(2, 0, 1)

    for step in range(iters):
        i = step % len(images)
        pred = render(viewmats[i], Ks[i])
        loss = 0.8 * (pred - images[i]).abs().mean() + 0.2 * ssim_loss(pred, images[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        psnr = [float(-10 * torch.log10(((render(viewmats[i], Ks[i]).clamp(0, 1) - images[i]) ** 2).mean()))
                for i in range(len(images))]
    return {"params": {k: v.detach() for k, v in params.items()}, "train_psnr": psnr, "render": render}


def write_splat_ply(path: Path, p: dict) -> None:
    from plyfile import PlyData, PlyElement
    means = p["means"].cpu().numpy()
    c0 = 0.28209479177387814
    dc = (p["colors_logit"].sigmoid().cpu().numpy() - 0.5) / c0
    fields = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity",
              "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.concatenate([means, np.zeros_like(means), dc, p["opacity_logits"].cpu().numpy()[:, None],
                           p["log_scales"].cpu().numpy(), F.normalize(p["quats"], dim=-1).cpu().numpy()], 1)
    vertex = np.empty(len(means), dtype=[(f, "f4") for f in fields])
    for k, f in enumerate(fields):
        vertex[f] = data[:, k]
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))


def write_point_ply(path: Path, pts: np.ndarray, rgb: np.ndarray) -> None:
    from plyfile import PlyData, PlyElement
    vertex = np.empty(len(pts), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = pts.T
    vertex["red"], vertex["green"], vertex["blue"] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8).T
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))


# ----------------------------------------------------------------------------- novel path
def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """OpenCV camera-to-world looking from ``eye`` at ``target`` (y down)."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    c2w[:3, :3] = np.stack([x, y, z], 1)
    c2w[:3, 3] = eye
    return c2w


def novel_path(c2w: np.ndarray, target: np.ndarray, n: int, overshoot: float = 0.12, sway: float = 0.04) -> np.ndarray:
    """A path that sweeps ``overshoot`` beyond both ends of the generated one (straight on along its end segments) and sways
    up and down around it, always looking at ``target``."""
    centres = c2w[:, :3, 3]
    up = -c2w[:, :3, 1].mean(0)
    up /= np.linalg.norm(up)
    s = np.linspace(0, 1, len(centres))
    eyes = []
    for t in np.linspace(-overshoot, 1 + overshoot, n):
        if t < 0:
            eyes.append(centres[0] + t / (s[1] - s[0]) * (centres[1] - centres[0]))
        elif t > 1:
            eyes.append(centres[-1] + (t - 1) / (s[-1] - s[-2]) * (centres[-1] - centres[-2]))
        else:
            eyes.append(np.array([np.interp(t, s, centres[:, k]) for k in range(3)]))
    eyes = np.stack(eyes)
    length = np.linalg.norm(np.diff(centres, axis=0), axis=1).sum()
    eyes = eyes + np.outer(sway * length * np.sin(np.linspace(0, 2 * np.pi, n)), up)
    return np.stack([look_at(e, target, up) for e in eyes])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--conf-quantile", type=float, default=0.3, help="drop the least confident fraction of pixels")
    p.add_argument("--max-points", type=int, default=600_000)
    p.add_argument("--video-frames", type=int, default=120)
    p.add_argument("--overshoot", type=float, default=0.12, help="how far the video's path leaves the generated one at each end")
    args = p.parse_args()
    device = "cuda"
    cams = json.loads((args.path / "cameras.json").read_text())
    frames_cams = [c for c in cams["cameras"] if c["kind"] == "frame"]
    path_c2w = np.array([c["c2w"] for c in frames_cams])
    path_K = np.array([c["K"] for c in frames_cams])
    res = frames_cams[0]["width"]
    rng = np.random.default_rng(0)
    results, renders = {}, {}
    for date in args.dates:
        out = args.out / date
        out.mkdir(parents=True, exist_ok=True)
        frames = [args.path / date / f"frame_{j:02d}.png" for j in range(len(frames_cams))]
        v = vggt_points(frames, device)
        pts, rgb, foot, s, align_err = aligned_cloud(v, path_c2w, args.conf_quantile, args.max_points, rng)
        write_point_ply(out / "points_vggt.ply", pts, rgb)
        images = torch.stack([torch.from_numpy(np.asarray(Image.open(f).convert("RGB"), dtype=np.float32) / 255)
                              .permute(2, 0, 1) for f in frames]).to(device)
        viewmats = torch.from_numpy(np.linalg.inv(path_c2w)).float().to(device)
        Ks = torch.from_numpy(path_K).float().to(device)
        fit = fit_splats(pts, rgb, np.maximum(foot, 1e-6), images, viewmats, Ks, args.iters, device)
        write_splat_ply(out / "splats.ply", fit["params"])
        results[date] = {"vggt_to_path_scale": s, "camera_alignment_error_rel": align_err, "points": int(len(pts)),
                         "iters": args.iters, "train_psnr_mean": float(np.mean(fit["train_psnr"])),
                         "train_psnr": fit["train_psnr"]}
        (out / "fit.json").write_text(json.dumps(results[date], indent=1))
        print(f"{date}: {len(pts)} points, camera alignment error {align_err:.3%} of the path, "
              f"training-view PSNR {np.mean(fit['train_psnr']):.2f} dB", flush=True)
        renders[date] = fit
    # the same new camera path through every date's splats
    target = np.median(np.concatenate([renders[d]["params"]["means"].cpu().numpy() for d in args.dates]), 0)
    novel = novel_path(path_c2w, target, args.video_frames, args.overshoot)
    K = torch.from_numpy(path_K.mean(0)).float().to(device)
    video = []
    with torch.no_grad():
        for c2w in novel:
            view = torch.from_numpy(np.linalg.inv(c2w)).float().to(device)
            row = [(renders[d]["render"](view, K).clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                   for d in args.dates]
            video.append(np.concatenate(row, 1))
    import imageio.v2 as imageio
    imageio.mimwrite(args.out / "flythrough.mp4", video, fps=24, quality=8)
    small = [np.asarray(Image.fromarray(f).resize((f.shape[1] * 320 // res, 320))) for f in video[::2]]
    imageio.mimwrite(args.out / "flythrough.gif", small, duration=1 / 12, loop=0)
    try:
        import rerun as rr
        rr.init("diffusion_time_machine_splats")
        rr.save(str(args.out / "splats.rrd"))
        for k, date in enumerate(args.dates):
            rr.set_time_sequence("year", int(float(date)))
            prm = renders[date]["params"]
            rr.log("world/splats", rr.Points3D(prm["means"].cpu().numpy(),
                                                colors=(prm["colors_logit"].sigmoid().cpu().numpy() * 255).astype(np.uint8),
                                                radii=prm["log_scales"].exp().mean(1).cpu().numpy()))
        for j, c2w in enumerate(path_c2w):
            rr.log(f"world/cameras/{j}", rr.Transform3D(translation=c2w[:3, 3], mat3x3=c2w[:3, :3]), static=True)
            rr.log(f"world/cameras/{j}", rr.Pinhole(image_from_camera=path_K[j], resolution=[res, res]), static=True)
    except Exception as error:      # the viewer file is a bonus
        print(f"no Rerun file: {error}")
    (args.out / "summary.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
