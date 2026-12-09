#!/usr/bin/env python
"""Feed-forward 3D Gaussian splats of a generated camera path with AnySplat (Jiang et al. 2025), one per date.

AnySplat predicts pixel-aligned (then voxelised) 3D Gaussians and the cameras from uncalibrated images in one forward
pass, with no per-scene optimisation: a better fit than optimising 3DGS on our short camera paths, where 21 frames
with a small baseline let an optimiser overfit (floaters as soon as the camera leaves the path). For each date folder
of a path (``scripts/mvgen/render_path.py``), the frames go through AnySplat (448 x 448, its preprocessing), and the
Gaussians are rendered along a new camera path built from AnySplat's own predicted cameras of that date
(:func:`along_path`: their positions and orientations interpolated, swaying up and down off the generated path),
so the dates move the same way. Also renders the input cameras to measure how well the
feed-forward Gaussians reproduce the frames.

Writes ``<out>/<date>/gaussians.ply`` (AnySplat's export), ``<out>/<date>/fit.json`` and, for the dates together,
``<out>/flythrough.mp4`` / ``.gif``. Runs in ``external/AnySplat/.venv`` (weights ``lhjiang/anysplat``):

    external/AnySplat/.venv/bin/python scripts/recon/anysplat_path.py \\
        --path data/experiments/mvgen/multi/ms1/path_nd_apse_f21 --dates 2016 2021 --out data/recon/nd_apse_anysplat
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
ANYSPLAT = REPO / "external" / "AnySplat"


def along_path(c2w: np.ndarray, n: int, overshoot: float, sway: float, lift: float = 0.0,
               t_end: float = 1.0) -> np.ndarray:
    """``n`` cameras along the predicted cameras ``c2w`` (positions linear, orientations slerp; the end segments
    continued by ``overshoot`` of the path), each moved up and down by ``sway`` of the path length (one period) and
    raised by ``lift`` of it; ``t_end`` < 1 stops the path early (a fraction of it)."""
    from scipy.spatial.transform import Rotation, Slerp
    s = np.linspace(0, 1, len(c2w))
    slerp = Slerp(s, Rotation.from_matrix(c2w[:, :3, :3])) if len(c2w) > 1 else None
    centres = c2w[:, :3, 3]
    # Average OpenCV camera -Y axis as world "up"; fall back if degenerate.
    up = -c2w[:, :3, 1].mean(0)
    up_norm = np.linalg.norm(up)
    up = up / up_norm if up_norm > 1e-8 else np.array([0.0, -1.0, 0.0], dtype=c2w.dtype)
    length = np.linalg.norm(np.diff(centres, axis=0), axis=1).sum()
    denom = max(n - 1, 1)
    out = []
    for k, t in enumerate(np.linspace(-overshoot, t_end + (overshoot if t_end >= 1 else 0.0), n)):
        # Linearly extrapolate past path endpoints when overshoot > 0.
        if t < 0 and len(c2w) > 1:
            eye = centres[0] + t / s[1] * (centres[1] - centres[0])
        elif t > 1 and len(c2w) > 1:
            eye = centres[-1] + (t - 1) / (1 - s[-2]) * (centres[-1] - centres[-2])
        else:
            eye = np.array([np.interp(t, s, centres[:, i]) for i in range(3)])
        pose = np.eye(4)
        pose[:3, :3] = slerp([min(max(t, 0.0), 1.0)]).as_matrix()[0] if slerp is not None else c2w[0, :3, :3]
        pose[:3, 3] = eye + sway * length * np.sin(2 * np.pi * k / denom) * up + lift * length * up
        out.append(pose)
    return np.stack(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--dates", nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--video-frames", type=int, default=120)
    p.add_argument("--overshoot", type=float, default=0.0)
    p.add_argument("--sway", type=float, default=0.03)
    p.add_argument("--lift", type=float, default=0.0, help="raise every camera by this fraction of the path length")
    p.add_argument("--t-end", type=float, default=1.0, help="stop at this fraction of the path")
    p.add_argument("--window", type=float, nargs=3, metavar=("CX", "CY", "SIZE"),
                   help="frame the video with this square window of the image (centre x, y and side, in [0, 1]); "
                        "rendered through the intrinsics, so at full resolution")
    p.add_argument("--window-end", type=float, nargs=3, metavar=("CX", "CY", "SIZE"),
                   help="the window at the last frame: the video glides from --window to it (a zoom onto a region)")
    p.add_argument("--window-from", type=float, default=0.6, help="fraction of the video where the glide starts")
    args = p.parse_args()
    sys.path.insert(0, str(ANYSPLAT))
    sys.path.insert(0, str(REPO / "scripts" / "recon"))
    from src.model.model.anysplat import AnySplat
    from src.utils.image import process_image
    import imageio.v2 as imageio
    from PIL import Image

    device = "cuda"
    model = AnySplat.from_pretrained("lhjiang/anysplat").to(device).eval()
    for param in model.parameters():
        param.requires_grad = False
    n_frames = len(list((args.path / args.dates[0]).glob("frame_*.png")))
    videos, summary = {}, {}
    for date in args.dates:
        out = args.out / date
        out.mkdir(parents=True, exist_ok=True)
        frames = [args.path / date / f"frame_{j:02d}.png" for j in range(n_frames)]
        images = torch.stack([process_image(str(f)) for f in frames])[None].to(device)     # [1, V, 3, 448, 448]
        _, v, _, h, w = images.shape
        with torch.no_grad():
            gaussians, pose = model.inference((images + 1) * 0.5)
        ext, intr = pose["extrinsic"], pose["intrinsic"]           # [1, V, 4, 4] camera-to-world, [1, V, 3, 3] normalised
        with torch.no_grad():
            back = model.decoder.forward(gaussians, ext, intr.float(), torch.full((1, v), 0.1, device=device),
                                         torch.full((1, v), 100.0, device=device), (h, w))
        target = (images[0] + 1) * 0.5
        psnr = (-10 * torch.log10(((back.color[0].clamp(0, 1) - target) ** 2).mean(dim=(1, 2, 3)))).tolist()
        try:
            from src.model.ply_export import export_ply
            # Convert AnySplat [0, 1] probability opacities to logits for standard 3DGS viewers
            opacities_logit = torch.logit(gaussians.opacities[0].clamp(1e-4, 1.0 - 1e-4))
            export_ply(gaussians.means[0], gaussians.scales[0], gaussians.rotations[0], gaussians.harmonics[0],
                       opacities_logit, out / "gaussians.ply")
        except Exception as error:          # the PLY is a bonus; the video is the point
            print(f"{date}: no PLY ({error})")
        c2w = ext[0].double().cpu().numpy()
        path = torch.from_numpy(along_path(c2w, args.video_frames, args.overshoot, args.sway, args.lift,
                                           args.t_end)).float().to(device)
        k = intr[0].mean(0, keepdim=True).repeat(len(path), 1, 1).float()
        if args.window or args.window_end:              # framing windows (normalised intrinsics: x' = (x - x0) / s)
            w0 = np.array(args.window or (0.5, 0.5, 1.0))
            w1 = np.array(args.window_end or w0)
            u = np.clip((np.linspace(0, 1, len(path)) - args.window_from) / max(1e-6, 1 - args.window_from), 0, 1)
            u = 3 * u ** 2 - 2 * u ** 3
            win = w0[None] + u[:, None] * (w1 - w0)[None]                       # [n, 3]: cx, cy, side
            side = torch.from_numpy(win[:, 2]).float().to(device)
            x0 = torch.from_numpy(win[:, 0] - win[:, 2] / 2).float().to(device)
            y0 = torch.from_numpy(win[:, 1] - win[:, 2] / 2).float().to(device)
            k = k.clone()
            k[:, 0, 0], k[:, 1, 1] = k[:, 0, 0] / side, k[:, 1, 1] / side
            k[:, 0, 2], k[:, 1, 2] = (k[:, 0, 2] - x0) / side, (k[:, 1, 2] - y0) / side
        frames_out = []
        with torch.no_grad():
            for i in range(0, len(path), 20):
                part = model.decoder.forward(gaussians, path[None, i:i + 20], k[None, i:i + 20],
                                             torch.full((1, len(path[i:i + 20])), 0.1, device=device),
                                             torch.full((1, len(path[i:i + 20])), 100.0, device=device), (h, w))
                frames_out.append(part.color[0].clamp(0, 1))
        videos[date] = (torch.cat(frames_out).permute(0, 2, 3, 1).cpu().numpy() * 255).astype(np.uint8)
        summary[date] = {"frames": v, "gaussians": int(gaussians.means.shape[1]),
                         "input_view_psnr_mean": float(np.mean(psnr)), "input_view_psnr": psnr}
        (out / "fit.json").write_text(json.dumps(summary[date], indent=1))
        print(f"{date}: {summary[date]['gaussians']} Gaussians, input views re-rendered at "
              f"{summary[date]['input_view_psnr_mean']:.2f} dB", flush=True)
    video = [np.concatenate([videos[d][i] for d in args.dates], 1) for i in range(args.video_frames)]
    imageio.mimwrite(args.out / "flythrough.mp4", video, fps=24, quality=8)
    imageio.mimwrite(args.out / "flythrough.gif", [np.asarray(Image.fromarray(f).resize((f.shape[1] * 320 // h, 320)))
                                                   for f in video[::2]], duration=1 / 12, loop=0)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
