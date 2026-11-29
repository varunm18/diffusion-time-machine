#!/usr/bin/env python
"""Smoother videos of a camera-path render: RIFE 4.7 frame interpolation between consecutive generated frames.

Reads a ``render_path.py`` output (``<path>/<date>/frame_XX.png``, ``ref_X.png``, ``cameras.json``) and writes the
same layout to ``--out`` with ``--factor - 1`` interpolated frames between every pair of generated frames; the
generated frames themselves are kept unchanged (every ``factor``-th output frame is one). The result can go straight
to ``share_path.py`` (use a higher ``--fps``). For display only: the in-between frames are RIFE's, not the model's.

RIFE is used read-only from the Liger project's copy (``/vulcanscratch/ltahboub/tools/rife``: ``rife_arch.py`` from
ComfyUI-Frame-Interpolation, ``rife47.pth``). Runs in any environment with torch, on a GPU if there is one:

    external/MVGenMaster/.venv/bin/python scripts/mvgen/rife_path.py --path <render> --out <render>_rife --factor 8
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

RIFE = Path("/vulcanscratch/ltahboub/tools/rife")


def load_rife(device: torch.device):
    sys.path.insert(0, str(RIFE))
    from rife_arch import IFNet

    net = IFNet(arch_ver="4.7")
    state = torch.load(RIFE / "rife47.pth", map_location="cpu")
    net.load_state_dict({k.replace("module.", ""): v for k, v in state.items()}, strict=False)
    return net.eval().to(device)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--factor", type=int, default=8, help="output frames per generated-frame step")
    p.add_argument("--dates", nargs="*", help="date folders (default: every folder with frame_*.png)")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = load_rife(device)

    def tensor(image: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(image.astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)

    def between(a: torch.Tensor, b: torch.Tensor, t: float) -> np.ndarray:
        with torch.inference_mode():
            out = net(a, b, timestep=t, scale_list=[8, 4, 2, 1], training=False, fastmode=True, ensemble=False)
        out = out[0] if isinstance(out, (tuple, list)) else out
        h, w = a.shape[2], a.shape[3]
        return (out[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)

    dates = args.dates or sorted(d.name for d in args.path.iterdir() if d.is_dir() and any(d.glob("frame_*.png")))
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.path / "cameras.json").exists():
        meta = json.loads((args.path / "cameras.json").read_text())
        meta["rife"] = {"factor": args.factor, "model": "RIFE 4.7", "note": "in-between frames interpolated for display"}
        (args.out / "cameras.json").write_text(json.dumps(meta, indent=1))
    for date in dates:
        src = sorted((args.path / date).glob("frame_*.png"))
        out = args.out / date
        out.mkdir(exist_ok=True)
        for ref in (args.path / date).glob("ref_*.png"):
            shutil.copy(ref, out / ref.name)
        frames = [np.asarray(Image.open(f).convert("RGB")) for f in src]
        k = 0
        for i in range(len(frames) - 1):
            a, b = tensor(frames[i]), tensor(frames[i + 1])
            Image.fromarray(frames[i]).save(out / f"frame_{k:03d}.png")
            k += 1
            for j in range(1, args.factor):
                Image.fromarray(between(a, b, j / args.factor)).save(out / f"frame_{k:03d}.png")
                k += 1
        Image.fromarray(frames[-1]).save(out / f"frame_{k:03d}.png")
        print(f"{date}: {len(frames)} generated frames -> {k + 1}", flush=True)


if __name__ == "__main__":
    main()
