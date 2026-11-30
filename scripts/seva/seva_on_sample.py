#!/usr/bin/env python
"""Plain (untouched) SEVA on an exported 8-view sample, saved at full resolution.

The sample is a folder written by ``scripts/seva/export_nvs_samples.py`` (``view_0..7.png`` + ``sample.json``: 512x512
images with K, c2w, ``is_input``), the same folders ``scripts/mvgen/nvs_test.py`` gives MVGenMaster, so both models see
the very same inputs and target cameras. SEVA is run as in the 2026-11-19 audit (``audit_plain_seva.py``, section F):
25 steps, guidance 2, camera scale 2. ``--frames 21`` pads the batch to SEVA's native 21 frames by repeating the last
target (the audit's "21: repeat last target"; SEVA always runs 21 and fragments with fewer); ``--frames 8`` is the 8
views alone. Writes ``<out>/seed<s>_view<j>.png`` for every target j and ``results.json`` (PSNR of each target
against the real photo).

    .venv/bin/python scripts/seva/seva_on_sample.py data/experiments/mvgen/samples/easy0 data/experiments/seva/nvs_test/easy0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from seva.eval import create_samplers, do_sample, get_value_dict

from timemachine.data.cameras import normalize_cameras
from timemachine.seva.model.loading import load_components


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sample", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--steps", type=int, default=25)
    p.add_argument("--resolution", type=int, default=576, help="SEVA's native 576 (as in the audit)")
    p.add_argument("--frames", type=int, default=21, help="21 (SEVA's native, padded) or the views alone (8)")
    args = p.parse_args()
    meta = json.loads((args.sample / "sample.json").read_text())
    views, size, res = meta["views"], meta["size"], args.resolution
    is_input = [v["is_input"] for v in views]
    n_in = sum(is_input)
    assert is_input == [True] * n_in + [False] * (len(views) - n_in), "inputs must come first"
    images = torch.stack([torch.from_numpy(np.asarray(Image.open(args.sample / f"view_{i}.png").convert("RGB")
                                                      .resize((res, res), Image.LANCZOS))).permute(2, 0, 1)
                          for i in range(len(views))]).float() / 127.5 - 1
    K = torch.tensor([v["K"] for v in views], dtype=torch.float32)
    K[:, :2] *= res / size                                   # pixels at 512 -> pixels at res
    K[:, 0] /= res                                           # SEVA wants intrinsics normalized by the image size
    K[:, 1] /= res
    c2w = torch.from_numpy(normalize_cameras(np.array([v["c2w"] for v in views]), camera_scale=2.0)).float()  # as the dataset does
    comp = load_components(dated=False)
    model = comp.model.eval()
    T = len(views)
    idx = torch.tensor(list(range(T)) + [T - 1] * max(0, args.frames - T))
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for seed in args.seeds:
        vd = get_value_dict(curr_imgs=images[idx], curr_input_frame_indices=list(range(n_in)), curr_c2ws=c2w[idx],
                            curr_Ks=K[idx], curr_input_camera_indices=list(range(n_in)), all_c2ws=c2w, camera_scale=2.0)
        sampler = create_samplers(1, comp.denoiser.discretization, [len(idx)], args.steps, 1.2)[0]
        torch.manual_seed(seed)
        with torch.no_grad():
            out = do_sample(model, comp.ae, comp.conditioner, comp.denoiser, sampler, vd, res, res, 4, 8, len(idx),
                            args.guidance, verbose=False).float().clamp(-1, 1).cpu()[:T]
        scores = []
        for j in range(n_in, T):
            mse = ((out[j] - images[j]) / 2).pow(2).mean().clamp_min(1e-10)
            scores.append(float(10 * torch.log10(1 / mse)))
            arr = ((out[j].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)
            Image.fromarray(arr).resize((size, size), Image.LANCZOS).save(args.out / f"seed{seed}_view{j}.png")
        results[f"seed{seed}"] = {"psnr_per_target": scores, "psnr": float(np.mean(scores))}
        print(f"seed {seed}: {np.mean(scores):.2f} dB", flush=True)
    (args.out / "results.json").write_text(json.dumps({"sample": str(args.sample), "guidance": args.guidance,
                                                       "steps": args.steps, "resolution": res, "frames": len(idx),
                                                       **results}, indent=1))


if __name__ == "__main__":
    main()
