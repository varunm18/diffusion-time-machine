#!/usr/bin/env python
"""Score the benchmark's renders (``benchmark_render.py``, and any other method saved the same way) against the
real targets: PSNR, SSIM and LPIPS (AlexNet) over the whole 512 x 512 frame, scored targets only.

A method is a folder ``<root>/<method>/<set>/s<seed>_t<j>.png`` (``t<j>.png`` without a seed for a deterministic
method); every seed of a target is scored and averaged into that target, then targets are averaged per set, per
direction (``inputs_before`` / ``inputs_after``) and overall (mean and standard error over targets).
``--region right`` scores the right half of every frame only. Writes ``<root>/scores_<region>.json`` and prints the tables (markdown).

    python scripts/mvgen/benchmark_score.py --root data/benchmark/nsc --methods released ours ours_own_look
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0


def crop(image: np.ndarray, region: str) -> np.ndarray:
    if region == "full":
        return image
    half = image.shape[1] // 2
    return np.ascontiguousarray(image[:, half:] if region == "right" else image[:, :half])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--sets", type=Path, help="default: <root>/sets.json")
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, help="where scores_<region>.json goes (default: --root)")
    p.add_argument("--region", choices=("full", "right", "left"), default="full",
                   help="right: only the right half of every frame (NSC fits a target's embedding on the left half, "
                        "so its left-half scores are not held out); left: the left half")
    args = p.parse_args()
    sets = json.loads((args.sets or args.root / "sets.json").read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="alex", verbose=False).to(device)
    per_target = defaultdict(dict)          # method -> (set, j) -> metrics
    for method in args.methods:
        for s in sets:
            name = s["name"].replace("/", "__")
            for j, scored in enumerate(s["scored"]):
                if not scored:
                    continue
                gt = crop(load(args.root / "gt" / name / f"t{j}.png"), args.region)
                files = sorted((args.root / method / name).glob(f"s*_t{j}.png")) or \
                    sorted((args.root / method / name).glob(f"t{j}.png"))
                if not files:
                    raise SystemExit(f"{method}: no render of {s['name']} target {j}")
                values = []
                for f in files:
                    pred = crop(load(f), args.region)
                    with torch.no_grad():
                        lp = net(torch.from_numpy(pred).permute(2, 0, 1)[None].to(device) * 2 - 1,
                                 torch.from_numpy(gt).permute(2, 0, 1)[None].to(device) * 2 - 1).item()
                    values.append((peak_signal_noise_ratio(gt, pred, data_range=1.0),
                                   structural_similarity(gt, pred, channel_axis=-1, data_range=1.0), lp))
                per_target[method][(s["name"], j)] = dict(zip(("psnr", "ssim", "lpips"), np.mean(values, axis=0)),
                                                          seeds=len(files), direction=s["direction"])
    def summary(rows):
        out = {}
        for k in ("psnr", "ssim", "lpips"):
            v = np.array([r[k] for r in rows])
            out[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
        out["targets"] = len(rows)
        return out
    result = {}
    for method, targets in per_target.items():
        rows = list(targets.values())
        result[method] = {"all": summary(rows),
                          **{d: summary([r for r in rows if r["direction"] == d]) for d in ("inputs_before", "inputs_after")
                             if any(r["direction"] == d for r in rows)},
                          "per_set": {name: summary([r for (n, _), r in targets.items() if n == name])
                                      for name in dict.fromkeys(n for n, _ in targets)},
                          "per_target": {f"{n}|{j}": {k: float(r[k]) for k in ("psnr", "ssim", "lpips")}
                                         for (n, j), r in targets.items()}}
    out_dir = args.out_dir or args.root
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"scores_{args.region}.json").write_text(json.dumps(result, indent=1))
    print(f"region: {args.region}")
    for part in ("all", "inputs_before", "inputs_after"):
        print(f"\n{part}: PSNR (dB) up | SSIM up | LPIPS down (mean +- SE over targets)")
        print("| method | PSNR | SSIM | LPIPS | targets |\n|---|---|---|---|---|")
        for method in args.methods:
            r = result[method].get(part)
            if r:
                print(f"| {method} | {r['psnr'][0]:.2f} ± {r['psnr'][1]:.2f} | {r['ssim'][0]:.3f} ± {r['ssim'][1]:.3f} | "
                      f"{r['lpips'][0]:.3f} ± {r['lpips'][1]:.3f} | {r['targets']} |")
    print("\nper set, PSNR:")
    names = list(result[args.methods[0]]["per_set"])
    print("| set | " + " | ".join(args.methods) + " |\n|---|" + "---|" * len(args.methods))
    for n in names:
        print(f"| {n} | " + " | ".join(f"{result[m]['per_set'][n]['psnr'][0]:.2f}" for m in args.methods) + " |")


if __name__ == "__main__":
    main()
