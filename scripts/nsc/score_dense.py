#!/usr/bin/env python
"""Score dense NSC (``scene_to_nsc.py`` + ``slurm/nsc_dense.sbatch``) and our renders on the same held-out photos.

The targets are the held-out Notre-Dame photos that our date evaluation scores (``eval_dates.py``'s
``results.json``: every set's scored targets). Ours: the evaluation's renders of each target from that set's 3
references (``renders/<set>/<condition>_seed<k>_view<v>.jpg``), with the target's own look code
(``own_true``) or the references' (``references_true``), averaged over seeds and over every set that scores the
photo. NSC: one render per photo (``t<j>.png`` in ``test_rows.json`` order), trained on all 983 non-held-out photos,
its appearance embedding fitted to the photo's left half. Ground truth: the evaluation's ``real_view<v>.jpg``.
PSNR, SSIM and LPIPS (AlexNet) as in ``scripts/mvgen/benchmark_score.py``; ``--region right`` scores the right half.
Reported over all photos and by the evaluation's cell (references' period -> target's period); each set's cell
holds the photo with the renders from that set's references only.

    python scripts/nsc/score_dense.py --eval-dir data/experiments/mvgen/eval_look1/ms1_step220000 \\
        --nsc data/benchmark/nsc/dense/notre_dame_dense \\
        --rows data/benchmark/nsc/nsc_ws/chronology/notre_dame_dense/test_rows.json --region right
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

CONDITIONS = {"ours_own_look": "own_true", "ours_refs_look": "references_true"}


def load(path: Path, region: str) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB").resize((512, 512), Image.BICUBIC), dtype=np.float32) / 255.0
    return image if region == "full" else np.ascontiguousarray(image[:, 256:])


def summary(values: list[dict]) -> dict:
    out = {"photos": len(values)}
    for k in ("psnr", "ssim", "lpips"):
        v = np.array([x[k] for x in values])
        out[k] = (float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--eval-dir", type=Path, required=True)
    p.add_argument("--nsc", type=Path, help="dense NSC renders (t<j>.png); omit to score ours only")
    p.add_argument("--rows", type=Path, required=True, help="test_rows.json of the dense NSC scene")
    p.add_argument("--region", choices=("full", "right"), default="right")
    p.add_argument("--out", type=Path, help="default: <nsc or eval-dir>/dense_scores_<region>.json")
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = lpips.LPIPS(net="alex", verbose=False).to(device)

    def metrics(pred_path: Path, gt: np.ndarray) -> dict:
        pred = load(pred_path, args.region)
        with torch.no_grad():
            lp = net(torch.from_numpy(pred).permute(2, 0, 1)[None].to(device) * 2 - 1,
                     torch.from_numpy(gt).permute(2, 0, 1)[None].to(device) * 2 - 1).item()
        return {"psnr": peak_signal_noise_ratio(gt, pred, data_range=1.0),
                "ssim": structural_similarity(gt, pred, channel_axis=-1, data_range=1.0), "lpips": lp}

    sets = json.loads((args.eval_dir / "results.json").read_text())["sets"]
    test_rows = json.loads(args.rows.read_text())["test_rows"]
    # every (set, view) that scores each photo
    occurrences = defaultdict(list)
    for s in sets:
        for v, (row, ok) in enumerate(zip(s["rows"][s["n_ref"]:], s["scored"]), start=s["n_ref"]):
            if ok:
                occurrences[int(row)].append((s["name"], v, s["name"].split("/")[0]))
    gts, per = {}, defaultdict(dict)                 # per[method][row] -> metrics; cells by (method, cell)
    cells = defaultdict(list)
    for row in test_rows:
        name, v, _ = occurrences[row][0]
        gts[row] = load(args.eval_dir / "renders" / name.replace("/", "_") / f"real_view{v}.jpg", args.region)
        for method, cond in CONDITIONS.items():
            values = []
            for set_name, view, cell in occurrences[row]:
                files = sorted((args.eval_dir / "renders" / set_name.replace("/", "_")).glob(f"{cond}_seed*_view{view}.jpg"))
                set_values = [metrics(f, gts[row]) for f in files]
                mean = {k: float(np.mean([x[k] for x in set_values])) for k in ("psnr", "ssim", "lpips")}
                values.append(mean)
                cells[(method, cell)].append({**mean, "row": row})
            per[method][row] = {k: float(np.mean([x[k] for x in values])) for k in ("psnr", "ssim", "lpips")}
        if args.nsc is not None:
            j = test_rows.index(row)
            m = metrics(args.nsc / f"t{j}.png", gts[row])
            per["nsc_dense"][row] = m
            for _, _, cell in occurrences[row]:
                cells[("nsc_dense", cell)].append({**m, "row": row})
    result = {"region": args.region, "all": {m: summary(list(rows.values())) for m, rows in per.items()},
              "cells": {f"{m}|{c}": summary(v) for (m, c), v in sorted(cells.items())},
              "per_photo": {m: {str(r): v for r, v in rows.items()} for m, rows in per.items()}}
    out = args.out or ((args.nsc or args.eval_dir) / f"dense_scores_{args.region}.json")
    out.write_text(json.dumps(result, indent=1, default=float))  # numpy scalars
    print(f"region {args.region}; {len(test_rows)} held-out Notre-Dame photos (mean ± SE over photos)")
    print("| method | PSNR (dB) | SSIM | LPIPS |\n|---|---|---|---|")
    for m, r in result["all"].items():
        print(f"| {m} | {r['psnr'][0]:.2f} ± {r['psnr'][1]:.2f} | {r['ssim'][0]:.3f} ± {r['ssim'][1]:.3f} | "
              f"{r['lpips'][0]:.3f} ± {r['lpips'][1]:.3f} |")
    print("\nby cell (references -> target; a photo counts once per set that scores it):")
    print("| method | cell | PSNR | SSIM | LPIPS | n |\n|---|---|---|---|---|---|")
    for key, r in result["cells"].items():
        m, c = key.split("|")
        print(f"| {m} | {c} | {r['psnr'][0]:.2f} | {r['ssim'][0]:.3f} | {r['lpips'][0]:.3f} | {r['photos']} |")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
