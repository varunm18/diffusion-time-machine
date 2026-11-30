#!/usr/bin/env python
"""Render the benchmark's view sets (``make_benchmark_sets.py``) with MVGenMaster variants, saving every target.

For every set the targets are generated from the references at the targets' TRUE dates (single GPU). Methods:

* ``released``: the released MVGenMaster (no date, no look): the multi-view baseline;
* ``ours``: a date-conditioned checkpoint, the targets getting the references' look (inference: nothing about
  the target photo is given except its camera and date);
* ``ours_own_look``: the same, each target given its own photo's look code (colour/tone statistics; an upper
  bound on appearance, like per-image appearance embeddings fitted to the test photo);
* ``ours_input_date``: an ablation of the date: as ``ours_own_look``, but every target is asked for the references'
  date (the median of their date midpoints) instead of its own. Everything else is unchanged (``cross_date_pixels``
  is computed from the true dates, so the priors are the same as for ``ours_own_look``).

Writes under ``--out``: ``gt/<set>/t<j>.png`` (the real targets, exactly as the model sees them: 512 x 512 crops),
``inputs/<set>/r<j>.png`` (the references), ``<method>/<set>/s<seed>_t<j>.png`` (renders), ``cameras/<set>.json``
(intrinsics in pixels and world-to-camera matrices of the 512 x 512 views, the scale factor, dates, rows and file
keys: what another method needs to be given the same input) and ``renders.json`` (what was rendered).
Score with ``scripts/mvgen/benchmark_score.py``.

    python scripts/mvgen/benchmark_render.py --sets data/benchmark/nsc/sets.json --checkpoint <ckpt> \\
        --out data/benchmark/nsc --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig
from timemachine.mvgen.evaluation import LookInputs, view_looks
from timemachine.mvgen.model import DEFAULT_MODEL_DIR, assert_exact_matmul, load_finetuned, load_mvgen
from timemachine.mvgen.multiscene import scene_edges
from timemachine.mvgen.probes import render_views, to_uint8
from timemachine.mvgen.step import LossConfig, cross_date_drops
from timemachine.conditioning.date_views import shown_dates

METHODS = ("released", "ours", "ours_own_look", "ours_input_date")


def safe(name: str) -> str:
    return name.replace("/", "__")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--date-offset", type=float, default=0.0,
                   help="years added to every target's requested date (date-conditioned methods; a diagnostic)")
    p.add_argument("--date-fixed", type=float, help="every target asked for this year instead (a diagnostic)")
    p.add_argument("--tag", default="", help="suffix of the method folders (e.g. _shift+2), so diagnostics do not "
                                             "overwrite the main renders")
    args = p.parse_args()
    assert_exact_matmul()
    sets = json.loads(args.sets.read_text())
    log = args.out / "renders.json"               # one record per method, kept across runs
    records = json.loads(log.read_text()) if log.exists() else {}
    if "methods" in records:                      # the old single-record format
        records = {m: {k: v for k, v in records.items() if k != "methods"} for m in records["methods"]}
    record = {"sets": str(args.sets), "checkpoint": str(args.checkpoint), "seeds": args.seeds, "steps": args.steps,
              "guidance": args.guidance}
    for group in (["released"] if "released" in args.methods else []), [m for m in args.methods if m != "released"]:
        if not group:
            continue
        if group == ["released"]:
            model, ckpt = load_mvgen(DEFAULT_MODEL_DIR), {}
        else:
            model, ckpt = load_finetuned(args.checkpoint, DEFAULT_MODEL_DIR)
            record["step"] = ckpt.get("step")
        model.unet.eval()
        loss_cfg = LossConfig(**ckpt.get("train_config", {}).get("loss", {}))
        pipeline = model.sampling_pipeline()
        pipeline.set_progress_bar_config(disable=True)
        for s in sets:
            folder, rows, n_ref = Path(s["dataset"]), s["rows"], s["n_ref"]
            edges = scene_edges(folder)
            scene = MVGenScene(folder, ViewSamplingConfig(n_ref=n_ref, period_edges=edges), resolution=512,
                               camera_longest_side=model.config.camera_longest_side, require_depth=False, scale="scene")
            sample = scene.make_sample(np.asarray(rows), n_ref)
            name = safe(s["name"])
            real = to_uint8(sample["images"])
            for sub, images in (("gt", real[n_ref:]), ("inputs", real[:n_ref])):
                d = args.out / sub / name
                d.mkdir(parents=True, exist_ok=True)
                for j, im in enumerate(images):
                    Image.fromarray(im).save(d / f"{'t' if sub == 'gt' else 'r'}{j}.png")
            cams = args.out / "cameras" / f"{name}.json"
            cams.parent.mkdir(parents=True, exist_ok=True)
            cams.write_text(json.dumps({"set": s["name"], "rows": rows, "n_ref": n_ref, "file_keys": sample["file_keys"],
                                        "dates": [float(d) for d in sample["date_mid"]], "scale": sample["scale"],
                                        "width": 512, "height": 512, "K": sample["K"].tolist(),
                                        "w2c": sample["w2c"].tolist(), "dataset": str(folder)}, indent=1))
            year = sample["date_mid"].clone()
            is_ref = torch.arange(len(rows)) < n_ref
            valid = shown_dates(torch.ones(len(rows), dtype=torch.bool), is_ref, loss_cfg.date_views)
            prior_views, pixel_views = cross_date_drops(year, n_ref, loss_cfg, edges)
            for method in group:
                look = known = None
                if method != "released":
                    from timemachine.mvgen.look import read_look
                    inputs = LookInputs(look=read_look(folder, scene.views["file_key"].tolist()), stats=model.look_stats)
                    kind = "own" if method in ("ours_own_look", "ours_input_date") else "references"
                    _, look, known = view_looks(kind, rows, n_ref, None, inputs)
                asked = year
                if method == "ours_input_date":
                    asked = year.clone()
                    asked[n_ref:] = year[:n_ref].median()
                if method != "released" and (args.date_fixed is not None or args.date_offset):
                    asked = asked.clone()
                    asked[n_ref:] = args.date_fixed if args.date_fixed is not None else asked[n_ref:] + args.date_offset
                d = args.out / (method + args.tag) / name
                d.mkdir(parents=True, exist_ok=True)
                for seed in args.seeds:
                    frames = render_views(model, pipeline, sample, asked, valid, seed=seed, steps=args.steps,
                                          guidance=args.guidance, class_label=loss_cfg.class_label,
                                          precision=loss_cfg.precision, dropped_prior_views=prior_views,
                                          dropped_pixel_views=pixel_views, look=look, look_known=known)
                    for j, frame in enumerate(frames[n_ref:]):
                        Image.fromarray(frame).save(d / f"s{seed}_t{j}.png")
                print(f"{method} {s['name']}: {len(args.seeds)} seeds", flush=True)
        del model, pipeline
        torch.cuda.empty_cache()
    record.update(date_offset=args.date_offset, date_fixed=args.date_fixed)
    for method in (m + args.tag for m in args.methods):
        records[method] = record if method != "released" else {k: v for k, v in record.items() if k != "step"}
    log.write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()
