#!/usr/bin/env python
"""Search held-out scenes for camera paths whose two dates differ most clearly (single GPU, model loaded once).

For every scene and direction, input triples are chosen from the scene's photos of ONE era by co-visibility (the
k-th most connected photo of that era and its two most co-visible partners with reliable depth), and each triple is
rendered along two kinds of camera paths (``render_path.py``): ``orbit`` (a short sideways move around the first
input's camera, which keeps its content) and ``path`` (between the three input cameras); or ``dolly`` (straight back
from the first input's camera, so the date has to fill in the surroundings it reveals). Both at two dates:

* ``future`` (old inputs): the inputs' era with the first input's look, and 2015 with the look of a modern photo
  (the modern photo that sees most of the first input; from ``--donor-fallback`` when the scene has none);
* ``past`` (modern inputs): 2015 with the first input's look, and the old date of an old photo of the scene (the one
  that sees most of the first input) with that photo's look; scenes without old photos use 1930 and the inputs' look.

Options for a targeted search: ``--seed-by cars`` seeds the triples with the photos showing most cars, buses,
trucks and vans (ADE20K classes of the scene's class maps) instead of the best-connected ones; ``--past-year`` fixes
the old date (instead of the donor photo's); ``--past-looks donor own`` renders the old date with the donor's look
and/or the inputs' own look (each its own candidate), ``--future-looks`` the same for 2015 in the future direction;
``--target-priors keep drop`` also renders with the targets' 3D
priors zeroed (as for 15% of targets in training), which leaves the model free to change what the references show.

Every candidate is scored (``score``): ``change`` (how much the content differs between the dates beyond tone: mean
absolute difference of per-image standardised grey levels), ``colour`` (difference of mean saturation),
``flicker`` (mean absolute difference between consecutive frames, both dates; lower is steadier) and ``sharp``
(mean Laplacian magnitude). Frames are saved as JPEG (``<out>/<candidate>/<date>/fNN.jpg``) with ``meta.json``;
``<out>/scores.json`` lists every candidate. Then look at the best (``contact_sheets``).

    python scripts/mvgen/search_paths.py --checkpoint <ckpt> --out data/experiments/mvgen/multi/search_heldout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_path import dolly_path, interpolate_path, orbit_path, order_along_path  # noqa: E402

from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig
from timemachine.mvgen.model import DEFAULT_MODEL_DIR, assert_exact_matmul, load_finetuned
from timemachine.mvgen.multiscene import scene_edges
from timemachine.mvgen.probes import render_views, to_uint8
from timemachine.mvgen.step import LossConfig, cross_date_drops
from timemachine.conditioning.date_views import shown_dates

REPO = Path(__file__).resolve().parents[2]
OLD_BEFORE = 1970.0


CAR_CLASSES = (20, 80, 83, 102)                         # ADE20K (0-based): car, bus, truck, van


def car_share(scene: MVGenScene) -> np.ndarray:
    """[N] share of each photo's class map labelled car, bus, truck or van (0 without a class map)."""
    with np.load(scene.dataset_dir / "class_maps.npz") as cm:
        index = {k: i for i, k in enumerate(cm["file_keys"])}
        labels = cm["labels"]
        return np.array([np.isin(labels[index[k]], CAR_CLASSES).mean() if k in index else 0.0
                         for k in scene.views.file_key])


def triples(scene: MVGenScene, era: np.ndarray, k: int, seed_score: np.ndarray | None = None) -> list[list[int]]:
    """Up to ``k`` input triples among the photos of ``era`` (bool [N]) with reliable depth: seeds ranked by how
    many points they share with the other photos of the era (or by ``seed_score`` [N], highest first), each with
    its two most co-visible partners."""
    pool = np.flatnonzero(era & scene.usable & scene.depth_ok)
    if len(pool) < 3:
        return []
    sub = scene.covis[np.ix_(pool, pool)].astype(np.float64)
    np.fill_diagonal(sub, 0)
    order = np.argsort(-sub.sum(1)) if seed_score is None else np.argsort(-seed_score[pool])
    out, used = [], set()
    for i in order:
        partners = [int(j) for j in np.argsort(-sub[i]) if sub[i, j] > 30 and j != i][:2]
        if len(partners) < 2:
            continue
        rows = [int(pool[i])] + [int(pool[j]) for j in partners]
        key = frozenset(rows)
        if key in used or int(pool[i]) in {r[0] for r in out}:
            continue
        used.add(key)
        out.append(rows)
        if len(out) == k:
            break
    return out


def best_other(scene: MVGenScene, row: int, era: np.ndarray) -> int | None:
    """The photo of ``era`` that shares most points with ``row`` (usable, with a look code)."""
    ok = era & scene.usable & np.asarray(scene.look["computed"], dtype=bool)
    if not ok.any():
        return None
    score = np.where(ok, scene.covis[row].astype(np.float64), -1)
    return int(np.argmax(score)) if score.max() > 0 else int(np.flatnonzero(ok)[0])


def frames_of(model, pipeline, loss_cfg, scene, refs, mode, n, year, look_code, seed, guidance,
              drop_target_priors: bool = False, dolly_distance: float = 0.8) -> np.ndarray:
    sample = scene.make_sample(np.asarray(refs), 3)
    w2c = sample["w2c"].double().numpy()
    if mode in ("orbit", "dolly"):
        depth = sample["depth"][0, 0].double().numpy()
        depth = float(np.median(depth[depth > 0]))
        path = (orbit_path(np.linalg.inv(w2c[0]), depth, 0.1, n) if mode == "orbit"
                else dolly_path(np.linalg.inv(w2c[0]), depth, dolly_distance, n))
        K = sample["K"][0][None].repeat(n, 1, 1)
    else:
        c2w = np.linalg.inv(w2c)
        path = interpolate_path(c2w[order_along_path(c2w)], n)
        K = sample["K"].mean(0, keepdim=True).repeat(n, 1, 1)
    s = {"images": torch.cat([sample["images"], torch.zeros(n, *sample["images"].shape[1:])]),
         "K": torch.cat([sample["K"], K]), "w2c": torch.cat([sample["w2c"], torch.from_numpy(np.linalg.inv(path)).float()]),
         "depth": torch.cat([sample["depth"], torch.zeros(n, *sample["depth"].shape[1:])]), "n_ref": 3, "scale": sample["scale"]}
    codes = np.asarray(scene.look["codes"])
    look = torch.from_numpy(model.look_stats.standardise(np.concatenate([codes[refs], np.repeat(look_code[None], n, 0)])))
    years = torch.cat([sample["date_mid"], torch.full((n,), float(year))])
    is_ref = torch.arange(3 + n) < 3
    valid = shown_dates(torch.ones(3 + n, dtype=torch.bool), is_ref, loss_cfg.date_views)
    drops = cross_date_drops(years, 3, loss_cfg, scene.config.period_edges)
    prior_views = ~is_ref if drop_target_priors else drops[0]
    return render_views(model, pipeline, s, years, valid, seed=seed, guidance=guidance, class_label=loss_cfg.class_label,
                        precision=loss_cfg.precision, uncond_dates="unknown", dropped_prior_views=prior_views,
                        dropped_pixel_views=drops[1], look=look, look_known=torch.ones(3 + n, dtype=torch.bool))[3:]


def score(a: np.ndarray, b: np.ndarray) -> dict:
    def grey(x):
        g = x.astype(np.float32).mean(-1)
        return (g - g.mean(axis=(1, 2), keepdims=True)) / (g.std(axis=(1, 2), keepdims=True) + 1e-6)
    def sat(x):
        x = x.astype(np.float32) / 255
        return float((x.max(-1) - x.min(-1)).mean())
    def lap(x):
        g = x.astype(np.float32).mean(-1)
        return float(np.abs(4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]).mean())
    flick = float(np.mean([np.abs(np.diff(x.astype(np.float32), axis=0)).mean() for x in (a, b)]) / 255)
    return {"change": float(np.abs(grey(a) - grey(b)).mean()), "colour": abs(sat(a) - sat(b)), "flicker": flick,
            "sharp": (lap(a) + lap(b)) / 2}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenes", nargs="*", help="dataset folders (default: the held-out list)")
    p.add_argument("--per-direction", type=int, default=4, help="input triples per scene and direction")
    p.add_argument("--frames", type=int, default=13)
    p.add_argument("--guidance", type=float, nargs="+", default=[3.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed-by", choices=("covis", "cars"), default="covis", help="how triples' first photos are ranked")
    p.add_argument("--directions", nargs="+", choices=("future", "past"), default=["future", "past"])
    p.add_argument("--modes", nargs="+", choices=("orbit", "path", "dolly"), default=["orbit", "path"])
    p.add_argument("--dolly-distance", type=float, default=0.8, help="dolly: how far back, as a share of median depth")
    p.add_argument("--past-year", type=float, default=None, help="old date of the past direction (default: the donor's)")
    p.add_argument("--past-looks", nargs="+", choices=("donor", "own"), default=["donor"],
                   help="look of the old date: the old donor photo's, or the inputs' own")
    p.add_argument("--target-priors", nargs="+", choices=("keep", "drop"), default=["keep"])
    p.add_argument("--future-looks", nargs="+", choices=("donor", "own"), default=["donor"],
                   help="look of 2015 in the future direction: a modern donor photo's, or the inputs' own")
    p.add_argument("--donor-fallback", nargs=2, metavar=("FOLDER", "ROW"),
                   default=["/fs/nexus-projects/wildnvs/diffusion-time-machine/datasets/131955_model0", "48"],
                   help="modern look for scenes without modern photos")
    args = p.parse_args()
    assert_exact_matmul()
    model, ckpt = load_finetuned(args.checkpoint, DEFAULT_MODEL_DIR)
    model.unet.eval()
    loss_cfg = LossConfig(**ckpt.get("train_config", {}).get("loss", {}))
    pipeline = model.sampling_pipeline()
    pipeline.set_progress_bar_config(disable=True)
    folders = [Path(f) for f in (args.scenes or (REPO / "data/multiscene_plan/scenes_heldout.txt").read_text().split())]
    fallback = np.load(Path(args.donor_fallback[0]) / "look_codes.npz")["codes"][int(args.donor_fallback[1])]
    scores_path = args.out / "scores.json"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    for folder in folders:
        scene = MVGenScene(folder, ViewSamplingConfig(period_edges=scene_edges(folder)), require_depth=True, scale="scene",
                           camera_longest_side=model.config.camera_longest_side)
        old = scene.dates < OLD_BEFORE
        codes = np.asarray(scene.look["codes"])
        seed_score = car_share(scene) if args.seed_by == "cars" else None
        for direction, era, other in (("future", old, ~old), ("past", ~old, old)):
            if direction not in args.directions:
                continue
            for refs in triples(scene, era, args.per_direction, seed_score):
                src_year = float(np.round(np.median(scene.dates[refs])))
                donor = best_other(scene, refs[0], other)
                variants = []                                   # (suffix, [(year, look code, look source)])
                if direction == "future":
                    for look in args.future_looks:
                        suffix = "" if args.future_looks == ["donor"] else f"__look-{look}"
                        if look == "donor":
                            variants.append((suffix, [(src_year, codes[refs[0]], "inputs"),
                                                      (2015.0, codes[donor] if donor is not None else fallback,
                                                       f"row {donor}" if donor is not None else "fallback")]))
                        else:
                            variants.append((suffix, [(src_year, codes[refs[0]], "inputs"),
                                                      (2015.0, codes[refs[0]], "inputs")]))
                else:
                    year = args.past_year or (float(np.round(scene.dates[donor])) if donor is not None else 1930.0)
                    for look in args.past_looks:
                        if look == "donor" and donor is not None:
                            variants.append(("" if args.past_looks == ["donor"] else "__look-donor",
                                             [(2015.0, codes[refs[0]], "inputs"), (year, codes[donor], f"row {donor}")]))
                        elif look == "own" or donor is None:
                            variants.append(("" if args.past_looks == ["donor"] else "__look-own",
                                             [(2015.0, codes[refs[0]], "inputs"), (year, codes[refs[0]], "inputs")]))
                for mode in args.modes:
                    for priors in args.target_priors:
                        for g in args.guidance:
                            cache = {}
                            for suffix, dates in variants:
                                tag = "" if args.target_priors == ["keep"] else f"__priors-{priors}"
                                name = (f"{folder.name}__{direction}__{'-'.join(map(str, refs))}__{mode}__g{g:g}"
                                        f"{tag}{suffix}")
                                if name in scores:
                                    continue
                                out = args.out / name
                                renders = []
                                for year, code, source in dates:
                                    key = (year, source)
                                    if key not in cache:
                                        cache[key] = frames_of(model, pipeline, loss_cfg, scene, refs, mode, args.frames,
                                                               year, code, args.seed, g, priors == "drop",
                                                               args.dolly_distance)
                                    fr = cache[key]
                                    renders.append(fr)
                                    (out / f"{year:.0f}").mkdir(parents=True, exist_ok=True)
                                    for j, f in enumerate(fr):
                                        Image.fromarray(f).save(out / f"{year:.0f}" / f"f{j:02d}.jpg", quality=90)
                                for j, r in enumerate(refs):
                                    Image.fromarray(to_uint8(scene.make_sample(np.asarray([r]), 1)["images"])[0]).save(
                                        out / f"input{j}.jpg", quality=90)
                                meta = {"scene": str(folder), "direction": direction, "refs": refs, "mode": mode,
                                        "guidance": g, "target_priors": priors,
                                        "dates": [{"year": y, "look": src} for y, _, src in dates],
                                        "input_dates": [round(float(scene.dates[r]), 2) for r in refs]}
                                meta["score"] = score(renders[0], renders[1])
                                (out / "meta.json").write_text(json.dumps(meta, indent=1))
                                scores[name] = meta
                                scores_path.write_text(json.dumps(scores, indent=1))
                                print(f"{name}: {meta['score']}", flush=True)

if __name__ == "__main__":
    main()
