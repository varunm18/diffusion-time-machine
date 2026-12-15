#!/usr/bin/env python
"""Image assets of the method and data figures (``build_figures.py``), from our own data and results.

Writes ``paper/figures/assets/``: Notre-Dame input crops and generated frames (the apse camera path, 2016 and 2021),
a reference's depth (inverse depth, turbo), its ADE20K classes grouped as in the look code, its look-code swatches and the photo painted with them,
Notre-Dame's front facade in six eras, a training sample (pre-fire references, after-fire targets) and a crop of
Notre-Dame's co-visibility matrix, and for one path camera the references' pixels warped into it by their depth
(each and all together, as in the 3D priors) and its ray directions (the Plücker rays' direction part as colour). Runs in the repository's ``.venv`` (CPU):

    .venv/bin/python paper/figures/make_assets.py
    .venv/bin/python paper/figures/make_assets.py --teaser-only     # only the teaser's and benchmark's images

The teaser's images (``assets/teaser/``) are the three input crops and two generated frames per date of three camera
paths: Notre-Dame's apse at 2016 and 2021 (ms1), the Avenue de l'Opéra at 2015 and 1900 (ms2) and the Opéra Garnier
from 1870s prints at 1876 and 2015 (ms1); ``TEASER`` names them.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "assets"
ND = REPO / "data" / "datasets" / "25512_model0_v2"
PATH = REPO / "data" / "experiments" / "mvgen" / "multi" / "ms1" / "path_nd_apse_f21"
CKPT = REPO / "data" / "experiments" / "mvgen" / "multi" / "ms1" / "checkpoints" / "step_220000.pt"   # look statistics
from timemachine.mvgen.look import ADE20K_GROUPS as GROUPS  # noqa: E402  (the look code's own class groups)

MULTI = REPO / "data" / "experiments" / "mvgen" / "multi"
# The teaser's rows: the folder of each date's camera-path frames (frame_XX.png; ref_0..2.png are the inputs the model
# saw), and the two frames shown per date.
TEASER = {
    "nd": {"2016": MULTI / "ms1" / "path_nd_apse_f21" / "2016", "2021": MULTI / "ms1" / "path_nd_apse_f21" / "2021"},
    "avenue": {"2015": MULTI / "ms2" / "avenue_opera" / "s1" / "2015", "1900": MULTI / "ms2" / "avenue_opera" / "s1" / "1900"},
    "garnier": {"1876": MULTI / "ms1" / "btf_garnier" / "path_1876" / "1876",
                "2015": MULTI / "ms1" / "btf_garnier" / "path_2015" / "2015"},
}
TEASER_FRAMES = {"nd": (3, 17), "avenue": (2, 10), "garnier": (4, 16)}
# The benchmark examples: one unseen target (t0) of six sets, as the ground truth, the released model, ours (the
# target's appearance) and NSC (its embedding fitted to the target) render it (seed 0).
BENCH = REPO / "data" / "benchmark" / "nsc"
BENCH_SETS = ("25512_model0_v2__mod-aft__1", "195324_model0__p0", "1752_model0__p1", "24906_model0__p1",
              "131955_model0__p1", "3531_model0__p1")
BENCH_METHODS = {"gt": "gt/{set}/t0.png", "released": "released/{set}/s0_t0.png",
                 "ours": "ours_own_look/{set}/s0_t0.png", "nsc": "nsc/{set}/t0.png"}

GROUP_RGB = {"sky": (120, 170, 220), "building": (205, 180, 140), "vegetation": (95, 160, 90),
             "ground": (150, 150, 150), "water": (70, 120, 190), "other": (60, 60, 60)}


def square(path: Path, size: int = 384) -> Image.Image:
    im = Image.open(path).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    return im.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS)


def warp_assets(views: pd.DataFrame, cams: dict, frame: int = 17) -> None:
    """The references' pixels forward-warped (nearest point wins) into path frame ``frame``, and its ray directions."""
    from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig
    from timemachine.mvgen.multiscene import scene_edges

    refs = [c for c in cams["cameras"] if c["kind"] == "reference"]
    rows = [int(views.index[views.file_key == c["file_key"]][0]) for c in refs]
    scene = MVGenScene(ND, ViewSamplingConfig(period_edges=scene_edges(ND)), require_depth=True, scale="scene")
    sample = scene.make_sample(np.asarray(rows), 3)
    assert abs(sample["scale"] - cams["scale"]) < 1e-6, "the path cameras and the sample differ in scale"
    target = next(c for c in cams["cameras"] if c["kind"] == "frame" and c["index"] == frame)
    Kt, w2ct = np.asarray(target["K"]), np.asarray(target["w2c"])
    H = W = int(target["width"])
    v, u = np.mgrid[0:H, 0:W].astype(np.float64)
    pix = np.stack([u + 0.5, v + 0.5, np.ones_like(u)], -1).reshape(-1, 3)
    all_pts, all_rgb = [], []
    for j in range(3):
        z = sample["depth"][j, 0].double().numpy().reshape(-1)
        rgb = ((sample["images"][j].permute(1, 2, 0).numpy() + 1) * 127.5).clip(0, 255).reshape(-1, 3)
        K = sample["K"][j].double().numpy()
        c2w = np.linalg.inv(sample["w2c"][j].double().numpy())
        ok = z > 0
        cam = (pix[ok] @ np.linalg.inv(K).T) * z[ok, None]
        world = cam @ c2w[:3, :3].T + c2w[:3, 3]
        all_pts.append(world), all_rgb.append(rgb[ok])
        _splat([world], [rgb[ok]], Kt, w2ct, H, W).save(OUT / f"warp_f{frame}_r{j}.jpg", quality=92)
    _splat(all_pts, all_rgb, Kt, w2ct, H, W).save(OUT / f"warp_f{frame}.jpg", quality=92)
    d = (pix @ np.linalg.inv(Kt).T) @ np.linalg.inv(w2ct)[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    d = d.reshape(H, W, 3)
    d = (d - d.min((0, 1))) / (d.max((0, 1)) - d.min((0, 1)))     # each direction component stretched to [0, 1]
    Image.fromarray((d * 255).astype(np.uint8)).save(OUT / f"rays_f{frame}.jpg", quality=92)


def _splat(points: list, colours: list, K: np.ndarray, w2c: np.ndarray, H: int, W: int) -> Image.Image:
    pts, rgb = np.concatenate(points), np.concatenate(colours)
    cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
    front = cam[:, 2] > 1e-6
    cam, rgb = cam[front], rgb[front]
    uvw = cam @ K.T
    x, y = np.floor(uvw[:, 0] / uvw[:, 2]).astype(int), np.floor(uvw[:, 1] / uvw[:, 2]).astype(int)
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    x, y, z, rgb = x[inside], y[inside], cam[inside, 2], rgb[inside]
    order = np.argsort(-z)                                  # far first, so the nearest point is written last
    out = np.zeros((H, W, 3), dtype=np.uint8)
    out[y[order], x[order]] = rgb[order].astype(np.uint8)
    return Image.fromarray(out)


def teaser_assets(out: Path = OUT / "teaser", size: int = 384) -> list[Path]:
    """Write the teaser's images as squares of side ``size``: ``<row>_in<k>.jpg`` (the three inputs the model saw, from the
    first date's folder) and ``<row>_<date>_<frame>.jpg`` (the generated frames of ``TEASER_FRAMES``)."""
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for row, dates in TEASER.items():
        first = next(iter(dates.values()))
        for k in range(3):
            written.append(out / f"{row}_in{k}.jpg")
            Image.open(first / f"ref_{k}.png").convert("RGB").resize((size, size)).save(written[-1], quality=92)
        for date, folder in dates.items():
            for frame in TEASER_FRAMES[row]:
                written.append(out / f"{row}_{date}_{frame:02d}.jpg")
                Image.open(folder / f"frame_{frame:02d}.png").convert("RGB").resize((size, size)).save(
                    written[-1], quality=92)
    return written


def benchmark_assets(out: Path = OUT / "bench", size: int = 320) -> list[Path]:
    """Write ``<method>_<k>.jpg`` (``BENCH_METHODS``, ``k`` the index in ``BENCH_SETS``) as squares of side ``size``
    and ``bench.json``: each set's input and target dates (its cameras file)."""
    out.mkdir(parents=True, exist_ok=True)
    written, dates = [], []
    for k, name in enumerate(BENCH_SETS):
        for method, pattern in BENCH_METHODS.items():
            written.append(out / f"{method}_{k}.jpg")
            Image.open(BENCH / pattern.format(set=name)).convert("RGB").resize((size, size)).save(written[-1], quality=92)
        cams = json.loads((BENCH / "cameras" / f"{name}.json").read_text())
        dates.append({"set": name, "inputs": cams["dates"][:cams["n_ref"]], "target": cams["dates"][cams["n_ref"]]})
    (out / "bench.json").write_text(json.dumps(dates, indent=1))
    return written


def main() -> None:
    import sys
    if "--teaser-only" in sys.argv[1:]:
        print(f"{len(teaser_assets())} teaser images in {OUT / 'teaser'}, "
              f"{len(benchmark_assets())} benchmark images in {OUT / 'bench'}")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    views = pd.read_parquet(ND / "views.parquet")
    cams = json.loads((PATH / "cameras.json").read_text())
    ref_rows = [int(views.index[views.file_key == c["file_key"]][0]) for c in cams["cameras"] if c["kind"] == "reference"]
    for j in range(3):
        Image.open(PATH / "2016" / f"ref_{j}.png").convert("RGB").resize((384, 384)).save(OUT / f"ref{j}.jpg", quality=92)
    for date in ("2016", "2021"):
        for k in (3, 10, 17):
            Image.open(PATH / date / f"frame_{k:02d}.png").convert("RGB").resize((384, 384)).save(
                OUT / f"out_{date}_{k:02d}.jpg", quality=92)
    row = ref_rows[0]
    depth = np.load(ND / "depth" / f"{row:05d}.npy").astype(np.float32)
    inv = 1.0 / np.maximum(depth, 1e-3)
    lo, hi = np.percentile(inv[depth > 0], [2, 98])
    rgb = matplotlib.colormaps["turbo"](np.clip((inv - lo) / (hi - lo), 0, 1))[..., :3]
    Image.fromarray((rgb * 255).astype(np.uint8)).resize((384, 384)).save(OUT / "depth_ref0.jpg", quality=92)
    with np.load(ND / "class_maps.npz") as cm:
        labels = cm["labels"][list(cm["file_keys"]).index(views.file_key[row])]
    seg = np.zeros((*labels.shape, 3), dtype=np.uint8) + np.array(GROUP_RGB["other"], dtype=np.uint8)
    for name, ids in GROUPS.items():
        seg[np.isin(labels, ids)] = GROUP_RGB[name]
    Image.fromarray(seg).resize((384, 384), Image.NEAREST).save(OUT / "seg_ref0.png")
    codes = np.load(ND / "look_codes.npz")["codes"][row]
    swatches = {"global": codes[0:3], "sky": codes[6:9], "building": codes[9:12], "vegetation": codes[12:15],
                "ground": codes[15:18], "water": codes[18:21]}
    tone = ["grey", "toned", "colour"][int(np.nanargmax(codes[21:24]))]
    # what the model gets for a class the photo does not show: the population mean of that entry (0 once standardised)
    import torch
    stats = torch.load(CKPT, map_location="cpu", weights_only=False, mmap=True)["look_stats"]["mean"]
    population = {"ground": stats[15:18], "water": stats[18:21]}
    (OUT / "look_ref0.json").write_text(json.dumps(
        {k: (None if np.isnan(v).any() else [round(float(x), 3) for x in v]) for k, v in swatches.items()}
        | {"tone": tone, "population": {k: [round(float(x), 3) for x in v] for k, v in population.items()}}, indent=1))
    # the photo painted with its look code: every class region in its mean colour, the rest in the global mean
    regions = np.zeros((*labels.shape, 3), dtype=np.float32) + np.asarray(swatches["global"], dtype=np.float32)
    for name, ids in GROUPS.items():
        if not np.isnan(swatches[name]).any():
            regions[np.isin(labels, ids)] = swatches[name]
    Image.fromarray((np.clip(regions, 0, 1) * 255).astype(np.uint8)).resize((384, 384), Image.NEAREST).save(
        OUT / "look_regions_ref0.png")
    # one tile per slot of the code: the whole image in its mean colour, then each shown class's region in its mean
    # colour on white
    layer = np.ones((*labels.shape, 3), dtype=np.float32) * np.asarray(swatches["global"], dtype=np.float32)
    Image.fromarray((np.clip(layer, 0, 1) * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST).save(
        OUT / "look_layer_global.png")
    for name, ids in GROUPS.items():
        if np.isnan(swatches[name]).any():
            continue
        layer = np.ones((*labels.shape, 3), dtype=np.float32)
        layer[np.isin(labels, ids)] = swatches[name]
        Image.fromarray((np.clip(layer, 0, 1) * 255).astype(np.uint8)).resize((192, 192), Image.NEAREST).save(
            OUT / f"look_layer_{name}.png")
    eras = [1238, 422, 425, 417, 992, 1292]                     # the front facade, about 1870 to 2019
    for k, r in enumerate(eras):
        square(Path(views.image_path[r])).save(OUT / f"era_{k}.jpg", quality=92)
    (OUT / "era.json").write_text(json.dumps({"rows": eras, "years": [int(np.floor(views.date_mid[r])) for r in eras]}))
    sample = [169, 88, 25, 115, 529, 1106, 1167, 357]          # look1 evaluation set mod-aft/0: pre-fire refs, after-fire targets
    for k, r in enumerate(sample):
        square(Path(views.image_path[r]), 256).save(OUT / f"sample_{k}.jpg", quality=92)
    (OUT / "sample.json").write_text(json.dumps({"rows": sample, "years": [int(np.floor(views.date_mid[r])) for r in sample]}))
    cov = np.load(ND / "covisibility.npy").astype(np.float32)
    pool = np.argsort(-(cov > 0).sum(1))[:300]                  # 40 of the 300 best-connected photos, in date order
    keep = np.random.default_rng(0).choice(pool, 40, replace=False)
    keep = keep[np.argsort(views.date_mid.to_numpy()[keep])]
    sub = np.log1p(cov[np.ix_(keep, keep)].astype(np.float64))
    sub = sub / np.percentile(sub[sub > 0], 97)
    np.fill_diagonal(sub, 1.0)
    blues = matplotlib.colormaps["Blues"](np.clip(sub, 0, 1))[..., :3]
    Image.fromarray((blues * 255).astype(np.uint8)).resize((384, 384), Image.NEAREST).save(OUT / "covis_nd.png")
    warp_assets(views, cams)
    teaser_assets()
    benchmark_assets()
    print(f"assets in {OUT}: {sorted(p.name for p in OUT.iterdir())}")


if __name__ == "__main__":
    main()
