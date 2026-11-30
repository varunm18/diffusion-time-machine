#!/usr/bin/env python
"""Appearance only: re-render one photo at its own camera and date with some class colors of its look code changed.

The look code (``timemachine.mvgen.look``) holds, in fixed slots, the image's mean color and spread, the mean color of
sky, building, vegetation, ground and water, and the tone. Here a single photo is given as all three references, and
five targets at the same camera get the photo's own code with chosen class entries replaced (``--variant
"name:sky=0.95,0.58,0.32;vegetation=0.62,0.38,0.12"``, RGB in [0, 1]); the date stays the photo's, so only the
appearance changes. Every variant uses the same seed and noise; ``own`` (the unedited code) is always rendered as the
baseline. ``--consistent-global`` also moves the image's mean color by each edited class's share of the pixels;
``--look-guidance`` gives the unconditional half of the guidance batch the photo's own look, so guidance amplifies
only the edit. ``--target-priors drop`` zeroes the targets' 3D priors (as for 15% of targets in training), so the model
redraws the view instead of copying the warped input pixels. Writes ``<out>/<priors>/<variant>.png`` (first target),
``input.png`` and ``sheet_<priors>.jpg`` (input, own, variants; white labels, a swatch of each changed color).

    python scripts/mvgen/look_edit.py --checkpoint <ckpt> --dataset data/datasets/25512_model0_v2 --row 169 \\
        --variant "sky:sky=0.95,0.58,0.32" --variant "sky+veg:sky=0.95,0.58,0.32;vegetation=0.62,0.38,0.12" --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from timemachine.mvgen.data import MVGenScene, ViewSamplingConfig
from timemachine.mvgen.look import ADE20K_GROUPS, LOOK_CLASSES, class_slice
from timemachine.mvgen.model import DEFAULT_MODEL_DIR, assert_exact_matmul, load_finetuned
from timemachine.mvgen.multiscene import scene_edges
from timemachine.mvgen.probes import render_views, to_uint8
from timemachine.mvgen.step import LossConfig
from timemachine.conditioning.date_views import shown_dates

FONT = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"


def parse_variant(text: str) -> tuple[str, dict[str, np.ndarray]]:
    name, _, spec = text.partition(":")
    edits = {}
    for part in filter(None, spec.split(";")):
        cls, _, rgb = part.partition("=")
        if cls not in LOOK_CLASSES:
            raise SystemExit(f"unknown class {cls!r}; one of {LOOK_CLASSES}")
        edits[cls] = np.array([float(v) for v in rgb.split(",")], dtype=np.float32)
    return name, edits


def label(image: Image.Image, text: str, swatches: list[np.ndarray]) -> Image.Image:
    image = image.copy()
    draw, font = ImageDraw.Draw(image), ImageFont.truetype(FONT, 24)
    draw.text((10, 8), text, fill="white", font=font, stroke_width=2, stroke_fill=(30, 30, 30))
    for k, rgb in enumerate(swatches):
        x = image.width - 40 - k * 36
        draw.rectangle((x, 10, x + 28, 38), fill=tuple(int(255 * v) for v in rgb), outline="white", width=2)
    return image


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--row", type=int, required=True, help="the photo (view-table row; needs reliable depth)")
    p.add_argument("--variant", action="append", default=[], help="name:class=r,g,b[;class=r,g,b]")
    p.add_argument("--target-priors", nargs="+", choices=("keep", "drop"), default=["keep", "drop"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--consistent-global", action="store_true",
                   help="also move the image's mean color by each edited class's share of the pixels (as a real photo "
                        "with that class recolored would have)")
    p.add_argument("--tag", default="", help="suffix of the output subfolders and sheets")
    p.add_argument("--look-guidance", action="store_true",
                   help="the unconditional half of the guidance batch gets the photo's own look, so guidance amplifies "
                        "only the edit (an inference option; the model was not trained with it)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    assert_exact_matmul()
    model, ckpt = load_finetuned(args.checkpoint, DEFAULT_MODEL_DIR)
    model.unet.eval()
    loss_cfg = LossConfig(**ckpt.get("train_config", {}).get("loss", {}))
    pipeline = model.sampling_pipeline()
    pipeline.set_progress_bar_config(disable=True)
    scene = MVGenScene(args.dataset, ViewSamplingConfig(period_edges=scene_edges(args.dataset)), require_depth=True,
                       scale="scene", camera_longest_side=model.config.camera_longest_side)
    rows = np.array([args.row] * 8)
    sample = scene.make_sample(rows, 3)
    years = sample["date_mid"]
    is_ref = torch.arange(8) < 3
    valid = shown_dates(torch.ones(8, dtype=torch.bool), is_ref, loss_cfg.date_views)
    own = np.asarray(scene.look["codes"])[args.row].astype(np.float32)
    with np.load(args.dataset / "class_maps.npz") as cm:
        labels = cm["labels"][list(cm["file_keys"]).index(scene.views.file_key[args.row])]
    share = {c: float(np.isin(labels, ADE20K_GROUPS[c]).mean()) for c in LOOK_CLASSES}
    variants = [("own", {})] + [parse_variant(v) for v in args.variant]
    args.out.mkdir(parents=True, exist_ok=True)
    photo = Image.fromarray(to_uint8(sample["images"][:1])[0])
    photo.save(args.out / "input.png")
    meta = {"checkpoint": str(args.checkpoint), "step": ckpt.get("step"), "dataset": str(args.dataset),
            "row": args.row, "file_key": scene.views.file_key[args.row], "date": float(years[0]),
            "own_code": own.tolist(), "variants": {n: {c: v.tolist() for c, v in e.items()} for n, e in variants},
            "guidance": args.guidance, "seed": args.seed}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    for priors in args.target_priors:
        folder = priors + args.tag
        (args.out / folder).mkdir(exist_ok=True)
        tiles = [label(photo, "input", [])]
        for name, edits in variants:
            code = own.copy()
            for cls, rgb in edits.items():
                where = class_slice(LOOK_CLASSES.index(cls))
                if args.consistent_global and np.isfinite(own[where]).all():
                    code[0:3] += share[cls] * (rgb - own[where])
                code[where] = rgb
            codes = np.stack([own] * 3 + [code] * 5)
            look = torch.from_numpy(model.look_stats.standardise(codes))
            look_uncond = (torch.from_numpy(model.look_stats.standardise(np.stack([own] * 8)))
                           if args.look_guidance else None)
            frames = render_views(model, pipeline, sample, years, valid, seed=args.seed, guidance=args.guidance,
                                  class_label=loss_cfg.class_label, precision=loss_cfg.precision, uncond_dates="same",
                                  dropped_prior_views=~is_ref if priors == "drop" else None, look=look,
                                  look_known=torch.ones(8, dtype=torch.bool), look_uncond=look_uncond)[3:]
            Image.fromarray(frames[0]).save(args.out / folder / f"{name}.png")
            spread = float(np.abs(frames.astype(np.float32) - frames[:1].astype(np.float32)).mean())
            print(f"{folder} {name}: written (targets differ from each other by {spread:.1f} gray levels)", flush=True)
            tiles.append(label(Image.fromarray(frames[0]), name, list(edits.values())))
        sheet = Image.new("RGB", (512 * len(tiles), 512))
        for k, t in enumerate(tiles):
            sheet.paste(t, (512 * k, 0))
        sheet.save(args.out / f"sheet_{folder}.jpg", quality=90)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
