#!/usr/bin/env python
"""Contact sheet to check poses from ``pose_old_photos.py`` by eye.

For every posed query: the photo with the model's 3D points projected onto it (the points its anchors observe,
colored by depth, near = red, far = blue), next to the photo alone and its best anchor. If the pose is right, the
point structure sits on the building everywhere, not only where the matches were.

    .venv/bin/python scripts/data/pose_check_sheet.py --poses data/posing/pnp_537 --place-dir data/iconic/537
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

FONT = "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"


def main() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location("pose_old_photos", Path(__file__).with_name("pose_old_photos.py"))
    pop = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pop)
    from scipy.spatial.transform import Rotation
    from timemachine.posing.pnp import read_observations

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--poses", type=Path, required=True, help="output folder of pose_old_photos.py")
    p.add_argument("--place-dir", type=Path, required=True)
    p.add_argument("--colmap-dir", type=Path)
    p.add_argument("--thumb", type=int, default=420)
    p.add_argument("--per-sheet", type=int, default=12)
    args = p.parse_args()
    poses = pd.read_parquet(args.poses / "poses.parquet")
    poses = poses[poses.ok].sort_values("inliers", ascending=False)
    old = pd.read_parquet(args.place_dir / "old_photos.parquet").set_index("file_key")
    modern = pd.read_parquet(args.place_dir / "modern.parquet")
    names = dict(zip(modern.bucket_path.str.replace(" ", "_"), modern.image))
    if args.colmap_dir is None:
        sid, model = int(args.place_dir.name), int(modern.model.mode()[0])
        args.colmap_dir = Path("data/megascenes/reconstruct") / f"{sid // 1000:03d}/{sid % 1000:03d}/colmap/{model}"
    obs = read_observations((args.colmap_dir / "images.bin").read_bytes(), set(names))
    p3d_ids, p3d_xyz = pop.read_points3d_xyz((args.colmap_dir / "points3D.bin").read_bytes())
    font = ImageFont.truetype(FONT, 18)
    T = args.thumb
    tiles = []
    for row in poses.itertuples():
        photo = ImageOps.exif_transpose(Image.open(args.place_dir / old.loc[row.key, "image"])).convert("RGB")
        photo.thumbnail((960, 960))
        anchors = json.loads(row.anchors)
        pids = np.unique(np.concatenate([obs[a].pid for a in anchors if a in obs]))
        xyz = p3d_xyz[np.searchsorted(p3d_ids, pids)]
        R = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw]).as_matrix()
        cam = xyz @ R.T + np.array([row.tx, row.ty, row.tz])
        front = cam[:, 2] > 0
        cam = cam[front]
        uv = cam[:, :2] / cam[:, 2:3] * row.focal + np.array([row.width / 2, row.height / 2])
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < row.width) & (uv[:, 1] >= 0) & (uv[:, 1] < row.height)
        uv, z = uv[inside], cam[inside, 2]
        overlay = photo.copy()
        draw = ImageDraw.Draw(overlay)
        if len(z):
            t = (np.log(z) - np.log(z).min()) / max(np.ptp(np.log(z)), 1e-6)
            for (x, y), c in zip(uv[:: max(1, len(uv) // 4000)], t[:: max(1, len(uv) // 4000)]):
                draw.ellipse((x - 1.5, y - 1.5, x + 1.5, y + 1.5), fill=(int(255 * (1 - c)), 60, int(255 * c)))
        anchor = Image.open(args.place_dir / names[anchors[0]]).convert("RGB")
        tile = Image.new("RGB", (3 * T, T), "white")
        for k, im in enumerate((photo, overlay, anchor)):
            im = im.copy()
            im.thumbnail((T, T))
            tile.paste(im, (k * T, 0))
        d = ImageDraw.Draw(tile)
        year = old.loc[row.key, "date_mid"]
        d.text((6, 4), f"{year:.0f}  {row.inliers} inliers / {row.inlier_anchors} anchors", fill="white", font=font,
               stroke_width=2, stroke_fill=(0, 0, 0))
        tiles.append(tile)
    for s in range(0, len(tiles), args.per_sheet):
        chunk = tiles[s:s + args.per_sheet]
        sheet = Image.new("RGB", (3 * T, T * len(chunk)), "white")
        for k, tile in enumerate(chunk):
            sheet.paste(tile, (0, k * T))
        sheet.save(args.poses / f"check_{s // args.per_sheet + 1:02d}.jpg", quality=85)
    print(f"{len(tiles)} posed photos in {args.poses}/check_*.jpg")


if __name__ == "__main__":
    main()
