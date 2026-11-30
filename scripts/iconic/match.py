#!/usr/bin/env python
"""Match each place's old photos to its modern posed photos in DINOv2-large features (GPU job).

Same recipe as ``scripts/vet/build_pairs.py``: DINOv2-large from its local snapshot, CLS token, L2-normalized,
cosine similarity; modern photos are fetched from the MegaScenes bucket with the generic User-Agent and shrunk to
768 px (unlike build_pairs.py, EXIF orientation is applied first, so rotated phone photos are upright). Modern photos here are *all* real photos (``medium == "photo"``) from 2005 on that are posed in the scene's
largest COLMAP model (``data/tables/poses`` joined with ``data/tables/dates``), not build_pairs' 40-photo sample.

Writes per place, under ``data/iconic/<scene_id>/``: ``modern/`` (the modern images), ``modern.parquet``,
``matches.parquet`` (each old photo with its best modern match, the similarity, the 2nd/3rd best, and whether the old
photo is already posed in the scene's COLMAP models) and
``embeddings.npz``. True views of the place score about 0.6-0.8, other subjects about 0.1.

    SCRIPT=scripts/iconic/match.py ARGS="" sbatch slurm/vet_h200.sbatch
"""
from __future__ import annotations

import argparse
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

import timemachine.megascenes.s3 as s3
from places import BY_ID, PLACES, Place
from timemachine.config import DataPaths
from timemachine.megascenes.index import file_key
from timemachine.megascenes.poses import load_model

s3.USER_AGENT = "research-data-client/0.1"
DINO = next(Path("/fs/nexus-projects/wildnvs/liger/weights/hf/hub/models--facebook--dinov2-large/snapshots").iterdir())
OUT = DataPaths().root / "iconic"
MODERN_FROM = 2005
SIDE = 768


class Embedder:
    """DINOv2-large CLS features, L2-normalized (as in build_pairs.py)."""

    def __init__(self, device: str | None = None):
        from transformers import AutoImageProcessor, AutoModel
        self.proc = AutoImageProcessor.from_pretrained(DINO)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(DINO).eval().to(device)

    def __call__(self, images: list[Image.Image], batch: int = 32) -> np.ndarray:
        feats = []
        for i in range(0, len(images), batch):
            with torch.no_grad():
                x = self.proc(images=images[i:i + batch], return_tensors="pt").to(self.model.device)
                f = self.model(**x).last_hidden_state[:, 0]
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(feats) if feats else np.zeros((0, 1024), np.float32)


def scene_poses(paths: DataPaths, bucket: s3.MegaScenesBucket, place: Place) -> pd.DataFrame:
    """The census poses table of the scene; if it is empty (the census failed to fetch the models), the models are
    read from the bucket with the repo's ``load_model`` into ``data/iconic/<scene_id>/poses.parquet`` instead (the
    census table itself is left alone)."""
    poses = pd.read_parquet(paths.poses_table(place.scene_id))
    if len(poses):
        return poses
    own = OUT / str(place.scene_id) / "poses.parquet"
    if own.exists():
        return pd.read_parquet(own)
    scenes = pd.read_parquet(paths.scene_table, columns=["scene_id", "n_models"])
    n_models = int(scenes.loc[scenes.scene_id == place.scene_id, "n_models"].iloc[0])
    poses = pd.concat([load_model(bucket, paths, place.scene_id, m) for m in range(n_models)], ignore_index=True)
    poses.to_parquet(own, index=False)
    print(f"  census poses table empty: read {n_models} models from the bucket ({len(poses)} images)", flush=True)
    return poses


def modern_posed(paths: DataPaths, place: Place, poses: pd.DataFrame) -> pd.DataFrame:
    """The scene's modern photos posed in its largest model: file_key, image path in the bucket, date."""
    sid = place.scene_id
    dates = pd.read_parquet(paths.dates_table(sid))
    biggest = poses.groupby("model").file_key.nunique().idxmax()
    keys = set(poses[poses.model == biggest].file_key)
    modern = dates[(dates.medium == "photo") & dates.file_key.isin(keys) & (dates.date_lo >= MODERN_FROM)]
    index = pd.read_parquet(paths.images_index, columns=["cat", "image", "image_name"],
                            filters=[("cat", "==", place.scene)])
    index["file_key"] = index["image_name"].map(file_key)
    path = index.drop_duplicates("file_key").set_index("file_key")["image"]
    modern = modern[modern.file_key.isin(path.index)].copy()
    modern["bucket_path"] = modern.file_key.map(path)
    modern["model"] = int(biggest)
    modern["image"] = [f"modern/{hashlib.sha1(k.encode()).hexdigest()[:16]}.jpg" for k in modern.file_key]
    return modern[["file_key", "bucket_path", "model", "date_lo", "date_hi", "date_mid", "image"]].reset_index(drop=True)


def fetch_modern(bucket: s3.MegaScenesBucket, sid: int, bucket_path: str, dest: Path) -> Image.Image | None:
    """One modern photo from the bucket, shrunk to SIDE px (cached on disk)."""
    if dest.exists():
        return Image.open(dest).convert("RGB")
    try:
        image = Image.open(io.BytesIO(bucket.get(s3.image_key(sid, bucket_path))))
        image = ImageOps.exif_transpose(image).convert("RGB")  # the bucket holds originals with EXIF orientation
    except Exception:  # noqa: BLE001 - missing or broken file
        return None
    image.thumbnail((SIDE, SIDE), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    image.save(dest, quality=90)
    return image


def load_images(folder: Path, rel_paths: list[str]) -> list[Image.Image | None]:
    """Images on disk (None for missing/broken ones)."""
    def load(rel: str) -> Image.Image | None:
        try:
            return Image.open(folder / rel).convert("RGB")
        except Exception:  # noqa: BLE001
            return None
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(load, rel_paths))


def match_place(place: Place, embed: Embedder, paths: DataPaths, bucket: s3.MegaScenesBucket) -> None:
    folder = OUT / str(place.scene_id)
    old = pd.read_parquet(folder / "old_photos.parquet")
    old = old[old.downloaded].reset_index(drop=True)
    poses = scene_poses(paths, bucket, place)
    modern = modern_posed(paths, place, poses)
    with ThreadPoolExecutor(8) as pool:
        modern_images = list(pool.map(lambda r: fetch_modern(bucket, place.scene_id, r.bucket_path, folder / r.image),
                                      modern.itertuples()))
    keep = [im is not None for im in modern_images]
    modern, modern_images = modern[keep].reset_index(drop=True), [im for im in modern_images if im is not None]
    modern.to_parquet(folder / "modern.parquet", index=False)
    old_images = load_images(folder, old.image.tolist())
    ok = [im is not None for im in old_images]
    old, old_images = old[ok].reset_index(drop=True), [im for im in old_images if im is not None]
    print(f"{place.label}: {len(old)} old photos, {len(modern)} modern posed photos (model {modern.model.iloc[0]})",
          flush=True)
    old_emb, new_emb = embed(old_images), embed(modern_images)
    np.savez_compressed(folder / "embeddings.npz", old=old_emb, modern=new_emb,
                        old_keys=old.file_key.to_numpy(), modern_keys=modern.file_key.to_numpy())
    sim = old_emb @ new_emb.T
    order = np.argsort(-sim, axis=1)[:, :3]
    out = old.copy()
    for rank in range(3):
        idx = order[:, rank]
        suffix = "" if rank == 0 else f"_{rank + 1}"
        out[f"similarity{suffix}"] = sim[np.arange(len(old)), idx].round(4)
        out[f"match_key{suffix}"] = modern.file_key.to_numpy()[idx]
        out[f"match_image{suffix}"] = modern.image.to_numpy()[idx]
        out[f"match_year{suffix}"] = modern.date_mid.to_numpy()[idx]
    out["posed_in_scene"] = out.file_key.isin(set(poses.file_key))          # any COLMAP model of the scene
    out["posed_in_largest"] = out.file_key.isin(set(poses[poses.model == modern.model.iloc[0]].file_key))
    out.to_parquet(folder / "matches.parquet", index=False)
    main = out[(out.era == "main") & out.kind.isin(["photo", "unknown"])]
    print(f"  main-era photos matched: {int((main.similarity >= 0.6).sum())} at 0.6, "
          f"{int((main.similarity >= 0.5).sum())} at 0.5 (of {len(main)})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--place", type=int, action="append", help="scene id (repeatable); default: every place")
    args = p.parse_args()
    paths, bucket, embed = DataPaths(), s3.MegaScenesBucket(), Embedder()
    for place in [BY_ID[i] for i in args.place] if args.place else PLACES:
        if not (OUT / str(place.scene_id) / "old_photos.parquet").exists():
            print(f"{place.label}: no old_photos.parquet, skipped")
            continue
        match_place(place, embed, paths, bucket)


if __name__ == "__main__":
    main()
