#!/usr/bin/env python
"""Old/modern photo pairs of candidate places, for the change judge (``judge_change.py``).

For every scene in ``--scenes`` (a CSV with ``scene_id``, ``scene``, ``place``), from the census tables
(``data/tables/{dates,image_metadata,poses}``; run ``process_scenes.py`` first):

* old photos: real photographs (``medium == "photo"``) dated by 1960 at the latest (``date_hi <= 1960``) with
  ``date_confidence >= 0.5``, a pool of at most ``--n-old-pool`` spread over the decades (posed ones first within a
  decade); many show something else (interiors, details, events), so only the ``--n-old`` that match a modern photo
  best (and at least ``--min-similarity``) are judged;
* modern photos: photos from 2005 on that are posed in the scene's largest COLMAP model, ``--n-modern`` of them,
  evenly spaced over the model's images (a spread of viewpoints).

Images are fetched from the MegaScenes bucket (generic User-Agent), shrunk to ``--side`` px and kept under
``<out>/images/<scene_id>/``. Each old photo is paired with the modern photo closest to it in DINOv2-large features
(cosine of the CLS token; the model is read from its local snapshot); ``scene_stats.csv`` also counts the old photos
that match a modern one at 0.5 and 0.6 (true views of the place score about 0.6-0.8, other subjects about 0.1). Writes ``<out>/pairs.jsonl`` (the judge's input,
with ``scene_id``, ``similarity`` and whether the old photo is posed), plus ``--n-controls`` control pairs per scene
(``"control": true``: a modern photo and the closest modern photo taken 5+ years apart, the judge's no-change baseline) and ``<out>/scene_stats.csv`` (counts per scene).

    .venv/bin/python scripts/vet/build_pairs.py --scenes data/vet/shortlist.csv --out data/vet/candidates
"""
from __future__ import annotations

import argparse
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

import timemachine.megascenes.s3 as s3
from timemachine.config import DataPaths

s3.USER_AGENT = "research-data-client/0.1"
DINO = next(Path("/fs/nexus-projects/wildnvs/liger/weights/hf/hub/models--facebook--dinov2-large/snapshots").iterdir())


def file_key(name: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFC", name.rsplit("/", 1)[-1]).replace(" ", "_")


def pick_old(old: pd.DataFrame, n: int) -> pd.DataFrame:
    """Up to n photos, round-robin over decades (oldest decade first), posed and confident ones first."""
    old = old.assign(decade=(old.date_mid // 10 * 10).astype(int)).sort_values(
        ["decade", "posed", "date_confidence"], ascending=[True, False, False])
    groups = [g for _, g in old.groupby("decade")]
    out, k = [], 0
    while len(out) < n and any(k < len(g) for g in groups):
        out += [g.iloc[k] for g in groups if k < len(g)][: n - len(out)]
        k += 1
    return pd.DataFrame(out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-old", type=int, default=10, help="old photos judged per scene: the best-matching ones")
    p.add_argument("--n-old-pool", type=int, default=40, help="old photos fetched and matched per scene")
    p.add_argument("--min-similarity", type=float, default=0.4, help="old photos matching worse are not judged")
    p.add_argument("--n-modern", type=int, default=40)
    p.add_argument("--n-controls", type=int, default=3, help="modern-vs-modern control pairs per scene")
    p.add_argument("--side", type=int, default=768)
    args = p.parse_args()
    paths, bucket = DataPaths(), s3.MegaScenesBucket()
    scenes = pd.read_csv(args.scenes)
    index = pd.read_parquet(paths.images_index, columns=["cat", "image"],
                            filters=[("cat", "in", scenes["scene"].tolist())])
    index["file_key"] = index["image"].map(file_key)
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained(DINO)
    dino = AutoModel.from_pretrained(DINO).eval().to("cuda" if torch.cuda.is_available() else "cpu")

    def embed(images: list[Image.Image]) -> np.ndarray:
        feats = []
        for i in range(0, len(images), 32):
            with torch.no_grad():
                x = proc(images=images[i:i + 32], return_tensors="pt").to(dino.device)
                f = dino(**x).last_hidden_state[:, 0]
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(feats)

    def fetch(scene_id: int, image_path: str, dest: Path) -> Image.Image | None:
        if dest.exists():
            return Image.open(dest).convert("RGB")
        try:
            image = Image.open(io.BytesIO(bucket.get(s3.image_key(scene_id, image_path)))).convert("RGB")
        except Exception:
            return None
        image.thumbnail((args.side, args.side), Image.LANCZOS)
        image.save(dest, quality=90)
        return image

    pairs, stats = [], []
    for row in scenes.itertuples():
        sid = int(row.scene_id)
        try:
            dates = pd.read_parquet(paths.tables / "dates" / f"{sid}.parquet")
            poses = pd.read_parquet(paths.tables / "poses" / f"{sid}.parquet")
        except FileNotFoundError:
            print(f"{row.scene}: no census tables", flush=True)
            continue
        biggest = poses.groupby("model").size().idxmax() if len(poses) else None
        posed = set(poses.file_key)
        files = index[index.cat == row.scene].drop_duplicates("file_key").set_index("file_key")["image"]
        photos = dates[(dates.medium == "photo") & dates.file_key.isin(files.index)].assign(
            posed=lambda d: d.file_key.isin(posed))
        old = photos[(photos.date_hi <= 1960) & (photos.date_confidence >= 0.5)]
        modern_keys = poses[(poses.model == biggest)].file_key.drop_duplicates()
        modern = photos[photos.file_key.isin(modern_keys) & (photos.date_lo >= 2005)]
        stats.append({"scene_id": sid, "scene": row.scene, "old_photos": len(old), "old_posed": int(old.posed.sum()),
                      "old_pre1920": int((old.date_hi <= 1920).sum()), "modern_posed": len(modern),
                      "largest_model": len(set(poses[poses.model == biggest].file_key)) if biggest is not None else 0})
        if len(old) == 0 or len(modern) == 0:
            continue
        old_pick = pick_old(old, args.n_old_pool)
        modern_pick = modern.iloc[np.linspace(0, len(modern) - 1, min(args.n_modern, len(modern))).round().astype(int)]
        folder = args.out / "images" / str(sid)
        folder.mkdir(parents=True, exist_ok=True)
        jobs = [(k, files[k], folder / f"{i:03d}_{'old' if j == 0 else 'new'}.jpg")
                for j, frame in enumerate((old_pick, modern_pick)) for i, k in enumerate(frame.file_key)]
        with ThreadPoolExecutor(8) as ex:
            images = list(ex.map(lambda t: fetch(sid, t[1], t[2]), jobs))
        got = {t[2]: im for t, im in zip(jobs, images) if im is not None}
        olds = [(r, folder / f"{i:03d}_old.jpg") for i, r in enumerate(old_pick.itertuples())
                if folder / f"{i:03d}_old.jpg" in got]
        news = [(r, folder / f"{i:03d}_new.jpg") for i, r in enumerate(modern_pick.itertuples())
                if folder / f"{i:03d}_new.jpg" in got]
        if not olds or not news:
            continue
        new_emb = embed([got[f] for _, f in news])
        sim = embed([got[f] for _, f in olds]) @ new_emb.T
        # controls: modern photo vs its closest modern photo taken 5+ years apart (the judge's no-change baseline)
        years = np.array([r.date_mid for r, _ in news])
        msim = new_emb @ new_emb.T
        for c in np.linspace(0, len(news) - 1, min(args.n_controls, len(news))).round().astype(int):
            ok = np.abs(years - years[c]) >= 5
            if not ok.any():
                continue
            k = int(np.where(ok, msim[c], -9).argmax())
            (r1, f1), (r2, f2) = sorted([news[c], news[k]], key=lambda t: t[0].date_mid)
            pairs.append({"id": f"{sid}|ctrl|{r1.file_key}", "scene_id": sid, "scene": row.scene, "place": row.place,
                          "a": str(f1.resolve()), "a_year": int(round(r1.date_mid)), "b": str(f2.resolve()),
                          "b_year": int(round(r2.date_mid)), "similarity": round(float(msim[c, k]), 3),
                          "control": True, "old_key": r1.file_key, "new_key": r2.file_key})
        best = sim.max(axis=1)
        stats[-1].update({"old_pool": len(olds), "old_matched_06": int((best >= 0.6).sum()),
                          "old_matched_05": int((best >= 0.5).sum()), "best_match": round(float(best.max()), 3)})
        keep = [i for i in np.argsort(-best)[: args.n_old] if best[i] >= args.min_similarity]
        for i in keep:
            (o, of), s = olds[i], sim[i]
            m, mf = news[int(s.argmax())]
            pairs.append({"id": f"{sid}|{o.file_key}", "scene_id": sid, "scene": row.scene, "place": row.place,
                          "a": str(of.resolve()), "a_year": int(round(o.date_mid)), "b": str(mf.resolve()),
                          "b_year": int(round(m.date_mid)), "similarity": round(float(s.max()), 3),
                          "old_posed": bool(o.posed), "control": False, "old_key": o.file_key,
                          "new_key": m.file_key})
        print(f"{row.scene}: {len(old)} old ({int(old.posed.sum())} posed), {len(modern)} modern posed, "
              f"{int((best >= 0.6).sum())}/{len(olds)} old matched at 0.6, {len(keep)} pairs", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "pairs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pairs))
    pd.DataFrame(stats).to_csv(args.out / "scene_stats.csv", index=False)
    print(f"{len(pairs)} pairs from {len(stats)} scenes")


if __name__ == "__main__":
    main()
