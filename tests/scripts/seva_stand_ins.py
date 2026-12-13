"""Stand-ins shared by the tests of the SEVA scripts (``scripts/seva``) and of ``timemachine.seva.model.loading``.

* :func:`view_table`: a view table of tiny real images in a temporary folder, with every column
  ``DatedViewsDataset`` needs (cameras on a gentle arc, one date per view), so the real dataset, ``load_view`` and
  the hold-out code can run on it in milliseconds;
* :class:`TinySeva`: SEVA's interface as ``SGMWrapper`` / ``DatedSGMWrapper`` see it (``time_embed``,
  ``model_channels``, ``forward(x, t, y, dense_y, num_frames)``) in a few dozen weights;
* :class:`EvalRecorder`: a model as the scripts touch it when they only call ``.eval()`` on it.

No SEVA weights, GPU or data folder are used anywhere.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch import nn


def view_table(folder: Path, dates, scene_id: int = 1, model: int = 0,
               size: tuple[int, int] = (32, 24)) -> pd.DataFrame:
    """One row per date: a random ``size`` (width, height) JPEG ``<folder>/<scene_id>_<i>.jpg`` (also its
    ``file_key``) and a camera turned by 0.1 rad per view about the up axis, 3 units from the origin."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(scene_id)
    width, height = size
    rows = []
    for i, date in enumerate(dates):
        path = folder / f"{scene_id}_{i}.jpg"
        Image.fromarray(rng.integers(0, 255, (height, width, 3), dtype=np.uint8)).save(path)
        angle = i * 0.1
        rows.append(dict(
            scene_id=scene_id, model=model, file_key=path.name, image_path=str(path), image_width=width,
            image_height=height, camera_width=10 * width, camera_height=10 * height, fx=300.0, fy=300.0,
            cx=5.0 * width, cy=5.0 * height, k1=0.0, k2=0.0, qw=np.cos(angle / 2), qx=0.0, qy=np.sin(angle / 2),
            qz=0.0, tx=0.05 * i, ty=0.0, tz=3.0, date_lo=float(date), date_hi=float(date) + 1.0, date_mid=float(date),
            medium="photo", is_monochrome=bool(date < 1970)))
    return pd.DataFrame(rows)


def write_dataset(folder: Path, dates, **kwargs) -> Path:
    """A dataset folder (``views.parquet`` + images) as the SEVA scripts read it; returns the folder."""
    view_table(folder / "images", dates, **kwargs).to_parquet(folder / "views.parquet")
    return folder


class TinySeva(nn.Module):
    """SEVA's interface: the output is the first 4 input channels plus a projection of ``time_embed(t)``."""

    model_channels = 8

    def __init__(self):
        super().__init__()
        self.time_embed = nn.Linear(1, 4 * self.model_channels)
        self.proj = nn.Linear(4 * self.model_channels, 4)
        self.calls = []

    def forward(self, x, t, y, dense_y, num_frames=None):
        self.calls.append({"num_frames": num_frames, "shape": tuple(x.shape)})
        emb = self.time_embed(t[:, None].float())
        return x[:, :4].float() + self.proj(emb)[:, :, None, None]


class EvalRecorder:
    """Counts ``eval()`` calls (and returns itself, as ``nn.Module.eval`` does)."""

    def __init__(self):
        self.eval_calls = 0

    def eval(self) -> "EvalRecorder":
        self.eval_calls += 1
        return self
