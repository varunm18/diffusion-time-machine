"""Stand-ins for the heavy parts of the sampling scripts (``render_path``, ``benchmark_render``, ``look_edit``,
``search_paths``), so that their own logic can be unit tested on the CPU without any weights:

* :class:`FakeModel` takes the place of ``load_finetuned`` / ``load_mvgen``'s model: what the scripts read of it
  (``unet.eval()``, ``config.camera_longest_side``, ``look_stats``, ``sampling_pipeline()``) and nothing else;
* :class:`RenderRecorder` takes the place of ``timemachine.mvgen.probes.render_views``: it records every call and
  returns frames whose grey level says which call and which view they are (``frame_value``), so the files a
  script writes can be traced back to the call that made them.

``render_views`` itself (the pipeline call, priors, precision) is tested in ``tests/test_mvgen_trainer.py``.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


class FakeUNet:
    def __init__(self):
        self.eval_calls = 0

    def eval(self) -> "FakeUNet":
        self.eval_calls += 1
        return self


class FakePipeline:
    def __init__(self):
        self.progress_bar = None

    def set_progress_bar_config(self, **kwargs) -> None:
        self.progress_bar = kwargs


class FakeModel:
    """A model as the scripts see it; ``look_stats`` is None for a model without a look."""

    def __init__(self, look_stats=None, camera_longest_side: float = 5.0):
        self.unet = FakeUNet()
        self.config = SimpleNamespace(camera_longest_side=camera_longest_side)
        self.look_stats = look_stats
        self.pipelines = []

    def sampling_pipeline(self) -> FakePipeline:
        self.pipelines.append(FakePipeline())
        return self.pipelines[-1]


def frame_value(call: int, view: int) -> int:
    """The grey level of view ``view`` of the frames returned by call ``call`` (both from 0)."""
    return (40 * call + 3 * view + 1) % 256


class RenderRecorder:
    """Records ``render_views(model, pipeline, sample, year, valid, *, seed, **options)`` calls."""

    def __init__(self):
        self.calls = []

    def __call__(self, model, pipeline, sample, year, valid, *, seed, **options) -> np.ndarray:
        call = len(self.calls)
        self.calls.append(dict(model=model, pipeline=pipeline, sample=sample, year=year.clone(),
                               valid=valid.clone(), seed=seed, **options))
        n_views = sample["images"].shape[0]
        height, width = sample["images"].shape[-2:]
        frames = np.zeros((n_views, height, width, 3), dtype=np.uint8)
        for view in range(n_views):
            frames[view] = frame_value(call, view)
        return frames


