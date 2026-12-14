"""Evaluation tools: baselines and metrics for judging the date-conditioned model.

retrieval
    Model-free "copy a real photo" baselines (nearest in date, nearest in camera),
    scored the same way as the plain-SEVA baseline so the two can be compared.
metrics
    PSNR, SSIM, and color-corrected (affine appearance-aligned) evaluation functions.
stats
    Paired, cluster-aware statistics: the clustered standard error, the cluster bootstrap, the
    exact sign test and Holm's adjustment. Pure NumPy; no model and no GPU.
benchmark
    Reads a benchmark's per-target scores and compares methods with them properly (paired over
    targets, clustered by place). What ``scripts/mvgen/benchmark_stats.py`` prints.
claims
    Every number the write-up quotes, tied to the committed file it comes from, so that re-scoring
    a benchmark without updating the documents is caught by ``scripts/report/check_claims.py``.

These three are not imported here: they are only needed by the evaluation commands, and importing
them would make every user of ``metrics`` pay for them.
"""
from timemachine.eval.metrics import (
    align_color,
    color_corrected_psnr,
    color_corrected_ssim,
    compute_metrics,
    psnr,
    ssim,
)
