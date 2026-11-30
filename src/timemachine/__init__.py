"""Diffusion Time Machine: render a real place at a chosen date from a few photos.

The model is MVGenMaster (a multi-view diffusion model on the Stable Diffusion 2.1 U-Net) fine-tuned with a per-view
capture date and a per-view appearance code, on dated, posed MegaScenes photos.

Subpackages
-----------
mvgen
    The method: date and appearance conditioning of MVGenMaster, its data, training, evaluation and rendering.
conditioning
    Pieces shared by both backbones: Fourier date features and embedding, LoRA layers, which views see their date.
megascenes
    Read-only access to the MegaScenes dataset (S3 bucket, index files, per-image Commons metadata, COLMAP models).
dating
    Turning Wikimedia Commons metadata into capture-date intervals and image-type labels.
analysis
    Scene-level summaries ("census") of the packages above.
posing
    Posing old photos into a modern COLMAP model (VGGT-Omega, retrieval, alignment).
data, eval
    Single-scene datasets, hold-outs, splits and metrics (first written for SEVA; the hold-outs are shared).
seva
    The first backbone, Stable Virtual Camera (SEVA), kept for reference: date-conditioned SEVA and its training
    loop. Replaced by MVGenMaster on 2026-11-19 (docs/findings.md explains why).
"""
