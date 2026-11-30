"""Conditioning pieces shared by both backbones (MVGenMaster, and SEVA before it).

date_embedding   per-view decimal year -> Fourier features -> embedding (zero at init)
lora             low-rank adapters for linear layers (zero at init)
date_views       which views see their date, and the years a training step draws for them
"""
