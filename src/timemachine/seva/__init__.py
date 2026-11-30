"""The first backbone: date-conditioned Stable Virtual Camera (SEVA), kept for reference.

The project started on SEVA and moved to MVGenMaster (``timemachine.mvgen``) on 2026-11-19: SEVA fragments on
in-the-wild photos unless run with its native 21 frames, and MVGenMaster was trained on MegaScenes and draws its
targets from depth-warped references. Needs SEVA installed (``scripts/seva/setup_seva.sh``).

model      date-conditioned SEVA: the date FiLM / embedding wrapper, loading, fine-tuning, inference
training   SEVA's fine-tuning loop: conditioning, the epsilon-prediction loss, probes, the trainer
"""
