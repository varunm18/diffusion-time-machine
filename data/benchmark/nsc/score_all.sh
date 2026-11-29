#!/bin/bash
# Score all four methods (released MVGenMaster, ours, ours with the target's look, NSC) once every NSC set is rendered.
R=/fs/nexus-scratch/ltahboub/diffusion-time-machine; cd $R
export HF_HUB_OFFLINE=1 PYTHONPATH=$R/external/MVGenMaster:$R/src
for region in right full; do
  external/MVGenMaster/.venv/bin/python scripts/mvgen/benchmark_score.py --root data/benchmark/nsc \
    --methods released ours ours_own_look nsc --region $region > data/benchmark/nsc/scores_$region.md 2>&1
done
echo "[score] $(date +%T) done"
