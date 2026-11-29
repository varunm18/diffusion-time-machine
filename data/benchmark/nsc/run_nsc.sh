#!/bin/bash
# Train NSC on each listed benchmark set (3 inputs, 20,000 iterations) and render its targets with their own fitted
# embeddings (scripts/nsc/nsc_fit_render.py). Usage: run_nsc.sh <set> [<set> ...]   (inside a GPU job)
R=/fs/nexus-scratch/ltahboub/diffusion-time-machine; W=$R/data/benchmark/nsc/nsc_ws
export workspace=$W; source $R/external/NeuSC/.smoke/env.sh; cd $NSC_ROOT
for s in "$@"; do
  echo "[nsc] $(date +%T) train $s"
  python train_net.py --cfg_file $W/configs/$s.yaml > $W/train_$s.log 2>&1
  ls $W/trained_model/nsc/$s/sparse3/latest.pth > /dev/null 2>&1 || { echo "[nsc] $s: no checkpoint, see $W/train_$s.log"; continue; }
  echo "[nsc] $(date +%T) fit and render $s"
  python $R/scripts/nsc/nsc_fit_render.py --out $R/data/benchmark/nsc/nsc/$s -- --cfg_file $W/configs/$s.yaml > $W/render_$s.log 2>&1 \
    && echo "[nsc] $(date +%T) done $s" || echo "[nsc] $s: rendering failed, see $W/render_$s.log"
done
echo "[nsc] ALL DONE"
