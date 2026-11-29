#!/bin/bash
# Dense Neural Scene Chronology on Notre-Dame: train on every photo our model trained on, then render the held-out
# photos our evaluation scores, each with its appearance embedding fitted to the photo's left half.
# The scene and config come from scripts/nsc/scene_to_nsc.py (run first). Submit from the repository root:
#     sbatch slurm/nsc_dense.sbatch            (NAME=notre_dame_dense by default)
#     EPOCH=17 sbatch slurm/nsc_dense.sbatch   (render from 17.pth, e.g. when training later went NaN; training is skipped when latest.pth exists)
#SBATCH --job-name=dtm_nsc_dense
#SBATCH --partition=vulcan-jbhuang,vulcan-ampere
#SBATCH --account=vulcan-jbhuang
#SBATCH --qos=vulcan-medium
#SBATCH --gres=gpu:1
#SBATCH --exclude=vulcan[38-44]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=18:00:00
#SBATCH --output=data/logs/nsc_dense_%j.out
set -uo pipefail
R="${SLURM_SUBMIT_DIR:?submit with sbatch from the repository root}"
NAME="${NAME:-notre_dame_dense}"
W=$R/data/benchmark/nsc/nsc_ws
export workspace=$W
source "$R/external/NeuSC/.smoke/env.sh"
cd "$NSC_ROOT" || exit 1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
N_TRAIN=$(python -c "import json; print(json.load(open('$W/chronology/$NAME/test_rows.json'))['n_train'])")
echo "[nsc-dense] $(date +%T) train $NAME ($N_TRAIN training photos)"
if ! ls "$W/trained_model/nsc/$NAME/dense/latest.pth" >/dev/null 2>&1 || [[ "${RETRAIN:-0}" == 1 ]]; then
  python train_net.py --cfg_file "$W/configs/$NAME.yaml" > "$W/train_$NAME.log" 2>&1
fi
ls "$W/trained_model/nsc/$NAME/dense/latest.pth" >/dev/null 2>&1 || { echo "[nsc-dense] no checkpoint, see $W/train_$NAME.log"; exit 1; }
echo "[nsc-dense] $(date +%T) fit and render the held-out photos"
python "$R/scripts/nsc/nsc_fit_render.py" --n-ref "$N_TRAIN" --epoch "${EPOCH:--1}" --out "$R/data/benchmark/nsc/dense/$NAME" \
  -- --cfg_file "$W/configs/$NAME.yaml" > "$W/render_$NAME.log" 2>&1 \
  && echo "[nsc-dense] $(date +%T) done" || echo "[nsc-dense] rendering failed, see $W/render_$NAME.log"
