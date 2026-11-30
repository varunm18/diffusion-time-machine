#!/bin/bash
# One H200 for the change judge (scripts/vet/judge_change.py) or another vetting script. SCRIPT and ARGS from the env.
#
#   SCRIPT=scripts/vet/judge_change.py ARGS="data/vet/bench_pairs.jsonl data/vet/bench_judged.jsonl" sbatch slurm/vet_h200.sbatch
#
#SBATCH --job-name=dtm_vet
#SBATCH --partition=vulcan-ampere
#SBATCH --account=vulcan-jbhuang
#SBATCH --qos=vulcan-medium-h200
#SBATCH --gres=gpu:h200-sxm:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=data/logs/vet_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
echo "[vet] $(date) host=$(hostname) $SCRIPT $ARGS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
case "$SCRIPT" in *.sh) bash $SCRIPT $ARGS ;; *) .venv/bin/python $SCRIPT $ARGS ;; esac
echo "[vet] done $(date)"
