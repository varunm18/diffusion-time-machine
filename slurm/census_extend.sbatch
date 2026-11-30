#!/bin/bash
# Extend the dated-MegaScenes census beyond the 802 scenes: the TOP_N scenes with the largest reconstructions (cached
# scenes are skipped), plus the big scenes whose reconstructions are small or missing, then rebuild the census tables
# (data/tables/census_*.csv). Generic User-Agent (scripts/data/process_scenes_generic_ua.py).
#
#   TOP_N=5000 sbatch slurm/census_extend.sbatch
#
#SBATCH --job-name=dtm_census_ext
#SBATCH --partition=vulcan-cpu
#SBATCH --account=vulcan-jbhuang
#SBATCH --qos=vulcan-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=data/logs/census_ext_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
TOP_N=${TOP_N:-5000}
echo "[census-ext] $(date) host=$(hostname) top=$TOP_N"
.venv/bin/python scripts/data/process_scenes_generic_ua.py --top "$TOP_N" --workers 16
.venv/bin/python scripts/data/process_scenes_generic_ua.py --scene-file data/multiscene_plan/beyond/big_fragmented_scenes.txt --workers 16
.venv/bin/python scripts/data/census.py
echo "[census-ext] done $(date)"
