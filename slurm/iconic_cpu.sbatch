#!/bin/bash
# Harvest old photos of iconic places from Commons (scripts/iconic/): category walks + searches, metadata, dating,
# then old-photo thumbnails. Network-bound and slow on purpose (a generic User-Agent gets ~10 API calls per minute);
# resumable (walks, metadata pages and thumbnails are cached under data/iconic/<scene_id>/).
#
#   sbatch slurm/iconic_cpu.sbatch                      # every place
#   PLACES="537 27953" sbatch slurm/iconic_cpu.sbatch   # some places (scene ids)
#   DOWNLOAD=0 sbatch slurm/iconic_cpu.sbatch           # harvest only (download with old_photos.py elsewhere)
#
#SBATCH --job-name=dtm_iconic
#SBATCH --partition=vulcan-cpu
#SBATCH --account=vulcan-jbhuang
#SBATCH --qos=vulcan-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=data/logs/iconic_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export PYTHONDONTWRITEBYTECODE=1
ARGS=""
for p in ${PLACES:-}; do ARGS="$ARGS --place $p"; done
echo "[iconic] $(date) host=$(hostname) places=${PLACES:-all}"
.venv/bin/python -u scripts/iconic/harvest.py $ARGS
if [ "${DOWNLOAD:-1}" = 1 ]; then .venv/bin/python -u scripts/iconic/old_photos.py $ARGS; fi
echo "[iconic] done $(date)"
