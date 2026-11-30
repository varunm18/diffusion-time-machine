#!/bin/bash
# Match old photos to modern posed photos (DINOv2, GPU), then draw the contact sheets and the summary. Run on one GPU:
#
#   SCRIPT=scripts/iconic/run_match.sh ARGS="" sbatch slurm/vet_h200.sbatch
#   SCRIPT=scripts/iconic/run_match.sh ARGS="--place 537" sbatch slurm/vet_h200.sbatch
set -euo pipefail
.venv/bin/python -u scripts/iconic/match.py "$@"
.venv/bin/python -u scripts/iconic/contact_sheet.py "$@"
.venv/bin/python -u scripts/iconic/summarize.py
