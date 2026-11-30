#!/bin/bash
# Vet places for historical change: shortlist (census tables) -> old/modern pairs -> change judge. Resumable: images
# already fetched and pairs already judged are kept. Run on one H200:
#
#   SCRIPT=scripts/vet/run_vet.sh ARGS=data/vet/candidates sbatch slurm/vet_h200.sbatch
set -euo pipefail
OUT=${1:-data/vet/candidates}
mkdir -p "$OUT"
.venv/bin/python scripts/vet/select_shortlist.py --out "$OUT/shortlist.csv"
.venv/bin/python scripts/vet/build_pairs.py --scenes "$OUT/shortlist.csv" --out "$OUT"
.venv/bin/python scripts/vet/judge_change.py "$OUT/pairs.jsonl" "$OUT/judged.jsonl"
