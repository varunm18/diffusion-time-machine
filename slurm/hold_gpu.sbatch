#!/bin/bash
# Hold one A6000 for interactive steps: run commands on it with
#   srun --jobid=<this job> --overlap bash -c "..."
# (data building, depth, rendering). Cancel it when done: scancel <job>.
#
#   sbatch slurm/hold_gpu.sbatch
#
#SBATCH --job-name=dtm_hold
#SBATCH --partition=vulcan-jbhuang,vulcan-ampere
#SBATCH --account=vulcan-jbhuang
#SBATCH --qos=vulcan-medium
#SBATCH --gres=gpu:rtxa6000:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=data/logs/hold_%j.out
echo "[hold] $(date) $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
sleep infinity
