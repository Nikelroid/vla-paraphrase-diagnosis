#!/bin/bash
#SBATCH --job-name=vd-smoke-sim
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=slurm-%x-%j.out
# Simulator smoke test on one GPU of any type (the GPU is used for off-screen rendering only).
# Submit from the repository root:   sbatch scripts/carc/smoke_sim.sbatch
# The allocation comes from SBATCH_ACCOUNT in ~/.bashrc, never from this file.
set -euo pipefail
# shellcheck disable=SC1091
source scripts/carc/env.sh
# shellcheck disable=SC1091
source "$SIM_VENV/bin/activate"
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname) at $(date '+%F %T %Z'), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python scripts/smoke_sim.py --out "$VLADIAG_STORE/smoke/sim"
