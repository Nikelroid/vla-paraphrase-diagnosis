#!/bin/bash
#SBATCH --job-name=vd-render
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
# Re-render clips of recorded episodes from their saved simulator states. No model runs, the GPU of any type is used
# for off-screen rendering only. All arguments go to scripts/render_clips.py. Submit from the repository root:
#     sbatch scripts/carc/render_clips.sbatch --run "$VLADIAG_STORE/runs/oft_goal" --key audit/oft_goal/key.csv --out audit/oft_goal/clips
#     sbatch scripts/carc/render_clips.sbatch --run "$VLADIAG_STORE/runs/oft_goal" --episodes canonical/t4_i02 --last-steps 301 --out "$VLADIAG_STORE/clips/example"
# The allocation comes from SBATCH_ACCOUNT in ~/.bashrc, never from this file.
set -euo pipefail
# shellcheck disable=SC1091
source scripts/carc/env.sh
# shellcheck disable=SC1091
source "$SIM_VENV/bin/activate"
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname) at $(date '+%F %T %Z'), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python scripts/render_clips.py "$@"
