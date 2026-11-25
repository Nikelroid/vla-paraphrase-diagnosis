#!/bin/bash
#SBATCH --job-name=vd-smoke-policy
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=v100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
# Model smoke test: a few canonical episodes and one repeated episode.
#     sbatch scripts/carc/smoke_policy.sbatch openvla_oft
#     sbatch scripts/carc/smoke_policy.sbatch openpi
# OpenVLA-OFT needs about 16 GB of GPU memory. The default is a V100 (32 GB on Discovery), chosen on 2026-11-23 because
# V100s start fastest and A100 queues take days. The fallback is an A40: add --gpus-per-task=a40:1 to the sbatch line.
# Keep one GPU type for all runs of a model, because the OpenVLA-OFT authors report small differences between GPU types.
# The allocation comes from SBATCH_ACCOUNT in ~/.bashrc, never from this file.
set -euo pipefail
POLICY="${1:-openvla_oft}"
# shellcheck disable=SC1091
source scripts/carc/env.sh
echo "job ${SLURM_JOB_ID:-interactive} on $(hostname) at $(date '+%F %T %Z'), commit $(git rev-parse --short HEAD), policy $POLICY"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

EXTRA=()
if [ "$POLICY" = "openpi" ]; then
  # shellcheck disable=SC1091
  source scripts/carc/start_openpi_server.sh
  EXTRA=(--policy-arg "port=$OPENPI_PORT")
fi
# shellcheck disable=SC1091
source "$SIM_VENV/bin/activate"
# One folder per job, so a second smoke test does not overwrite the records and videos of the first.
python scripts/smoke_policy.py --policy "$POLICY" ${EXTRA[@]+"${EXTRA[@]}"} --out "$VLADIAG_STORE/smoke/$POLICY/job${SLURM_JOB_ID:-interactive}"
