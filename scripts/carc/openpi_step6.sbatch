#!/bin/bash
#SBATCH --job-name=vd-pi05-s6
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=v100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=slurm-%x-%j.out
# Step 6 for pi0.5 (scripts/openpi_step6.py), added 2026-12-02, exploratory. Submit from the repository root:
#     sbatch --time=02:00:00 scripts/carc/openpi_step6.sbatch lerobot        # stage 2 of the data (CPU work, any GPU node)
#     sbatch scripts/carc/openpi_step6.sbatch train aug 1.0 2000 16          # augmentation arm
#     sbatch scripts/carc/openpi_step6.sbatch train ctrl 0.0 2000 16         # control arm
#     sbatch --time=00:40:00 scripts/carc/openpi_step6.sbatch train aug 1.0 20 16   # smoke test
# The LeRobot data goes to $HF_HOME/lerobot, checkpoints to $VLADIAG_STORE/step6/openpi_ckpt/pi05_libero_step6_<arm>/<arm>.
# The allocation comes from SBATCH_ACCOUNT in ~/.bashrc.
set -euo pipefail
CMD="${1:?lerobot or train}"
# shellcheck disable=SC1091
source scripts/carc/env.sh
REPO="$(pwd)"
echo "job ${SLURM_JOB_ID:-interactive} $* on $(hostname) at $(date '+%F %T %Z'), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.92 WANDB_MODE=disabled
cd "$OPENPI_ROOT"
if [ "$CMD" = lerobot ]; then
  uv run --frozen --no-sync python "$REPO/scripts/openpi_step6.py" lerobot --npz-dir "$VLADIAG_STORE/datasets/libero_goal_npz"
else
  ARM="${2:?arm}"; P="${3:?p}"; STEPS="${4:-2000}"; BATCH="${5:-16}"
  uv run --frozen --no-sync python "$REPO/scripts/openpi_step6.py" train --arm "$ARM" --p "$P" --steps "$STEPS" --batch "$BATCH"
fi
echo "finished at $(date '+%F %T %Z')"
