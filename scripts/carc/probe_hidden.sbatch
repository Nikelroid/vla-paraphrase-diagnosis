#!/bin/bash
#SBATCH --job-name=vd-probe
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=v100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=slurm-%x-%j.out
# Hidden states of OpenVLA-OFT at the first step of each episode (scripts/probe_hidden.py), for the probe of where a
# reworded task is lost. Added 2026-12-02, exploratory. Submit from the repository root:
#     sbatch scripts/carc/probe_hidden.sbatch oft_goal                 # canonical, paraphrase_main and empty plans
#     sbatch --time=00:30:00 scripts/carc/probe_hidden.sbatch smoke 2  # two initial-state keys only
# The allocation comes from SBATCH_ACCOUNT in ~/.bashrc.
set -euo pipefail
NAME="${1:?output name}"; LIMIT="${2:-0}"
# shellcheck disable=SC1091
source scripts/carc/env.sh
echo "job ${SLURM_JOB_ID:-interactive} probe $NAME on $(hostname) at $(date '+%F %T %Z'), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
# shellcheck disable=SC1091
source "$SIM_VENV/bin/activate"
python scripts/probe_hidden.py --plan plans/canonical.jsonl --plan plans/paraphrase_main.jsonl --plan plans/empty.jsonl \
  --limit-keys "$LIMIT" --out "$VLADIAG_STORE/probe/$NAME/hidden.npz"
echo "finished at $(date '+%F %T %Z')"
