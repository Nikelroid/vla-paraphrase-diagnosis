#!/bin/bash
#SBATCH --job-name=vd-retrieval
#SBATCH --partition=main
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=slurm-%x-%j.out
# Offline accuracy of the nearest-instruction lookup on all 4,092 LIBERO-Para paraphrases (CPU only), then the plan of
# the canonicalized condition. Submit from the repository root:   sbatch scripts/carc/retrieval.sbatch
# The allocation comes from SBATCH_ACCOUNT in ~/.bashrc, never from this file.
set -euo pipefail
# shellcheck disable=SC1091
source scripts/carc/env.sh
# shellcheck disable=SC1091
source "$ANALYSIS_VENV/bin/activate"
META="$LIBERO_PARA_ROOT/metrics/libero_para_metadata.csv"
python scripts/retrieval_offline.py --metadata "$META" --encoder hashing
python scripts/retrieval_offline.py --metadata "$META"
python scripts/make_plans.py --metadata "$META" --retrieval results/retrieval/all-mpnet-base-v2/retrieval.csv
git status --short plans results | head -n 20
