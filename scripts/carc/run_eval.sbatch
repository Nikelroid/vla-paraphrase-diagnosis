#!/bin/bash
#SBATCH --job-name=vd-eval
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=v100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%A_%a.out
# Run one plan with one policy. As an array job, each task takes one shard of the plan.
#
#     sbatch --array=0-3 scripts/carc/run_eval.sbatch plans/canonical.jsonl openvla_oft oft_goal
#     sbatch --array=0-7 scripts/carc/run_eval.sbatch plans/paraphrase_main.jsonl openvla_oft oft_goal
#     sbatch --array=0-3 scripts/carc/run_eval.sbatch plans/canonical.jsonl openpi pi05
#
# Arguments: plan file, policy (openvla_oft, openpi, random, zero), run name (folder under $VLADIAG_STORE/runs).
# Finished episodes are skipped, so the same command resumes a job that hit the time limit.
# Use the same GPU type for every condition of a model. The default is a V100 (chosen on 2026-11-23); the fallback is an
# A40 (add --gpus-per-task=a40:1 to the sbatch line). The allocation comes from SBATCH_ACCOUNT in ~/.bashrc.
set -euo pipefail
PLAN="${1:?plan file}"; POLICY="${2:?policy}"; RUN="${3:?run name}"
# shellcheck disable=SC1091
source scripts/carc/env.sh
INDEX="${SLURM_ARRAY_TASK_ID:-0}"
COUNT="${SLURM_ARRAY_TASK_COUNT:-1}"
echo "job ${SLURM_JOB_ID:-interactive} shard $INDEX/$COUNT on $(hostname) at $(date '+%F %T %Z'), commit $(git rev-parse --short HEAD)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

EXTRA=()
if [ "$POLICY" = "openpi" ]; then
  # shellcheck disable=SC1091
  source scripts/carc/start_openpi_server.sh
  EXTRA=(--policy-arg "port=$OPENPI_PORT")
fi
# Extra policy arguments, separated by spaces, for example a local checkpoint (step 6):
#     VD_POLICY_ARGS="checkpoint=$VLADIAG_STORE/step6/runs/oft_aug--52000_chkpt" sbatch --array=0-3 scripts/carc/run_eval.sbatch ...
for kv in ${VD_POLICY_ARGS:-}; do
  EXTRA+=(--policy-arg "$kv")
done
# shellcheck disable=SC1091
source "$SIM_VENV/bin/activate"
python scripts/run_eval.py --plan "$PLAN" --policy "$POLICY" ${EXTRA[@]+"${EXTRA[@]}"} --out "$VLADIAG_STORE/runs/$RUN" --shard "$INDEX/$COUNT"
