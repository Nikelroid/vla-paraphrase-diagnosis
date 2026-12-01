#!/bin/bash
#SBATCH --job-name=vd-finetune
#SBATCH --partition=gpu
#SBATCH --gpus-per-task=a40:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=slurm-%x-%j.out
# Step 6: post-train OpenVLA-OFT from its released LIBERO-Goal checkpoint (step 50,000) with OpenVLA-OFT's own trainer:
# LoRA rank 32, learning rate 1e-4, 2,000 steps at an effective batch of 8 (micro-batch 2, 4 accumulation steps), the
# released action head and proprio projector trained on, as in Li et al. (arXiv 2610.19438, App. R). Submit from the
# repository root:
#     sbatch scripts/carc/finetune_oft.sbatch aug 1.0          # instructions swapped for paraphrases
#     sbatch scripts/carc/finetune_oft.sbatch ctrl 0.0         # matched control, training instructions only
#     sbatch --time=00:30:00 scripts/carc/finetune_oft.sbatch aug 1.0 50010   # smoke test, 10 steps, no checkpoint
#     sbatch scripts/carc/finetune_oft.sbatch mix 1.0 52000 results/step6/train_mix.json   # another pool (4th argument)
# Each arm trains on its own copy of the released checkpoint in $VLADIAG_STORE/step6/teacher_<arm>, because the trainer
# rewrites config.json there. The result is $VLADIAG_STORE/step6/runs/oft_<arm>--52000_chkpt. The GPU is an A40 or an L40S
# (add --gpus-per-task=l40s:1 --time=03:30:00 to the sbatch line); both arms use the same type. The trainer runs in bfloat16
# autocast, which a V100 refuses ("Current CUDA Device does not support bfloat16", smoke job 15054906 on 2026-11-28).
# The allocation comes from SBATCH_ACCOUNT in ~/.bashrc.
set -euo pipefail
ARM="${1:?arm name}"; P="${2:?swap probability}"; MAX="${3:-52000}"; POOL="${4:-results/step6/train_paraphrases.json}"
REPO="$(pwd)"
# shellcheck disable=SC1091
source scripts/carc/env.sh
# shellcheck disable=SC1091
source "$SIM_VENV/bin/activate"
echo "job ${SLURM_JOB_ID:-interactive} arm $ARM p $P max_steps $MAX on $(hostname) at $(date '+%F %T %Z'), commit $(git rev-parse --short HEAD)"
echo "pool $POOL sha256 $(sha256sum "$POOL" | cut -c1-16)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
export WANDB_MODE=disabled TF_CPP_MIN_LOG_LEVEL=2
TEACHER="$VLADIAG_STORE/step6/teacher_$ARM"
[ -f "$TEACHER/action_head--50000_checkpoint.pt" ] || { echo "missing teacher copy $TEACHER"; exit 1; }
cd "$OPENVLA_OFT_ROOT"
python -m torch.distributed.run --standalone --nnodes 1 --nproc-per-node 1 "$REPO/scripts/finetune_oft_paraphrase.py" \
  --pool "$REPO/$POOL" --p "$P" --seed 645 -- \
  --vla_path "$TEACHER" --data_root_dir "$VLADIAG_STORE/datasets/modified_libero_rlds" --dataset_name libero_goal_no_noops \
  --run_root_dir "$VLADIAG_STORE/step6/runs" --run_id_override "oft_$ARM" \
  --use_l1_regression True --use_diffusion False --use_film False --num_images_in_input 2 --use_proprio True \
  --batch_size 2 --grad_accumulation_steps 4 --learning_rate 1e-4 --num_steps_before_decay 100000 \
  --max_steps "$MAX" --resume True --resume_step 50000 --save_freq 2000 --save_latest_checkpoint_only False \
  --image_aug True --lora_rank 32 --lora_dropout 0.0 --merge_lora_during_training True \
  --shuffle_buffer_size 20000 --wandb_entity none --wandb_project none
OUT="$VLADIAG_STORE/step6/runs/oft_$ARM--${MAX}_chkpt"
if [ -d "$OUT" ]; then
  # Write the auto map and the model files once here, so that the evaluation shards only read the checkpoint.
  python -c "import sys; from experiments.robot.openvla_utils import update_auto_map, check_model_logic_mismatch; update_auto_map(sys.argv[1]); check_model_logic_mismatch(sys.argv[1])" "$OUT"
  ls "$OUT"
fi
echo "finished arm $ARM at $(date '+%F %T %Z')"
