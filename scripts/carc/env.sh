# Shared settings for USC CARC (Discovery). Source it, do not run it:   source scripts/carc/env.sh
# It only sets variables. The SLURM allocation is read by sbatch from SBATCH_ACCOUNT in ~/.bashrc and is never written here.

type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
export PATH="$HOME/.local/bin:$PATH"

export VLADIAG_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Checkpoints, third-party checkouts and run outputs. About 60 GB when both models are set up. Keep it out of /scratch1,
# which CARC purges. Point it at project space in ~/.bashrc if the home quota is tight.
export VLADIAG_STORE="${VLADIAG_STORE:-$HOME/vladiag_store}"
export VLADIAG_VENVS="${VLADIAG_VENVS:-$HOME/venvs}"
export SIM_VENV="$VLADIAG_VENVS/vladiag-sim"
export ANALYSIS_VENV="$VLADIAG_VENVS/vladiag-analysis"

export LIBERO_PARA_ROOT="$VLADIAG_STORE/third_party/LIBERO-Para"
export OPENVLA_OFT_ROOT="$VLADIAG_STORE/third_party/openvla-oft"
export OPENPI_ROOT="$VLADIAG_STORE/third_party/openpi"

# LIBERO asks a question on stdin at first import unless this folder holds config.yaml (setup_envs.sh writes it).
export LIBERO_CONFIG_PATH="$VLADIAG_STORE/libero_config"
export HF_HOME="$VLADIAG_STORE/hf"
export OPENPI_DATA_HOME="$VLADIAG_STORE/openpi_data"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/scratch1/$USER/.cache/uv}"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Login nodes kill processes that start many BLAS threads.
if [ -z "${SLURM_JOB_ID:-}" ]; then export OPENBLAS_NUM_THREADS=1; fi

# Pinned third-party commits (2026-11-10).
export LIBERO_PARA_COMMIT=6338dd06aae4468553d736cbbf5354989de08fc4
export OPENVLA_OFT_COMMIT=e4287e94541f459edc4feabc4e181f537cd569a8
export OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
