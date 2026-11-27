#!/bin/bash
# One-time setup on CARC. Run from the repository root on a login node or in an OnDemand terminal:
#
#     bash scripts/carc/setup_envs.sh check       # tools, quota, GPU types (changes nothing)
#     bash scripts/carc/setup_envs.sh sources     # clone LIBERO-Para, openvla-oft and openpi at pinned commits
#     bash scripts/carc/setup_envs.sh analysis    # small CPU environment: retrieval, labels, tables
#     bash scripts/carc/setup_envs.sh sim         # simulator + OpenVLA-OFT + openpi client (Python 3.10)
#     bash scripts/carc/setup_envs.sh openpi      # openpi policy server (its own uv environment, Python 3.11)
#     bash scripts/carc/setup_envs.sh weights     # download the two checkpoints (about 30 GB)
#
# Every step can be run again. Nothing here asks for or stores credentials. Not yet run on CARC: read the output.
set -euo pipefail
# shellcheck disable=SC1091
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
STEP="${1:-check}"

need_uv() {
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  mkdir -p "$UV_CACHE_DIR" "$VLADIAG_VENVS" "$VLADIAG_STORE/third_party"
}

clone_at() {  # url, directory, commit
  if [ ! -d "$2/.git" ]; then git clone "$1" "$2"; fi
  git -C "$2" fetch -q origin
  git -C "$2" checkout -q "$3"
  echo "$(basename "$2") at $(git -C "$2" rev-parse --short HEAD)"
}

case "$STEP" in
check)
  { echo "repo: $VLADIAG_REPO"; echo "store: $VLADIAG_STORE"; echo "venvs: $VLADIAG_VENVS"; } | vd_mask
  if command -v uv >/dev/null; then uv --version; else echo "uv: not installed yet (the other steps install it)"; fi
  git --version
  if [ -n "${SBATCH_ACCOUNT:-}" ]; then echo "SBATCH_ACCOUNT: set"; else echo "SBATCH_ACCOUNT: NOT set (add it to ~/.bashrc)"; fi
  # Home quota only. The other blocks of myquota are project directories, and their names are allocation names.
  if command -v myquota >/dev/null; then
    myquota 2>/dev/null | awk '/^\//{show = ($0 ~ /^\/home/)} show' | vd_mask || true
  fi
  df -h "$HOME" 2>/dev/null | vd_mask || true
  if command -v noderes >/dev/null; then
    noderes -f -g | head -n 40 || true
  else
    sinfo -p gpu -o "%20N %12G %8t" | head -n 40 || true
  fi
  ;;

sources)
  need_uv
  clone_at https://github.com/cau-hai-lab/LIBERO-Para.git "$LIBERO_PARA_ROOT" "$LIBERO_PARA_COMMIT"
  clone_at https://github.com/moojink/openvla-oft.git "$OPENVLA_OFT_ROOT" "$OPENVLA_OFT_COMMIT"
  clone_at https://github.com/Physical-Intelligence/openpi.git "$OPENPI_ROOT" "$OPENPI_COMMIT"
  git -C "$OPENPI_ROOT" submodule update --init --recursive
  # LIBERO config, so that importing LIBERO never prompts.
  mkdir -p "$LIBERO_CONFIG_PATH"
  L="$LIBERO_PARA_ROOT/libero/libero"
  printf 'assets: %s/assets\nbddl_files: %s/bddl_files\nbenchmark_root: %s\ndatasets: %s/../datasets\ninit_states: %s/init_files\n' "$L" "$L" "$L" "$L" "$L" > "$LIBERO_CONFIG_PATH/config.yaml"
  cat "$LIBERO_CONFIG_PATH/config.yaml"
  ;;

analysis)
  need_uv
  [ -x "$ANALYSIS_VENV/bin/python" ] || uv venv --python 3.11 "$ANALYSIS_VENV"
  # shellcheck disable=SC1091
  source "$ANALYSIS_VENV/bin/activate"
  uv pip install torch --index-url https://download.pytorch.org/whl/cpu
  uv pip install -e "$VLADIAG_REPO[analysis,dev]"
  (cd "$VLADIAG_REPO" && python -m pytest)
  echo "analysis environment ready: $ANALYSIS_VENV"
  ;;

sim)
  need_uv
  [ -d "$OPENVLA_OFT_ROOT" ] || { echo "run the sources step first"; exit 1; }
  [ -x "$SIM_VENV/bin/python" ] || uv venv --python 3.10 "$SIM_VENV"
  # shellcheck disable=SC1091
  source "$SIM_VENV/bin/activate"
  # OpenVLA-OFT pins torch 2.2.0 and its own transformers fork. Flash attention is only needed for training.
  uv pip install -e "$OPENVLA_OFT_ROOT"
  # tensorflow-datasets leaves tensorflow-metadata unpinned. Its newest release (1.21.0 on 2026-11-23) imports
  # google.protobuf.runtime_version, which needs protobuf 5, while TensorFlow 2.15 needs protobuf below 5. Without this
  # pin the OpenVLA-OFT utilities fail at import. 1.17.3 is the newest release that imports with protobuf 4.25.
  uv pip install "tensorflow-metadata==1.17.3"
  # Simulator stack as in LIBERO-Para's OpenVLA-OFT guide. mujoco is pinned because newer versions changed LIBERO
  # results (openvla-oft issue 150 and arXiv 2609.37771 both point to 3.3.2).
  uv pip install "numpy<2" robosuite==1.4.0 bddl==1.0.1 future easydict matplotlib gym==0.25.2 msgpack msgpack-numpy cloudpickle pyyaml "imageio[ffmpeg]" "mujoco==3.3.2"
  uv pip install --config-settings editable_mode=compat -e "$LIBERO_PARA_ROOT"
  uv pip install -e "$OPENPI_ROOT/packages/openpi-client"
  uv pip install -e "$VLADIAG_REPO[dev]"
  python - <<'PY'
import importlib.metadata as m
for p in ["torch", "transformers", "tensorflow", "tensorflow-metadata", "protobuf", "numpy", "mujoco", "robosuite", "bddl", "openpi-client", "vladiag"]:
    try:
        print("%-16s %s" % (p, m.version(p)))
    except m.PackageNotFoundError:
        print("%-16s not installed" % p)
from libero.libero import get_libero_path
print("LIBERO bddl files:", get_libero_path("bddl_files"))
PY
  (cd "$VLADIAG_REPO" && LIBERO_GOAL_BDDL_DIR="$LIBERO_PARA_ROOT/libero/libero/bddl_files/libero_goal" python -m pytest)
  python "$VLADIAG_REPO/scripts/check_init_states.py" --init-root "$LIBERO_PARA_ROOT/libero/libero/init_files" | tail -n 12
  python "$VLADIAG_REPO/scripts/check_paraphrase_sources.py" --libero-para "$LIBERO_PARA_ROOT" --plans "$VLADIAG_REPO/plans"
  echo "simulator environment ready: $SIM_VENV. Next: sbatch scripts/carc/smoke_sim.sbatch"
  ;;

openpi)
  need_uv
  [ -d "$OPENPI_ROOT" ] || { echo "run the sources step first"; exit 1; }
  # rerun-sdk, a visualization package that lerobot lists, has wheels only for glibc 2.31 or newer, and Discovery runs
  # glibc 2.28, so uv sync fails on it. It is left out. openpi never imports it and the policy server does not need it.
  # Every other package is installed at the version in uv.lock. --no-deps keeps the second command from fetching it again.
  (cd "$OPENPI_ROOT" && GIT_LFS_SKIP_SMUDGE=1 uv sync --no-install-package rerun-sdk && GIT_LFS_SKIP_SMUDGE=1 uv pip install --no-deps -e .)
  echo "openpi server environment ready: $OPENPI_ROOT/.venv"
  ;;

weights)
  need_uv
  mkdir -p "$HF_HOME" "$OPENPI_DATA_HOME"
  # A subshell keeps the simulator environment out of the openpi step below.
  (
    # shellcheck disable=SC1091
    source "$SIM_VENV/bin/activate"
    python -c "from huggingface_hub import snapshot_download; print(snapshot_download('moojink/openvla-7b-oft-finetuned-libero-goal'))"
  )
  if [ -d "$OPENPI_ROOT/.venv" ]; then
    # --no-sync: a plain uv run would sync the environment and try to install rerun-sdk again (see the openpi step).
    (cd "$OPENPI_ROOT" && uv run --frozen --no-sync python -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))")
  else
    echo "openpi environment not built yet, skipped the pi05_libero checkpoint"
  fi
  du -sh "$HF_HOME" "$OPENPI_DATA_HOME" 2>/dev/null || true
  ;;

*)
  echo "unknown step: $STEP (use check, sources, analysis, sim, openpi or weights)"; exit 1 ;;
esac
