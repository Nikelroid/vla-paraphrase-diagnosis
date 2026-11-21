# Setup on USC CARC (Discovery)

Everything heavy runs on the cluster. The laptop is only for editing, unit tests and writing. The scripts in `scripts/carc/` have not run on the cluster yet, so read their output the first time.

## Before you start

- `SBATCH_ACCOUNT` must be set in `~/.bashrc`. The job scripts read the allocation from there. It is never written in this repository, and no script prints it.
- The scripts never ask for or store a password or token.
- Check space first. The store needs about 60 GB when both models are set up (two checkpoints of roughly 15 GB each, three environments). The default store is `$HOME/vladiag_store`. To use project space, set `VLADIAG_STORE` in `~/.bashrc`. Do not use `/scratch1` for anything but caches, because it is purged.
- Project directories are named after allocations. The `check` step therefore prints only the home block of `myquota` and masks the allocation name in paths. In notes, logs and commits, write `$VLADIAG_STORE` and never the expanded path.

## Layout

| Variable | Default | Content |
|---|---|---|
| `VLADIAG_STORE` | `$HOME/vladiag_store` | third-party checkouts, checkpoints, run outputs |
| `VLADIAG_VENVS` | `$HOME/venvs` | `vladiag-sim` (Python 3.10) and `vladiag-analysis` (Python 3.11) |
| `LIBERO_CONFIG_PATH` | `$VLADIAG_STORE/libero_config` | LIBERO's config file, written by the setup script |
| `HF_HOME`, `OPENPI_DATA_HOME` | inside the store | model checkpoints |
| `UV_CACHE_DIR` | `/scratch1/$USER/.cache/uv` | package cache |

One simulator environment serves both models. OpenVLA-OFT runs inside it. pi0.5 runs in openpi's own server environment (Python 3.11, built by `uv sync` inside the openpi checkout), and the simulator environment talks to it through `openpi-client`. This keeps MuJoCo, robosuite and LIBERO identical for both models.

## Steps

Run from the repository root.

```bash
bash scripts/carc/setup_envs.sh check
```

```bash
bash scripts/carc/setup_envs.sh sources
```

```bash
bash scripts/carc/setup_envs.sh analysis
```

```bash
bash scripts/carc/setup_envs.sh sim
```

```bash
sbatch scripts/carc/smoke_sim.sbatch
```

```bash
bash scripts/carc/setup_envs.sh weights
```

```bash
sbatch scripts/carc/smoke_policy.sbatch openvla_oft
```

For pi0.5, later:

```bash
bash scripts/carc/setup_envs.sh openpi
```

```bash
bash scripts/carc/setup_envs.sh weights
```

```bash
sbatch scripts/carc/smoke_policy.sbatch openpi
```

Evaluation jobs take a plan, a policy and a run name. As an array, each task runs one shard, and finished episodes are skipped when a job is submitted again.

```bash
sbatch --array=0-3 scripts/carc/run_eval.sbatch plans/canonical.jsonl openvla_oft oft_goal
```

Always write arrays as `0-(N-1)`. The shard index is the array task id.

## Pinned versions

| Component | Version | Why |
|---|---|---|
| LIBERO-Para | commit 6338dd06 | simulator fork with the paraphrase files |
| openvla-oft | commit e4287e94 | pins torch 2.2.0 and its own transformers fork |
| openpi | commit 215abfb2 | pi0.5 server and client |
| MuJoCo | 3.3.2 | newer versions changed LIBERO results (openvla-oft issue 150, arXiv 2609.37771). openpi's example pins 3.2.3, which is the fallback if pi0.5 does not reproduce |
| robosuite | 1.4.0 | as in LIBERO and in LIBERO-Para's guide |
| NumPy | below 2 | required by LIBERO and TensorFlow 2.15 |

## GPU choice

- OpenVLA-OFT needs about 16 GB of GPU memory, so a 16 GB card is not enough. The job scripts ask for an A40 (`--gpus-per-task=a40:1`). A100 and L40S also work. The authors ran on A100 and say results can differ slightly on other GPUs, so pick one type and keep it for all conditions of a model. Write the type into `docs/LOG.md`.
- pi0.5 inference needs more than 8 GB.
- The simulator smoke test takes any GPU. It only renders.
- `noderes -f -g` shows free GPUs. Short time limits get scheduled sooner.

## Known pitfalls

| Symptom | Cause and fix |
|---|---|
| A job hangs at the first LIBERO import, or dies with `EOFError` | LIBERO asks a question on stdin when its config is missing. `source scripts/carc/env.sh` sets `LIBERO_CONFIG_PATH`, and the `sources` step writes `config.yaml` |
| `module: command not found` in a job | Job shells may lack the function. `env.sh` sources `/etc/profile.d/modules.sh` |
| A process is killed on the login node during imports | Too many BLAS threads. `env.sh` sets `OPENBLAS_NUM_THREADS=1` outside jobs |
| EGL errors at environment creation (`eglQueryString`, `Cannot initialize a EGL device display`) | Check that `MUJOCO_GL=egl` is set and that the job has a GPU. Then try `export MUJOCO_EGL_DEVICE_ID=0`. A reported fix for `eglQueryString` is `conda install -c conda-forge libegl-devel` (LIBERO issue 91). As a last resort `MUJOCO_GL=osmesa` renders on the CPU, slowly |
| `torch.load` fails on the initial-state files | Newer PyTorch refuses pickled arrays by default. Our code reads them with its own safe reader (`vladiag.initstates`), and the OpenVLA-OFT adapter sets `weights_only=False` for the model's own loads |
| Canonical success far below the published number | Check the MuJoCo version first, then the transformers fork (`pip show transformers` should point to the openvla-oft fork), then the GPU type |
| JAX takes most of the GPU memory | `env.sh` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false` |
| openpi's Docker instructions | Docker is not available on the cluster. `scripts/carc/start_openpi_server.sh` uses the documented path without Docker |
| The canonical instruction looks wrong for tasks 0, 1, 5, 6 or 8 | It was taken from `task.language` of the LIBERO-Para fork. Use `vladiag.tasks` |
| A video cannot be written | No ffmpeg on the node. `imageio[ffmpeg]` in the simulator environment brings its own binary |

## After a run

Run outputs stay in `$VLADIAG_STORE/runs`. Commit only small files: `results/<run>/labels.csv`, the tables next to it, and reports. Episode records (`.npz`), videos and SLURM logs are ignored by git.
