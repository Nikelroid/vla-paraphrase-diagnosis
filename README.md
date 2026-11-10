# Diagnosing Paraphrase-Induced Failures in Vision-Language-Action Models

CSCI 645 (Robot Manipulation, USC, Fall 2026) final project by Nima Kelidari.

VLA models lose a lot of success when a task instruction is reworded. LIBERO-Para reports that most of these failures come from picking the wrong task. GSR reports that the model still knows the task and the action pathway is what breaks. Both infer this indirectly. This project looks at what the robot actually does. On LIBERO-Goal, where ten tasks share one scene, we check the goal of all ten tasks and the objects the gripper touches at every control step, for OpenVLA-OFT and pi0.5 under LIBERO-Para paraphrases.

## What is measured

1. Behavior labels for every failed episode: another task completed, wrong target, right target but not completed, or no contact.
2. Agreement between these labels and the trajectory-distance classes used by LIBERO-Para (Near-GT, Far-GT, Cross-NearGT).
3. Closed-loop success of a training-free baseline that maps each paraphrase to the nearest training instruction.
4. Precision and recall of LIBERO's automatic success check against blind human labels.

The proposal is in `docs/proposal/`, the step-by-step plan in `docs/PLAN.md`, and the evaluation protocol in `docs/PROTOCOL.md`.

## Status (2026-11-10)

Setup is done and tested without the simulator. No model has been run yet.

- The ten LIBERO-Goal task files define the same scene, so every goal can be checked in any of the ten environments.
- The tasks do not share saved initial states, and fixture positions are not part of the saved state, so every episode sets a fixture seed that depends only on the initial state.
- A bag-of-words lookup already maps 84.4% of the 4,092 LIBERO-Para paraphrases to the right training instruction (`results/retrieval/hashing-bow/report.json`). The sentence encoder named in the proposal has not been run yet.

## Layout

| Path | Content |
|---|---|
| `src/vladiag/` | Package: tasks, paraphrases, plans, probes, rollout, labels, statistics, audit |
| `scripts/` | Command-line tools, and `scripts/carc/` for the USC CARC cluster |
| `plans/` | Episode lists for every condition (fixed, committed) |
| `tests/` | Unit tests that need no simulator |
| `docs/` | Proposal, plan, protocol, literature notes, cluster setup |
| `results/` | Small result files that are safe to commit |

## Quick start

Tests on any machine (Python 3.8 or newer, NumPy only):

```bash
pip install -e ".[dev]"
```

```bash
python -m pytest
```

On CARC, follow `docs/SETUP_CARC.md`. The short version:

```bash
bash scripts/carc/setup_envs.sh check
```

```bash
bash scripts/carc/setup_envs.sh sources && bash scripts/carc/setup_envs.sh analysis && bash scripts/carc/setup_envs.sh sim
```

```bash
sbatch scripts/carc/smoke_sim.sbatch
```

## Data and credits

The paraphrases in `plans/` come from LIBERO-Para (Kim et al., EMNLP 2026, MIT license, https://github.com/cau-hai-lab/LIBERO-Para). The simulator is LIBERO (Liu et al., NeurIPS 2023). The models are the public LIBERO checkpoints of OpenVLA-OFT (Kim et al., RSS 2025) and pi0.5 (Physical Intelligence, openpi). The per-step logging follows Jang et al. (arXiv 2610.41609).
