# Diagnosing Failures Caused by Reworded Instructions in Vision-Language-Action Models

CSCI 645 (Robot Manipulation, USC, Fall 2026) final project by Nima Kelidari.

VLA models lose a lot of success when a task instruction is reworded. LIBERO-Para reports that most of these failures come from picking the wrong task. GSR reports that the model still knows the task and the action pathway is what breaks. Both infer this indirectly. This project looks at what the robot actually does. On LIBERO-Goal, where ten tasks share one scene, we check the goal of all ten tasks and the objects the gripper touches at every control step, for OpenVLA-OFT and pi0.5 under LIBERO-Para paraphrases.

## What is measured

1. Behavior labels for every failed episode: another task completed, wrong target, right target but not completed, or no contact.
2. Agreement between these labels and the trajectory-distance classes used by LIBERO-Para (Near-GT, Far-GT, Cross-NearGT).
3. Closed-loop success of a training-free baseline that maps each paraphrase to the nearest training instruction.
4. Precision and recall of LIBERO's automatic success check against blind human labels.

Added after the main results:

5. Success and behavior labels after training on paraphrases, compared with a matched control.
6. Which task a linear probe reads from OpenVLA-OFT's hidden states before the first action.

The report is in `docs/report/report.tex`, the evaluation protocol in `docs/PROTOCOL.md`, and every run with its numbers in `docs/LOG.md`. The proposal is in `docs/proposal/` and the original plan in `docs/PLAN.md`.

## Main results

| | OpenVLA-OFT | pi0.5 |
|---|---|---|
| Success with the training instructions (500 episodes) | 94.8% | 97.6% |
| Success with paraphrases (1,288 episodes, weighted) | 64.6% | 72.8% |
| Failed paraphrase episodes that complete another task | 264 of 449 (58.8%) | 287 of 347 (82.7%) |
| Success with nearest-instruction lookup (1,288 episodes, weighted) | 81.7% | 82.8% |
| Held-out paraphrases after paraphrase training, against the control (430 episodes) | 86.0% against 63.5% | 87.9% against 71.2% |
| Task-file instructions after paraphrase training, against the control (250 episodes) | 74.8% against 68.4% | 92.4% against 81.6% |

- LIBERO-Para's Far-GT class mixes failures that complete another task with failures that touch the right object. Part of the reason is that failed paths are longer than successful ones.
- The human labels agree with LIBERO's success check on all 200 audited clips (OpenVLA-OFT only, one rater).
- The probe reads a completed task in 131 of 264 wrong-task failures. Shuffled predictions give 94, and always answering "put the bowl on the stove" gives 154.

The report gives the intervals, the tests and the limits of these results.

## Layout

| Path | Content |
|---|---|
| `src/vladiag/` | Package: tasks, paraphrases, plans, probes, rollout, labels, statistics, audit |
| `scripts/` | Command-line tools, and `scripts/carc/` for the USC CARC cluster |
| `plans/` | Episode lists for every condition (fixed, committed) |
| `tests/` | Unit tests that need no simulator |
| `docs/` | Report, proposal, plan, protocol, log, literature notes, cluster setup |
| `results/` | Labels of every episode, summary files and figures |
| `audit/` | Human labels of the audit clips |

## Quick start

Tests on any machine (Python 3.8 or newer, NumPy only):

```bash
pip install -e ".[dev]"
```

```bash
python -m pytest
```

The tables and figures of the report, from the files in `results/` (no GPU, needs NumPy and Matplotlib):

```bash
python scripts/make_tables.py && python scripts/make_figures.py --out results/figures
```

The episodes need a GPU and the LIBERO simulator. On CARC, follow `docs/SETUP_CARC.md`. The short version:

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

The paraphrases in `plans/` come from LIBERO-Para (Kim et al., EMNLP 2026, MIT license, https://github.com/cau-hai-lab/LIBERO-Para). The 25 extra sentences in `results/step6/train_mix.json` come from LIBERO-PRO (Zhou et al., arXiv 2510.03827). The simulator is LIBERO (Liu et al., NeurIPS 2023). The models are the public LIBERO checkpoints of OpenVLA-OFT (Kim et al., RSS 2025) and pi0.5 (Physical Intelligence, openpi). The per-step logging follows Jang et al. (arXiv 2610.41609).
