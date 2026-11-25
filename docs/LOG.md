# Run log

One entry per check or run: date, where it ran, the commit, what was run and what came out. Newest at the bottom. Keep numbers exact.

## 2026-11-10, laptop, before the first commit

Checks on files of LIBERO-Para at commit 6338dd06 (no simulator, no model).

- Task files: the ten LIBERO-Goal BDDL files have identical regions, fixtures, objects and init sections. Only the language, obj_of_interest and goal sections differ. Goal predicates and wordings are in `src/vladiag/tasks.py`, and `tests/test_tasks_bddl.py::test_task_table_matches_libero_files` passes against the real files. Only task 1 uses `In`.
- Wording: the `(:language)` line differs from the training instruction for tasks 0, 1, 5, 6 and 8. LIBERO-Para's fork builds `task.language` from that line. Upstream LIBERO builds it from the file name.
- Paraphrases: 4,092 rows in the metadata CSV, 43 cells, 430 strata of 1 to 10 paraphrases. Row ids match the 4,092 paraphrase file names one to one. 3,889 distinct strings when lowercased. One paraphrase equals its training instruction. 1,471 strings are all lowercase, 1,144 contain a question mark.
- Initial states (`scripts/check_init_states.py`, report in `results/checks/init_states.json`): 50 states of dimension 79 per task. 15 dimensions vary (indices 1 to 7, 10, 11, 17, 18, 24, 25, 31, 32, which are the arm joints and the x, y of the four objects). No state is shared between tasks. LIBERO-Para's `eval<i>` files equal the LIBERO-Goal files in alphabetical order.
- Prompt handling, read in the source: OpenVLA-OFT lowercases the instruction (`experiments/robot/openvla_utils.py`). openpi's tokenizer strips and replaces underscores and newlines but keeps case and punctuation (`src/openpi/models/tokenizer.py`).
- Success predicate, read in the source: for a region target, `In` requires only that the object position lies inside the region's box, because the contact check of a region always returns true.
- Retrieval, lexical baseline (`python scripts/retrieval_offline.py --encoder hashing`): 3,454 of 4,092 correct, 84.41%, Wilson 95% interval 83.26 to 85.49. By axis: action 96.8%, object 93.1%, compositional 80.0%. By task: 95.0, 93.4, 100.0, 94.3, 55.8, 96.3, 96.1, 78.7, 74.9, 60.1 for tasks 0 to 9. Report in `results/retrieval/hashing-bow/report.json`.
- Retrieval, smoke test of the sentence-encoder code path with `BAAI/bge-small-en-v1.5` (a model already on the laptop, not the registered encoder): 3,697 of 4,092, 90.35%. Not committed as a result.
- Plans written with seed 645 (counts in `plans/MANIFEST.json`).
- Unit tests: 53 pass, 1 skipped (the skipped one needs the real task files and passes when `LIBERO_GOAL_BDDL_DIR` is set).

Not done yet: anything on the cluster. The simulator and model code paths are untested.

## 2026-11-21 to 2026-11-23, CARC Discovery, step 0 (setup)

Commit `fc9c370` for everything in this entry. The store (`$VLADIAG_STORE`) is on scratch space and the environments are in `$HOME/venvs`.

- Sources (`setup_envs.sh sources`): LIBERO-Para at 6338dd0, openvla-oft at e4287e9, openpi at 215abfb (submodules aloha d1dc83a and libero f78abd6). uv 0.11.2.
- Analysis environment (`setup_envs.sh analysis`): Python 3.11.15, torch 2.15.0+cpu, sentence-transformers 6.3.0, NumPy 2.4.6.
- Simulator environment (`setup_envs.sh sim`): Python 3.10.20, torch 2.2.0, transformers 4.40.1 (openvla-oft fork at bc339d9), TensorFlow 2.15.0, NumPy 1.26.4, MuJoCo 3.3.2, robosuite 1.4.0, bddl 1.0.1, openpi-client 0.1.0. uv resolved all pins without changes.
- Unit tests with the real task files (`LIBERO_GOAL_BDDL_DIR` set): 54 passed in both environments, including `test_task_table_matches_libero_files`.
- Initial states (`scripts/check_init_states.py` on the cluster checkout): the report equals `results/checks/init_states.json` (10 tasks, 50 states each, dimension 79, 15 varying dimensions, 0 shared states, LIBERO-Para files equal the LIBERO-Goal files).
- Paraphrase sources (`scripts/check_paraphrase_sources.py`): 4,092 CSV rows, 4,092 task files, 4,092 identical strings. All ten plans ok.
- Simulator smoke test (`smoke_sim.sbatch`), job 14456551, node d14-08, Tesla V100-PCIE-32GB, driver 580.159.04, 3 min 10 s: ends with `SMOKE SIM OK`. All ten tasks render at 256 by 256 and the scene is upright. Geoms per object: bowl 41, cream cheese 2, wine bottle 24, plate 11, cabinet 43, stove 23, rack 12. No goal holds at initial state 0 of any task. Fixtures: same seed max difference 0 m, another seed 0.0074 to 0.0174 m. Zero policy (10 episodes of 120 steps): label D with `non_start` in 10 of 10, end effector moved at most 1.4 mm, no object moved, no gripper contact. Random policy (20 episodes of 120 steps): D 17 (all `motion_without_contact`) and B 3 (first contact with the wine rack, tasks 3, 4 and 5), no object moved. `env_done_mismatch` 0 in all 30 episodes. Speed with probes: 34 to 36 steps per second in 29 episodes, 13 in the first one. Environment build and reset: 24.0 s for the first task, 1.5 to 1.6 s after that.
- OpenVLA-OFT checkpoint (`setup_envs.sh weights`): 25 files, 14G, snapshot `c2d0f9f`.

## 2026-11-23, CARC Discovery, step 1 item 1 (retrieval)

Job 14568964, CPU, 1 min, commit `fc9c370`.

- Registered encoder (`sentence-transformers/all-mpnet-base-v2`, 10 candidates): 3,533 of 4,092 correct, 86.34%, Wilson 95% interval 85.25 to 87.36. By axis: action 97.6%, object 92.7%, compositional 82.5%. By task: 100.0, 81.5, 99.8, 89.6, 67.7, 72.4, 99.3, 58.1, 98.6, 95.9 for tasks 0 to 9. Report in `results/retrieval/all-mpnet-base-v2/report.json`.
- The lexical baseline ran again in the same job: 3,454 of 4,092, the same as on the laptop. One float in its report (`margin_mean_wrong`) differed in the last digit, so the committed report was kept.
- `plans/canonicalized_main.jsonl`: 1,288 episodes, 1,103 of them with the right retrieval. `make_plans.py` left all other plan files unchanged (only `MANIFEST.json` gained the new entry).

## 2026-11-23, CARC Discovery, step 0 part 4 (OpenVLA-OFT smoke test)

`smoke_policy.sbatch openvla_oft` on a Tesla V100-PCIE-32GB (driver 580.159.04). The jobs ran at commit `fc9c370` with the fixes that were committed later in `1a1ff23`.

- Job 14569151 (d14-07, 1 min 17 s) failed at import: `ImportError: cannot import name 'runtime_version' from 'google.protobuf'`. tensorflow-metadata 1.21.0 needs protobuf 5, and TensorFlow 2.15 needs protobuf below 5. `setup_envs.sh` now pins tensorflow-metadata 1.17.3, which works with protobuf 4.25.9.
- Job 14579983 (d14-12, 5 min 31 s), TensorFlow kept off the GPU: task 3 succeeded at step 76, task 9 at step 74, task 1 (initial state 0) failed after 300 steps, the repeat of task 3 succeeded at step 77. 1.09 to 1.32 s per policy call, 17.3 to 20.2 s per successful episode, 51.0 s for the failed one. Peak GPU memory allocated by torch 14.97 GiB of 31.73 GiB. The repeated episode was not identical.
- Job 14587887 (d14-12, 3 min 37 s), with deterministic kernels (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms`): three policy calls on the same observation gave identical chunks (max difference 0). Task 3 succeeded at step 77, task 9 at step 74, task 1 failed, the repeat of task 3 succeeded at step 76. 1.10 to 1.12 s per policy call, 16.9 to 17.9 s per successful episode, 50.3 s for the failed one. Peak memory 14.99 GiB.
- Repeated episode in job 14587887: the actions first differ at step 8 (the first action of the second chunk) by 1.63e-3, while the simulator states are identical through row 8. The model is deterministic for a fixed observation, so the difference comes from something the saved state does not hold, for example the rendered images. The cause is not known. Following section 3 of the protocol, OpenVLA-OFT results are reported with intervals, and step 2 runs all 1,288 canonicalized episodes instead of reusing canonical ones.
- `env_done_mismatch` was 0 in every smoke episode.
- Gate 0: passed except two items. The task 1 smoke episode fails (it also fails in the canonical run below, so it is the model at this initial state, not the episode loop). Repeated episodes are not identical (handled with intervals as above).

## 2026-11-24, CARC Discovery, step 1 items 2 to 4 (first OpenVLA-OFT numbers) and gate 1

Jobs 14733903 (`canonical`), 14733908 (`paraphrase_pilot`) and 14733909 (`replication_pilot`), each `--array=0-3`, run folder `oft_goal`, commit `1a1ff23`, all on Tesla V100-PCIE-32GB (nodes d14-10, d14-11, d14-15, d14-17, d14-18), 18:31 to 21:52 PST. Canonical shards took 0.81 to 0.86 h for 125 episodes, pilot shards 0.95 to 1.00 h for 107 or 108 episodes (about 33 s per paraphrase episode). In total 11.6 GPU-hours.

- `scripts/label_runs.py --run $VLADIAG_STORE/runs/oft_goal --out results/oft_goal`: 1,360 episodes, 0 with a `success_label_mismatch` or `env_done_mismatch` flag.
- Success: canonical 474 of 500, 94.8% (Wilson 92.5 to 96.4). Paraphrase pilot 271 of 430, 63.0%, weighted 62.5% (58.2 to 66.9). Replication pilot 260 of 430, 60.5%, weighted 59.9% (55.7 to 64.0).
- Canonical success by task: 47, 39, 50, 50, 46, 50, 50, 50, 42, 50 of 50 for tasks 0 to 9.
- Paired with canonical on the same initial-state keys: 94.4% against 63.0% for the paraphrase pilot (144 keys where only canonical succeeds, 9 where only the paraphrase does, exact McNemar p = 1.9e-32). Canonical at initial state 0 is 9 of 10 (task 1 fails), against 60.5% for the replication pilot (136 against 9, p = 2.9e-30).
- Failure labels. Canonical: A 3, B 6, C 16, D 1, U 0. Paraphrase pilot: A 96 (60%), B 24 (15%), C 29 (18%), D 9 (6%), U 1. Replication pilot: A 72 (42%), B 22 (13%), C 66 (39%), D 9 (5%), U 1.
- The most common A pattern is the goals of tasks 4 and 9 holding together (bowl on the stove and stove on): 53 of 96 A episodes in the paraphrase pilot and 34 of 72 in the replication pilot.
- Task 1 in the replication pilot: 9 of 43 succeed, 32 failures are C. The canonical episode at this initial state (t1_i00) fails as well.
- The 9 canonical A and B failures were rendered as full clips (job 14770864, any GPU, 33 s, with the new `scripts/carc/render_clips.sbatch`). Task 8, B (6 episodes): the robot goes for the wine bottle first, the grasp fails (the bottle slides about 4 cm or tips over), and the empty gripper then moves to the top of the cabinet and touches the rack or the cabinet for 5 steps or more. The touches on the bottle were shorter than 5 steps, so the first sustained contact is the rack or the cabinet. Task 4, A (3 episodes): the robot grasps the bowl, loses it next to the stove, moves the empty gripper over the stove, and the stove turns on (steps 189 to 227) with the gripper at the knob. The same first contacts occur in successful episodes: in task 4, 8 of 46 successes first touch the cream cheese, and in task 8, 7 of 42 first touch the rack. The label rules stay as fixed in the protocol (decision of 2026-11-24). This is a limit of the first-sustained-contact rule: a failed grasp of the instructed object can appear as B.
- Checks for the low canonical rate (gate 1): MuJoCo is 3.3.2. Image size and rotation, the resize helper, center crop, the prompt for all ten tasks, 10 settling steps, 300 policy steps, chunks of 8 and the gripper processing match `experiments/robot/libero/run_libero_eval.py` of openvla-oft. Differences on purpose: the fixture seed before every reset (protocol section 3), deterministic kernels, and TensorFlow on the CPU. The GPU type is still open: the canonical plan is queued on an A40 (job 14768038, run folder `oft_goal_a40`).
- Gate 1: not passed yet. Canonical success is 3.1 points under the published 97.9%, and the replication interval ends 0.7 points under the published 64.7%. No mismatch flags. Canonical failures are mostly C (16 of 26). The A40 run decides the GPU type before step 2.
