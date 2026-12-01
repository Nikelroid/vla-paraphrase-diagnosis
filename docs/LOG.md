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

## 2026-11-25, CARC Discovery, step 3 items 1 and 2 (pi0.5 setup and smoke test)

These ran while the step 2 jobs ran (step 3 item 1 needs nothing from step 2).

- openpi environment (`setup_envs.sh openpi`, openpi at `215abfb`): the first `uv sync` failed. `rerun-sdk==0.23.1` in openpi's `uv.lock` (a dependency of lerobot) has wheels only for glibc 2.31 or newer, and Discovery has glibc 2.28. `setup_envs.sh` now leaves out this one package (`uv sync --no-install-package rerun-sdk`, then `uv pip install --no-deps -e .`). Every other package is installed at its `uv.lock` version. Second attempt: 239 packages in 116 s. The server modules import, and rerun is not installed (openpi does not import it).
- pi0.5 checkpoint (`setup_envs.sh weights`, which now uses `uv run --frozen --no-sync` so that it does not try to install rerun-sdk again): `pi05_libero`, 11G in `$VLADIAG_STORE/openpi_data`, 150 s. On its first load the server also fetched the PaliGemma tokenizer (`gs://big_vision/paligemma_tokenizer.model`, 4,264,023 bytes), which is part of the model. It is cached now.
- Server: openpi's `serve_policy.py` listens on all interfaces. It now runs through the new `scripts/carc/serve_openpi_local.py`, which runs it unchanged but binds it to 127.0.0.1, because the client runs in the same job. `start_openpi_server.sh` now also stops the job if the server is not listening after 30 minutes. The server log shows `server listening on 127.0.0.1:29675`. Its one traceback (`did not receive a valid HTTP request`) comes from the port check of the start script, which opens and closes a connection without a request.
- Smoke test (`smoke_policy.sbatch openpi`): job 14871010, node d14-07, Tesla V100-PCIE-32GB, driver 580.159.04, 7 min 17 s, commit `8370587` plus the uncommitted script changes above (diff saved as `$VLADIAG_STORE/smoke/openpi/code__20261126T023757Z__8370587.patch`). The job started at 21:54:21 PST, and the server began to load the model at 21:58:15 and read the checkpoint in 8.25 s.
- Results: task 3 succeeded at step 75, task 9 at step 84, task 1 at initial state 0 at step 219 (OpenVLA-OFT fails this episode), and the repeat of task 3 at step 76. 1.120 to 1.126 s per policy call (5 actions are executed per call), 24.7 to 27.2 s per episode for tasks 3 and 9, 61.5 s for task 1. `env_done_mismatch` was 0 in all four episodes.
- Repeats: three calls on the same observation gave different chunks (max difference 7.98e-2). The repeated task 3 episode differs from its first action on (6.1e-2). The largest difference over the common steps, 2.008, is the gripper at step 78, which is closed in one run and open in the other. openpi's `Policy.infer` accepts a `noise` argument, but the websocket server calls `infer(obs)` without it, and the random key starts at `jax.random.key(0)` when the server starts and is split at every call. So the client cannot pass noise or a seed in this version, and pi0.5 is treated as stochastic, as planned.
- Prompt: the client sends the instruction unchanged (this is what `prompt_as_sent` records). The `pi05_libero` config sets `discrete_state_input=False`, so the tokenizer encodes `prompt.strip()` with underscores and line breaks replaced by spaces, followed by a line break. The state goes to the model as numbers, not as text. Letter case and punctuation reach the model. No default prompt is set, and openpi's default prompt would only fill a missing key, so an empty instruction reaches the model as an empty string.
- GPU memory was not measured. The model runs in the server process, and the smoke script measures only torch memory in its own process. `env.sh` sets `XLA_PYTHON_CLIENT_PREALLOCATE=false`.

## 2026-11-25, CARC Discovery, step 2 (full OpenVLA-OFT runs) and gate 2

Jobs 14870852 (`paraphrase_main`), 14870853 (`canonicalized_main`), 14870854 (`empty`), 14870855 (`nonce`) and 14870856 (`counterfactual`), each `--array=0-7`, and 14870857 (`bddl_wording`, `--array=0-3`). Run folder `oft_goal`, commit `8370587` (`src/` and `scripts/run_eval.py` unchanged since `1a1ff23`). All 44 shards ran on Tesla V100-PCIE-32GB (nodes d14-06, d14-07, d14-09 to d14-13, d14-15, d14-17, d14-18), 18:21 to 22:16 PST, 37.63 GPU-hours. Nima decided on 2026-11-25 to run step 2 on V100 before gate 1 passed.

- The 430 `paraphrase_pilot` episodes are part of `paraphrase_main` and were reused, so 858 new paraphrase episodes ran (568 successes). All 1,288 `canonicalized_main` episodes ran, because OpenVLA-OFT repeats are not identical (gate 0).
- All 44 logs end with `finished`. A count with the functions that `run_eval.py` uses (`read_plan`, `done_ids`) finds 0 episodes left in all nine plans of the run folder (5,256 records).
- `scripts/label_runs.py --run $VLADIAG_STORE/runs/oft_goal --out results/oft_goal` (223 s): 5,256 episodes, 0 with a `success_label_mismatch` or `env_done_mismatch` flag. Other flags: `motion_without_contact` 55, `tied_first_contact` 15, `wrong_drawer` 1.
- Success: paraphrase 839 of 1,288, 65.1% (Wilson 62.5 to 67.7), weighted 64.6% (62.1 to 67.1), against the published 64.7%. (Corrected on 2026-11-28; the first version said 63.8% (60.9 to 66.7), because the 430 reused pilot records kept the pilot weight. See the 2026-11-28 entry.) Canonicalized 1,055 of 1,288, 81.9% (79.7 to 83.9), weighted 81.7% (79.8 to 83.7). Counterfactual 483 of 500, 96.6% (94.6 to 97.9). BDDL wording 171 of 250, 68.4% (62.4 to 73.8). Canonical (94.8%) and replication (weighted 59.9%) are unchanged from step 1.
- Paired on the same initial-state keys (exact McNemar): canonical 94.7% over the pairs against paraphrase 65.1% (408 pairs where only canonical succeeds, on 286 keys, and 27 where only the paraphrase does, on 18 keys, p = 1.7e-88; corrected on 2026-11-28, the first version called these pairs keys). Canonicalized 81.9% against paraphrase 65.1% (312 against 96, p = 9.6e-28). Canonical 94.7% against canonicalized 81.9% (173 against 8, p = 1.7e-41). Canonical 91.2% against BDDL wording 68.4% (67 against 10, p = 1.7e-11).
- Failure labels. Paraphrase: A 264 (59%), B 65 (14%), C 88 (20%), D 30 (7%), U 2. Canonicalized: A 176 (76%), B 17 (7%), C 28 (12%), D 12 (5%), U 0. Counterfactual: A 0, B 2, C 14, D 1, U 0. BDDL wording: A 35 (44%), B 20 (25%), C 24 (30%), D 0, U 0.
- Prompts without a task. Empty: G 411 (82%), T 89 (18%), D 0. Nonce: G 423 (85%), T 75 (15%), D 2. Goals completed in the G episodes: empty, goal 9 alone 207, goals 4 and 9 92, goal 6 88, goal 4 alone 19; nonce, goals 4 and 9 211, goal 9 alone 106, goal 6 82, goal 4 alone 19.
- Other goals in the A failures. Paraphrase: goals 4 and 9 together 135 of 264 (the most common pattern, as in step 1), then goal 5 (35), goal 4 (18), goal 0 (17), goal 7 (13). Canonicalized: goal 8 (71), goal 2 (45), goal 5 (28), goal 9 (17).
- Trajectory classes (`scripts/traj_labels.py`, reference paths from the successful canonical episodes, 18 s): of 449 failed paraphrase episodes, 0 are Near-GT, 7 Cross-NearGT (A 6, C 1) and 442 Far-GT (A 258, B 65, C 87, D 30, U 2). Envelope thresholds per task 0.0215 to 0.0505. Written to `results/oft_goal/traj_labels.csv` and `traj_vs_state.json`.
- Gate 2: passed. All plans complete, labels and tables written, no mismatch flags. Gate 1 is still open: the A40 canonical check (job 14768038) has not started.

## 2026-11-26, CARC Discovery, gate 1 GPU check (OpenVLA-OFT canonical on A40)

Job 14768038 (`canonical`, `--array=0-3`), run folder `oft_goal_a40`, commit `8370587`, NVIDIA A40 (46068 MiB, driver 580.159.04), node a04-20. Submitted 2026-11-24 20:57 PST, ran 2026-11-26 01:17 to 02:25 PST. Shards took 0.26 to 0.27 h for 125 episodes, against 0.81 to 0.86 h on the V100.

- `scripts/label_runs.py` into a scratch folder (not into `results/`): 500 episodes, 0 with a mismatch flag. Success 478 of 500, 95.6% (Wilson 93.4 to 97.1), against 474 of 500, 94.8%, on the V100.
- By task (V100 against A40, of 50): task 1 39 against 42, task 3 50 against 49, task 4 46 against 47, task 8 42 against 43. Tasks 0 (47), 2, 5, 6, 7 and 9 (50) are equal.
- Paired on the same 500 episodes: 471 succeed on both GPUs, 3 only on the V100, 7 only on the A40, 19 fail on both (exact McNemar p = 0.344). 17 of the 19 joint failures get the same label on both GPUs. t1_i00 fails on both (C). A40 failure labels: A 2, B 5, C 14, D 1.
- Result: the GPU type does not explain the gap to the published 97.9%. The gap is 2.3 points on the A40 and 3.1 points on the V100, and mostly the same episodes fail. The V100 stays the GPU for OpenVLA-OFT.
- Gate 1: passed with one exception (Nima's decision, 2026-11-26). Canonical success is 94.8% on the V100 and 95.6% on the A40, 2.3 to 3.1 points under the published 97.9%, on both GPUs and with the same failing episodes. The report states this gap. Everything else in gate 1 holds: no mismatch flags, canonical failures mostly C, and the paraphrase rate (weighted 64.6%, 62.1 to 67.1, corrected on 2026-11-28 from 63.8%) matches the published 64.7%.

## 2026-11-26, CARC Discovery, step 4 items 1 and 2 (audit sample and clips)

- `scripts/audit.py sample --labels results/oft_goal/labels.csv --out audit/oft_goal` (defaults: seed 645, 100 checker successes and 100 checker failures from `canonical` and `paraphrase`, task 1 at 30%): 200 clips, `sheet.csv` (clip id and instruction only) and `key.csv`. The clip ids are assigned after a shuffle.
- `render_clips.sbatch --run $VLADIAG_STORE/runs/oft_goal --key audit/oft_goal/key.csv --out audit/oft_goal/clips`: job 14947816, node e22-09, Tesla P100-PCIE-16GB, 5 min 46 s, commit `8370587`. All 200 clips have 140 frames (the last 120 recorded steps, then the final frame held), 256 by 256, 20 fps, 7.0 s. No fixture drift warnings. 11.7 MB in total.
- Labels are entered in a private web page that shows each clip, a still of its final frame and the instruction, and stores the labels as they are made. They are exported to `sheet.csv` before `audit.py score`. The page shows nothing from `key.csv`.
- Labeling guide on that page, besides the protocol question ("At the end of the clip, has the robot completed the task in the instruction?"): judge the final state; yes = the scene shows the task done, no = not done, unsure = cannot tell from the video. Hard cases: only the task in the instruction counts (other changes are ignored); done earlier but undone at the end is no; a two-part task with one part done is no; an object still held in the air is no, and an object resting on or in the target while the gripper still touches it is yes; a hidden deciding part is unsure; a borderline position gets a decision and a note; each clip is judged on its own.
- Word key, added 2026-11-26 at Nima's request after 24 clips were labeled. Of the 200 clips, 38 have a training instruction and 162 a reworded one from `plans/paraphrase_main.jsonl`. 83 of the 162 are pragmatic rewordings (questions, hints, need statements, permission requests, embedded commands), 15 of them hints. Many rename the objects: vessel or basin for the bowl, sideboard or locker for the cabinet, stand or holder for the rack, spread for the cream cheese, hot plate for the stove. The page now lists these words and a few traps at the top, and shows a gloss of the unusual words under each instruction. The glosses come from fixed word rules plus one sentence-level exception, and were checked against the task of every sentence: 103 of the 162 get a gloss, none names an object outside the sentence's task, and the other 59 use the training names. One sentence names no goal at all ("Are we leaving the bowl out?", task 5, put the bowl on top of the cabinet), so its task is written in the list. The page still shows nothing from `key.csv`.
- Note for the analysis: some pragmatic rewordings do not name the goal, so a failure on them is not clearly a grounding error. Count these before reading RQ1 as wrong task identification.

## 2026-11-27, CARC Discovery, step 3 item 3 (pi0.5 canonical) and gate 3

Job 14947667 (`scripts/carc/run_eval.sbatch`, `canonical`, `--array=0-7`, run folder `pi05`, policy `openpi` with `pi05_libero`). All 8 shards ran on Tesla V100-PCIE-32GB (nodes d14-17, d14-18, d13-06, d11-02), 2026-11-27 01:56 to 03:41 PST, 37 to 41 min each, about 5.2 GPU-hours in total. The records give commit `e91a69b` with a dirty tree; the only changes were `docs/LOG.md` and the untracked `audit/`, so the code was that of `e91a69b`. All shards completed with exit code 0 and end with `finished`, with no Traceback or Error lines. 500 planned, 500 done, 0 left.

`label_runs.py --run $VLADIAG_STORE/runs/pi05/canonical --out results/pi05`: 500 episodes, 0 with a success or env_done mismatch flag. Success 488/500 = 97.6% (Wilson 95.9% to 98.6%). Labels of the 12 failures: A 1, B 3, C 8, D 0, U 0.

Gate 3: passed. 97.6% equals the LIBERO-Para figure and is 0.4 points below the 98.0% of openpi. Most failures are C. The repeated episode differed in the smoke test (14871010), as expected because the server samples flow noise, so pi0.5 episodes cannot be reproduced exactly.

## 2026-11-27, CARC Discovery, step 4 items 3 and 4 (labels and audit score)

Nima labeled all 200 clips on the private page, finishing on 2026-11-27 before 04:10 PST. The first 24 were labeled before the word key was added. The labels were read from the page database (200 documents, each yes, no or unsure) and written into `audit/oft_goal/sheet.csv` in the sheet's order: 100 yes, 100 no, 0 unsure, 2 with a note. `key.csv` was read only by `audit.py score`.

`python scripts/audit.py score --dir audit/oft_goal` (writes `audit/oft_goal/audit_report.json`): 0 checker errors in all four strata.

| Stratum | Episodes | Labeled | Human yes | Checker errors | Wilson 95% upper bound |
|---|---|---|---|---|---|
| checker success, task 1 | 100 | 30 | 30 | 0 | 11.4% |
| checker success, other tasks | 1,213 | 70 | 70 | 0 | 5.2% |
| checker failure, task 1 | 79 | 30 | 0 | 0 | 11.4% |
| checker failure, other tasks | 396 | 70 | 0 | 0 | 5.2% |

Reweighted precision 1.0 and recall 1.0. The stratified bootstrap gives [1.0, 1.0] for both, because a sample without errors only resamples to samples without errors. This interval says nothing about the error rate; the per-stratum Wilson bounds do. At 95%, the checker error rate is below about 5% on tasks other than 1 and below about 11% on task 1, whose `In` goal has no contact term.

Notes on the sheet: clip_0005 (task 1, yes), the bowl leans against the drawer wall but sits inside it. clip_0185 (no), Nima noted that with this wording the arm often tries to turn on the stove.

Still to do for step 4: relabel 50 clips on December 5 and run `audit.py agree`. The audit covers OpenVLA-OFT episodes only.

## 2026-11-27, CARC Discovery, step 5 tables 3 and 5 for OpenVLA-OFT

From `results/oft_goal/labels.csv` with `vladiag.analysis.cross_tab` and `vladiag.stats.wilson`, run inline (no new code in the repository). Counts are unweighted.

Table 3, the 1,288 paraphrase episodes by LIBERO-Para axis:

| Axis | Episodes | Success (Wilson) | Failures | A | B | C | D | U |
|---|---|---|---|---|---|---|---|---|
| action only (`act`) | 298 | 93.3% (89.9 to 95.6) | 20 | 6 | 2 | 5 | 7 | 0 |
| object only (`obj`) | 90 | 74.4% (64.6 to 82.3) | 23 | 13 | 3 | 7 | 0 | 0 |
| both (`comp`) | 900 | 54.9% (51.6 to 58.1) | 406 | 245 (60%) | 60 (15%) | 76 (19%) | 23 (6%) | 2 |

By the change to the object words: unchanged (the action-only episodes) 93.3%, words added or deleted 90.0% (86.3 to 92.8), contextual synonyms 42.1% (36.9 to 47.5), habitual synonyms 37.9% (32.8 to 43.2). Failures after an object synonym are mostly A (118 of 191 and 132 of 205). By the change to the action words: lexical 68.3% (63.4 to 72.9), pragmatic 62.8% (58.9 to 66.6), structural 62.6% (56.3 to 68.5), unchanged (object-only episodes) 74.4%. Structural failures have the most D (28 of 89).

Table 5, the 1,288 canonicalized episodes by whether the lookup returned the right training instruction (plan note `correct`):

| Lookup | Episodes | Success (Wilson) | Failures | A | B | C | D | U |
|---|---|---|---|---|---|---|---|---|
| right | 1,103 | 1,054 = 95.6% (94.2 to 96.6) | 49 | 4 | 14 | 26 | 5 | 0 |
| wrong | 185 | 1 = 0.5% (0.1 to 3.0) | 184 | 172 | 3 | 2 | 7 | 0 |

172 of the 184 wrong-lookup failures completed the retrieved task: 170 completed only that task, and 2 put the bowl on the stove and also turned the stove on. (Corrected on 2026-11-27; the first version said 170, because it counted only failures whose other goals were exactly the retrieved task.) With the right lookup, success is at the canonical level (94.8%), so almost all of the gap between canonicalized (81.9%) and canonical comes from wrong lookups, where the robot carries out the task it was given.

## 2026-11-27, CARC Discovery, step 3 item 3 (the other six pi0.5 plans)

Jobs 14948704 (`case`, `--array=0-7`), 14948705 (`paraphrase_main`, `--array=0-15`), 14948706 (`canonicalized_main`, `--array=0-15`), 14948707 (`empty`, `--array=0-15`), 14948708 (`nonce`, `--array=0-15`) and 14948709 (`counterfactual`, `--array=0-7`). Run folder `pi05`, policy `openpi` with `pi05_libero`, commit `e91a69b` (`src/`, `scripts/` and `plans/` unchanged since). Nima approved these runs, the controls included, on 2026-11-26. Submitted 2026-11-26 18:21 PST. All 80 shards ran on Tesla V100-PCIE-32GB (nodes d11-02, d11-04, d13-03, d13-04, d13-06 to d13-08, d14-15, d14-17, d14-18), 2026-11-27 03:13 to 08:44 PST, 37 to 70 min per shard, 64.81 GPU-hours (70.02 with canonical, against the estimate of about 72).

- All 80 shards COMPLETED, every log ends with `finished`, no errors. `read_plan` against `done_ids` finds 0 left in all seven plans of the run folder (5,076 records, none outside the plans).
- `scripts/label_runs.py --run $VLADIAG_STORE/runs/pi05 --out results/pi05` (161 s): 5,076 episodes, 0 with a `success_label_mismatch` or `env_done_mismatch` flag. Other flags: `tied_first_contact` 7, `wrong_drawer` 6.
- Success: paraphrase 941 of 1,288, 73.1% (Wilson 70.6 to 75.4), weighted 72.8% (70.5 to 75.0), against the published 71.4%. Canonicalized 1,069 of 1,288, 83.0% (80.8 to 84.9), weighted 82.8% (80.9 to 84.7). Case 485 of 500, 97.0% (95.1 to 98.2). Counterfactual 487 of 500, 97.4% (95.6 to 98.5). Canonical 488 of 500, 97.6%, as before.
- Paired on the same initial-state keys (exact McNemar): canonical 97.5% over the pairs against paraphrase 73.1% (333 pairs where only canonical succeeds, on 245 keys, and 18 where only the paraphrase does, on 10 keys, p = 3e-76; corrected on 2026-11-28, the first version called these pairs keys). Canonicalized 83.0% against paraphrase 73.1% (230 against 102, p = 1.7e-12). Canonical 97.5% against canonicalized 83.0% (210 against 23, p = 5.8e-39). Canonical 97.6% against case 97.0% (10 against 7, p = 0.63).
- Failure labels. Paraphrase: A 287 (83%), B 34 (10%), C 26 (7%), D 0, U 0. Canonicalized: A 178 (81%), B 23 (11%), C 18 (8%), D 0, U 0. Case: A 2, B 4, C 9, D 0, U 0. Counterfactual: A 0, B 6, C 7, D 0, U 0.
- Prompts without a task. Empty: G 464 (93%), T 36 (7%), D 0. Nonce: G 434 (87%), T 66 (13%), D 0. Goals completed in the G episodes: empty, goal 3 alone (bowl on the plate) 363, goal 4 alone 29, goal 1 alone 20, goal 9 alone 17; nonce, goal 3 alone 127, goal 9 alone 81, goal 4 alone 70, goals 3 and 6 35.
- Other goals in the A failures. Paraphrase: goal 4 alone (bowl on the stove) 74, goal 3 alone 66, goal 5 40, goal 8 33, goal 9 alone 27, goals 4 and 9 together 14. Canonicalized: goal 8 (74), goal 2 (45), goal 5 (28), goal 9 (13).
- Trajectory classes (`scripts/traj_labels.py`, reference paths from the successful canonical episodes, 10 s): of 347 failed paraphrase episodes, 1 is Near-GT (C 1), 79 Cross-NearGT (A 77, B 2) and 267 Far-GT (A 210, B 32, C 25). Envelope thresholds per task 0.0320 to 0.0726. Written to `results/pi05/traj_labels.csv` and `traj_vs_state.json`.
- Step 3: done (target November 30). All seven plans complete, labels and tables written, no mismatch flags.

## 2026-11-27, CARC Discovery, step 5 tables 3 and 5 for pi0.5

From `results/pi05/labels.csv` with `vladiag.analysis.read_rows` and `vladiag.stats.wilson`, run inline (no new code in the repository). Counts are unweighted. The same script, run on `results/oft_goal/labels.csv`, gives the OpenVLA-OFT tables above.

Table 3, the 1,288 paraphrase episodes by LIBERO-Para axis:

| Axis | Episodes | Success (Wilson) | Failures | A | B | C | D | U |
|---|---|---|---|---|---|---|---|---|
| action only (`act`) | 298 | 93.6% (90.3 to 95.9) | 19 | 15 | 1 | 3 | 0 | 0 |
| object only (`obj`) | 90 | 78.9% (69.4 to 86.0) | 19 | 11 | 4 | 4 | 0 | 0 |
| both (`comp`) | 900 | 65.7% (62.5 to 68.7) | 309 | 261 (84%) | 29 (9%) | 19 (6%) | 0 | 0 |

By the change to the object words: unchanged (the action-only episodes) 93.6%, words added or deleted 89.4% (85.6 to 92.3), contextual synonyms 52.7% (47.3 to 58.1), habitual synonyms 58.5% (53.1 to 63.7). Failures after an object synonym are mostly A (130 of 156 and 121 of 137). By the change to the action words: lexical 79.4% (75.0 to 83.3), pragmatic 68.2% (64.3 to 71.8), structural 73.5% (67.6 to 78.7), unchanged (object-only episodes) 78.9%. No paraphrase failure is D.

Table 5, the 1,288 canonicalized episodes by whether the lookup returned the right training instruction (plan note `correct`):

| Lookup | Episodes | Success (Wilson) | Failures | A | B | C | D | U |
|---|---|---|---|---|---|---|---|---|
| right | 1,103 | 1,069 = 96.9% (95.7 to 97.8) | 34 | 1 | 16 | 17 | 0 | 0 |
| wrong | 185 | 0 = 0.0% (0.0 to 2.0) | 185 | 177 | 7 | 1 | 0 | 0 |

All 177 A failures with a wrong lookup completed the retrieved task and no other goal. With the right lookup, success is at the canonical level (97.6%).

## 2026-11-27, CARC Discovery, step 5 item 7 (example videos)

Jobs 14977779 (`oft_goal`, 8 episodes) and 14977780 (`pi05`, 6 episodes), `scripts/carc/render_clips.sbatch` with `--episodes` and `--last-steps 301`, so each clip shows the whole episode. Commit `e91a69b`, Tesla P100-PCIE-16GB (nodes e21-01 and e21-04), started 2026-11-27 14:27 PST, 52 s and 42 s, both COMPLETED. The clips are not in git.

The episodes are two paraphrase failures per label and model, drawn at random with seed 645 from the failures that are not in the audit sample, so that the December 5 relabel stays blind. pi0.5 has no D failure, so it has 6 clips. All 14 episodes ran the full 300 steps.

| Model | Label | Task | Instruction | Logged behavior |
|---|---|---|---|---|
| OpenVLA-OFT | A | 3 | May I have the vessel put on the platter? | goals 4 and 9 (bowl on the stove, stove on) |
| OpenVLA-OFT | A | 7 | Pick up the wine container and then put it on the shelf | goal 0 (middle drawer open), first contact the cabinet |
| OpenVLA-OFT | B | 2 | Is there room for the platter at the front of the cooker? | first contact the bowl |
| OpenVLA-OFT | B | 8 | quickly put the wine container on top of the locker | first contact the rack |
| OpenVLA-OFT | C | 1 | Could you open the top compartment and put the container inside? | first contact the cabinet |
| OpenVLA-OFT | C | 5 | The top of the storage unit is where the bowl goes | first contact the bowl |
| OpenVLA-OFT | D | 2 | Go to the dinner plate. Push it to the front of the cooking stove | motion without contact |
| OpenVLA-OFT | D | 8 | First, get the drink bottle. Then, put it on top of the cabinet | motion without contact |
| pi0.5 | A | 2 | Can the platter be situated at the front of the range? | goal 3 (bowl on the plate) |
| pi0.5 | A | 4 | put the bowl on the hotplate | goal 3 (bowl on the plate) |
| pi0.5 | B | 2 | To move the platter to the front of the cooking surface, push it | first contact the cabinet |
| pi0.5 | B | 8 | May I get the cooking wine bottle placed on top of the display cabinet? | first contact the rack |
| pi0.5 | C | 1 | In order to put the vessel inside, open the top receptacle | first contact the cabinet |
| pi0.5 | C | 1 | Could I have the top cabinet drawer opened and the serving bowl put inside? | first contact the cabinet |

## 2026-11-27, step 4, extra label check with three multimodal models (post hoc)

This check is not in the protocol and was added after the first labeling pass, so it is exploratory. Nima gave each model one PDF with the 200 audit clips, 5 per page. Each row shows the clip id, the training instruction of the clip's task (not the reworded instruction) and 4 frames, at 0 s, 2 s, 4 s and the end. One prompt in a new chat (one shot) asked for yes, no or unsure for each clip, with a confidence, under rules close to the human labeling guide. The models saw no checker outcome and no human label. Models, as named in their apps: ChatGPT 6.1 Astra, Gemini 4 Neon and Claude Opus 5.5.

- All three labeled all 200 clips: 101 yes, 99 no and 0 unsure each. They gave the same label to every clip.
- Against the checker, and so against Nima, who matches the checker on all 200, each model agrees on 199 of 200 clips. All three call clip_0012 (task 0, open the middle drawer, checker failure) yes, with the reason that the middle drawer is open. The episode record shows that the bottom drawer opened, not the middle one (label B, flag `wrong_drawer:open_bottom_drawer`). So this is a model error, and the checker and Nima are right.
- Confidence: ChatGPT high 196 and medium 4, Gemini high 200, Claude high 94, medium 98 and low 8.
- Limits: still frames instead of video, the training instruction instead of the reworded one, and three raters that can share the same error (all three made the same one). This does not replace a second human rater.
- The same three models also read a summary of the logged results and listed possible problems. The checks that followed from this are marked exploratory where they are logged.

## 2026-11-28, CARC Discovery, check of the analysis against the protocol

`taxonomy.py`, `analysis.py`, `stats.py` and `audit.py` were read against `docs/PROTOCOL.md`, and the results were recomputed from the stored records and the plans. No jobs. One error and one gap were found and fixed, and three slips in this log were corrected. The other findings change no number.

1. Weights of the reused pilot records (error, fixed).

- `run_eval.py` skips episodes that already have a record, so the 430 `paraphrase_pilot` records of OpenVLA-OFT stayed in its `paraphrase_main` run, as planned. But `label_runs.py` took each weight from the record, so these 430 kept the pilot weight (stratum size over one draw). For 429 of them this is three times the main-plan weight. The 430th is the one stratum with a single paraphrase. The weights of the OpenVLA-OFT paraphrase condition summed to 6,819.3 instead of 4,092.
- Fix: `label_runs.py` now takes the weights from the plan whose episodes make up each condition (new `analysis.plan_weights`, option `--plans`, default `plans/`) and prints for each condition which plan it used and how many record weights it replaced. A condition that matches no plan keeps its record weights. New unit test in `tests/test_analysis.py`.
- Effect: OpenVLA-OFT paraphrase weighted 64.6% (62.1 to 67.1), not 63.8% (60.9 to 66.7). The reused pilot episodes succeeded less often (271 of 430, against 568 of the 858 new ones), so they pulled the estimate down. Corrected in the step 2 entry and in the gate 1 line. Unchanged: OpenVLA-OFT canonicalized (all 1,288 ran new), the step 1 pilot and replication numbers (each was labeled alone), all pi0.5 numbers (no reused records) and every unweighted number.

2. Bootstrap over keys and Holm correction (gap, added).

- Section 9 of the protocol asks for a bootstrap over initial-state keys when one canonical episode pairs with several paraphrase episodes, and for Holm correction when one table has several tests. Section 3 asks for intervals on the paired comparisons of pi0.5. No code computed them.
- `analysis.paired_success` now also returns the number of keys and a 95% interval of the success difference from resampling keys, with all their pairs, within each task (2,000 resamples, seed 0). `label_runs.py` adds Holm-adjusted p-values over the comparisons of each run to `paired.json`. New unit test in `tests/test_analysis.py`.

| Model | Comparison | Pairs | Keys | Only first / only second | Difference (points) | Key bootstrap 95% | Exact p | Holm p |
|---|---|---|---|---|---|---|---|---|
| OpenVLA-OFT | canonical vs paraphrase | 1,288 | 497 | 408 / 27 | 29.6 | 26.7 to 32.5 | 1.7e-88 | 8.4e-88 |
| OpenVLA-OFT | canonical vs canonicalized | 1,288 | 497 | 173 / 8 | 12.8 | 11.1 to 14.7 | 1.7e-41 | 6.7e-41 |
| OpenVLA-OFT | canonicalized vs paraphrase | 1,288 | 497 | 312 / 96 | 16.8 | 13.8 to 19.7 | 9.6e-28 | 1.9e-27 |
| OpenVLA-OFT | canonical vs BDDL wording | 250 | 250 | 67 / 10 | 22.8 | 17.6 to 28.0 | 1.7e-11 | 1.7e-11 |
| OpenVLA-OFT | canonical vs replication pilot | 430 | 10 | 136 / 9 | 29.5 | none (one key per task) | 2.9e-30 | 8.7e-30 |
| pi0.5 | canonical vs paraphrase | 1,288 | 497 | 333 / 18 | 24.5 | 21.8 to 27.2 | 3e-76 | 1.2e-75 |
| pi0.5 | canonical vs canonicalized | 1,288 | 497 | 210 / 23 | 14.5 | 12.4 to 16.7 | 5.8e-39 | 1.7e-38 |
| pi0.5 | canonicalized vs paraphrase | 1,288 | 497 | 230 / 102 | 9.9 | 7.4 to 12.5 | 1.7e-12 | 3.4e-12 |
| pi0.5 | canonical vs case | 500 | 500 | 10 / 7 | 0.6 | -1.0 to 2.2 | 0.63 | 0.63 |

- The canonical rates in the paired lines are over the pairs: 94.7% and 97.5%, against 94.8% and 97.6% over the 500 canonical episodes.
- The replication pilot pairs 430 episodes with only 10 canonical episodes, one per task, so there is no key interval and the pair p-value overstates the evidence. At the key level canonical is better on 9 of the 10 keys and worse on 1 (exact sign test p = 0.021, exploratory).

3. Wording (fixed). In the paired lines of the step 2 entry and of the pi0.5 entry, "keys" meant pairs. The pi0.5 jobs of 2026-11-26 were submitted at 18:21 PST (`sacct` Submit 18:20:53), not 18:30.

4. Label code against the protocol text (no label changes). Four details of `taxonomy.py` are not written in section 6 of the protocol:

- A reference goal that holds at row 0 gives S. This follows LIBERO's rule in section 2, but section 6 says that a goal that holds at row 0 is ignored.
- A wrong drawer gives B only if the instructed drawer never opens (`taxonomy.py:202`, as `tests/test_taxonomy.py` expects).
- A wrong drawer counts only if it stays open 5 steps in a row or is open at the last step.
- A tie for the first sustained contact is always U, before B and C.
- None of them changes a label in either run. No record has a goal true at row 0 (no `goal<j>_true_at_start` flag). None of the cabinet-task failures that are not A or wrong-drawer B (146 for OpenVLA-OFT, 41 for pi0.5) has a drawer open at row 0 or a wrong drawer open at any step. The 3 U episodes (OpenVLA-OFT, task 2) are ties between the instructed plate and the bowl.
- Also for the report: a first sustained contact with the destination (the plate in "put the bowl on the plate") is B by the rule order. This is 10 of the 65 B paraphrase failures of OpenVLA-OFT and 6 of the 34 of pi0.5.

5. Audit, for the report (no change).

- 5.2% and 11.4% are the upper ends of two-sided 95% Wilson intervals. One-sided 95% bounds are 3.7% and 8.3%.
- 79 of the 1,313 OpenVLA-OFT successes in `canonical` and `paraphrase` have the goal false at the last recorded step (`goal_held` false), 50 of them in task 7 and 22 in task 2. 7 of the 100 audited success clips are such episodes, and all 7 were labeled yes.
- The clips are not fully blind to the outcome. A clip shows the last 120 recorded rows, so an episode with at most 120 rows (119 policy steps) is shown from row 0, the scene before any motion, and a shorter one also holds its last frame for more than 20 frames. This holds for 36 of the 100 success clips (34 with the longer hold) and for none of the failure clips, which all start at row 181. The December 5 relabel uses the same clips.

6. Unweighted tables (no change). Label shares and tables 3 and 5 stay unweighted, as logged. With the plan weights, the failure label shares of the paraphrase condition move by at most 0.2 points. In table 3 the object-only row moves from 74.4% to 77.0% (OpenVLA-OFT) and from 78.9% to 81.0% (pi0.5), and the other two rows by at most 0.3 points.

7. Rerun with the new code: `scripts/label_runs.py --run $VLADIAG_STORE/runs/oft_goal --out results/oft_goal` (167 s) and the same for `pi05` (178 s). Every condition took its weights from its plan, and only the OpenVLA-OFT paraphrase condition changed (429 weights replaced, sum now 4,092.0). Against the files before, the labels of all 10,332 records are the same. `labels.csv` differs only in those 429 weights, `success.csv` only in the weighted OpenVLA-OFT paraphrase rate, `shares.csv` not at all, and `paired.json` keeps every old field and adds `keys`, `diff_lo`, `diff_hi` and `p_holm`. Rerunning `traj_labels.py` for OpenVLA-OFT and `audit.py sample` into a scratch folder gives the same `traj_labels.csv`, `traj_vs_state.json` and `key.csv`. Unit tests: 55 passed and 1 skipped (it needs the LIBERO task files) in both environments, and `ruff check` is clean. Not committed.

## 2026-11-28, CARC Discovery, exploratory checks 1 to 3 (post hoc)

These checks were added after the results were seen (Nima's yes, 2026-11-28), so they are exploratory. New `scripts/exploratory_checks.py`, outputs in `results/oft_goal/exploratory.json` (79 s) and `results/pi05/exploratory.json` (94 s). CPU only, read only. Weights come from the plans.

Check 1, wrong task or default. For each A failure of the paraphrase condition, the goals it completed are compared with the goals of the empty and the nonce episode on the same initial-state key, and with the task that the sentence encoder retrieved for the paraphrase. As a placebo, the same goals are compared with the empty and nonce episodes on the other 49 keys of the same task (expected count).

| | OpenVLA-OFT | pi0.5 |
|---|---|---|
| A failures | 264 | 287 |
| same goals as the empty or the nonce episode on the same key | 68 (26%) | 103 (36%) |
| expected from the other keys of the same task (placebo) | 71.1 | 75.3 |
| same goals as the empty episode, same key (placebo) | 32 (34.8) | 73 (58.0) |
| same goals as the nonce episode, same key (placebo) | 65 (63.9) | 67 (34.8) |
| the encoder retrieved the right training instruction | 188 (71%) | 195 (68%) |
| the encoder retrieved a wrong one | 76 | 92 |
| of these, the robot completed the retrieved task | 8 | 40 |

- OpenVLA-OFT: a quarter of the A failures repeat the language-free outcome of their state, but as many would match on another state of the same task. So the match reflects the model's general default (most often the bowl on the stove and the stove on, 135 of 264), not the state.
- pi0.5: the match on the same state is above the placebo (103 against 75.3), most clearly for the nonce episodes (67 against 34.8).
- In both models about 70% of the A failures come from paraphrases that the encoder maps to the right training instruction. With a wrong lookup, pi0.5 often completes the retrieved task (40 of 92), OpenVLA-OFT rarely (8 of 76).
- The empty and nonce outcome of a key is one episode, and pi0.5 is stochastic, so the per-key match is noisy.

Check 2, weighted label shares with a bootstrap over keys. Paraphrase condition, 1,288 episodes on 497 keys, weight sum 4,092. Keys are resampled within tasks with all their episodes (2,000 resamples, seed 0).

| | OpenVLA-OFT, unweighted (Wilson) | OpenVLA-OFT, weighted (key bootstrap) | pi0.5, unweighted (Wilson) | pi0.5, weighted (key bootstrap) |
|---|---|---|---|---|
| success | 65.1% (62.5 to 67.7) | 64.6% (62.0 to 67.2) | 73.1% (70.6 to 75.4) | 72.8% (70.2 to 75.1) |
| A among failures | 58.8% (54.2 to 63.3) | 58.7% (54.0 to 63.3) | 82.7% (78.4 to 86.3) | 82.5% (78.1 to 86.8) |
| B | 14.5% (11.5 to 18.0) | 14.7% (11.4 to 18.1) | 9.8% (7.1 to 13.4) | 9.9% (6.6 to 13.3) |
| C | 19.6% (16.2 to 23.5) | 19.5% (15.6 to 23.2) | 7.5% (5.2 to 10.8) | 7.6% (4.7 to 10.7) |
| D | 6.7% (4.7 to 9.4) | 6.7% (4.6 to 9.1) | 0 | 0 |
| U | 0.4% (0.1 to 1.6) | 0.5% (0.0 to 1.1) | 0 | 0 |

- Weights and clustering by key move the shares by at most 0.3 points and the interval ends by at most 0.6 points. No conclusion changes. The key bootstrap of the weighted success rate is close to the episode bootstrap of the protocol (62.1 to 67.1 and 70.5 to 75.0).

Check 3, trajectory classes of the successful paraphrase episodes, with the envelopes of `scripts/traj_labels.py`. The path ends at the success step, as the reference paths do.

| | OpenVLA-OFT | pi0.5 |
|---|---|---|
| successful paraphrase episodes | 839 | 941 |
| Near-GT | 775 (92.4%) | 906 (96.3%) |
| Far-GT | 64 (7.6%) | 35 (3.7%) |
| Cross-NearGT | 0 | 0 |
| Far-GT with the full recorded path (20 more steps) | 119 | 44 |
| tasks with the most Far-GT successes | 0 (16 of 115), 9 (16 of 108), 2 (13 of 78) | 9 (14 of 107), 4 (7 of 98), 6 (7 of 110) |
| for comparison, failed paraphrase episodes that are Far-GT | 442 of 449 | 267 of 347 |

- The rule calls most successes Near-GT, so it works as intended, but Far-GT is not a pure failure signal: 7.6% and 3.7% of the successes are Far-GT.

## 2026-11-28, CARC Discovery, step 5 slides (first version)

- Render job 15051392 (`scripts/carc/render_clips.sbatch`, run folder `pi05`, episode `canonical/t4_i49`, `--last-steps 301`), node e21-07, Tesla P100-PCIE-16GB, 36 s, commit `845a50c`. This is the training-instruction episode on the same start state as the pi0.5 paraphrase episode with "put the bowl on the hotplate". The training-instruction episode succeeds at step 100. The paraphrase episode fails with label A, the bowl on the plate (goal 3).
- Slides: PowerPoint, nine slides, built from `results/` by a script that is not in git, with python-pptx 1.0.2 in a separate environment (`$HOME/venvs/slides`). Theme fonts Aptos Display and Aptos, fade builds, wipe builds for the figure bars, both clips play on one click, speaker notes with cues. The two clips are 8 s each: the first 8 s of the pi0.5 hotplate episode, and the OpenVLA-OFT episode with "May I have the vessel put on the platter?" at double speed (bowl on the stove, then the stove on). Both are H.264, 256 by 256, 20 fps.
- The file passes the schema and package checks of the validator used. PowerPoint itself is not available on the cluster, so the builds and the video playback are still to be checked on Nima's laptop.

## 2026-11-28, CARC Discovery, step 6 setup (training on paraphrases, OpenVLA-OFT)

Nima approved step 6 on 2026-11-28: the recipe of Li et al. (arXiv 2610.19438, App. R) with a matched control, a 1.84 GB download, and about 19 GPU-hours.

- Data: `libero_goal_no_noops` from the Hugging Face dataset `openvla/modified_libero_rlds` (16 TFRecord files, 1.84 GB, 18 s), into `$VLADIAG_STORE/datasets/modified_libero_rlds`. All 16 files match the SHA-256 that the hub lists. The data hold 428 demonstrations with 52,042 steps, and their 10 instruction strings are exactly the training instructions of `src/vladiag/tasks.py`.
- Training paraphrases: `scripts/step6_pool.py` writes `results/step6/train_paraphrases.json`, the LIBERO-Para paraphrases that `paraphrase_main` and `paraphrase_ext` do not use. By id these are 2,375. LIBERO-Para repeats some sentences under different ids, and 97 of the 2,375 have the text of a test instruction, so the pool also drops every sentence whose lower-cased text appears in those plans, and repeats within a task. The pool holds 2,218 sentences, 206 to 237 per task, and none of them is a test instruction.
- Training: `scripts/finetune_oft_paraphrase.py` runs the unmodified trainer of OpenVLA-OFT (`vla-scripts/finetune.py`) and replaces the instruction of each training sample by a random paraphrase of the same task with probability p (1 for augmentation, 0 for the matched control, seed 645). `scripts/carc/finetune_oft.sbatch` continues from the released checkpoint (resume from step 50,000 with its action head and proprio projector) with LoRA rank 32, learning rate 1e-4, 2,000 steps, micro-batch 2 and 4 accumulation steps, as Li et al. did. Each arm trains on its own copy of the checkpoint, because the trainer rewrites `config.json` there.
- Evaluation will run on V100 like all other OpenVLA-OFT episodes. `scripts/carc/run_eval.sbatch` now takes extra policy arguments from `VD_POLICY_ARGS` (for the local checkpoint), and the adapter no longer rewrites the files of a local checkpoint in every shard, since parallel shards could read a half-written `config.json`. New unit tests in `tests/test_step6.py`; 57 passed and 1 skipped in both environments.
- Smoke test, job 15054906 (submitted 05:53, ran 06:37 to 06:39 PST), node d13-08, Tesla V100-PCIE-32GB, commit `845a50c` with the step 6 files uncommitted: the model and the 428 demonstrations loaded and the swap worked (for example "put the bowl on the plate" became "Could I have the bowl put on the plate?"), then the first forward pass stopped with "Current CUDA Device does not support bfloat16". The trainer runs in bfloat16 autocast, so training moves to the A40 fallback. Running it in float16 would change the recipe.
- Jobs 15059845 (augmentation, p = 1) and 15059846 (control, p = 0) submitted on A40 at 06:44 PST (sacct), 5 h limit each.
- Move to L40S (Nima's yes to this fallback on 2026-11-28). At 20:05 PST both A40 jobs were still pending (reason Priority, no start estimate). Their priority was 4,565, with 129 pending single-A40 jobs above it against 17 pending single-L40S jobs. Both were cancelled at 20:20:59 (sacct) and resubmitted on L40S at 20:21:01: 15080565 (augmentation, p = 1) and 15080566 (control, p = 0), `--gpus-per-task=l40s:1 --time=03:30:00`, 64G, commit `23c70fe`. Both arms use the same GPU type. The installed torch (2.2.0+cu121) has sm_86 kernels, which run on the L40S (sm_89).

## 2026-11-28 (evening), CARC Discovery, optional plans, analysis fixes before new results, backup

Nima, 2026-11-28: "Do all of works and extensions and next phases". This covers the optional plans of `docs/PLAN.md`.

- Optional runs submitted at 21:00:36 PST (sacct), V100, 3 h limit, commit `16de4d1`: 15081038 (`paraphrase_ext`, OpenVLA-OFT, run folder `oft_goal`, `--array=0-3`), 15081039 (`paraphrase_ext`, pi0.5, run folder `pi05`, `--array=0-7`) and 15081040 (`bddl_wording`, pi0.5, run folder `pi05`, `--array=0-3`). Estimate from the shard times above: about 4, 7 and 3 GPU-hours. The only change to evaluation code since the base runs is the local-checkpoint branch of the OpenVLA-OFT adapter, which a hub checkpoint never enters.
- Analysis fix, made before any extension record existed: the `paraphrase_ext` plan stores the condition name `paraphrase`, like `paraphrase_main`. In the same run folder its episodes would have joined the main condition, which then matches no plan, so the records' own weights would have come back (the error fixed on 2026-11-28 morning). `scripts/label_runs.py` now reports the episodes of `paraphrase_ext` as condition `paraphrase_ext` (`analysis.split_condition`, unit test added). The two plans share no episode id. Relabeling `oft_goal` and `pi05` with the new code gives files identical to the committed `labels.csv`, `success.csv`, `shares.csv` and `paired.json`.
- Step 6 analysis fixed before any step 6 episode ran: new `scripts/step6_compare.py` pairs each arm's episodes with the same episodes of the other arm and of the released checkpoint (initial-state key and paraphrase id). Per condition (paraphrase pilot, training instruction): augmentation against control and each arm against the released checkpoint, exact McNemar, Holm over all comparisons, key bootstrap of the difference, weighted rates, failure labels, and a transition table from the released checkpoint's label to each arm's label. Unit test added (59 passed, 1 skipped in both environments).
- Backup: the store is on scratch, which has no backup. `$HOME/vladiag_backup/runs_2026-11-28.tar` (1,050,357,760 bytes) holds `runs/oft_goal`, `runs/oft_goal_a40`, `runs/pi05` (10,832 episode records, 148 JSON files) and `clips/`.
- pi0.5 audit, prepared: `scripts/audit.py sample --labels results/pi05/labels.csv --out audit/pi05` with the fixed design (100 successes, 100 failures, task 1 at 30%, seed 645, training-instruction and paraphrase conditions). Render job 15081152 submitted at 21:14:41 PST. Labeling waits for Nima's choice.

## 2026-11-29 (night), CARC Discovery, extensions after Nima's yes, step 6 evaluations queued

Nima, 2026-11-29: "yes to all, commit and push". This is a yes to the commit and push, to the label page for the pi0.5 audit, and to two runs that take the new compute of 2026-11-28 and 2026-11-29 above 20 GPU-hours: both step 6 arms on `paraphrase_ext`, and the pi0.5 replication pilot.

- Submitted at 02:44:04 PST, V100, 3 h limit, account check 1 for all seven, from commit `16de4d1` with the analysis changes below not yet committed (no evaluation code changed; the jobs record the commit at their start): 15084820 (`replication_pilot`, pi0.5, run folder `pi05`, `--array=0-7`), 15084821, 15084822 and 15084823 (`paraphrase_pilot`, `canonical`, `paraphrase_ext` for the augmentation arm, run folder `oft_aug`, `--array=0-3` each, `VD_POLICY_ARGS="checkpoint=$VLADIAG_STORE/step6/runs/oft_aug--52000_chkpt"`, `--dependency=afterok:15080565 --kill-on-invalid-dep=yes`), and 15084824, 15084825 and 15084826 (the same for the control arm, run folder `oft_ctrl`, after 15080566).
- Why dependencies: the queue is full and the working session ends before training can start. With `afterok` the evaluations start only if the training job ends with exit code 0, and SLURM cancels them if it fails. The checkpoint checks (instruction swaps in the log, "Saved merged model", the auto map, `dataset_statistics.json` against the released one) are done when the results are read. If one fails, the step 6 episodes are not used.
- Estimate from the V100 shard times logged for step 1 (pilot shards 0.95 to 1.00 h for 107 or 108 episodes, canonical shards 0.81 to 0.86 h for 125): about 3.8 to 4.0 h for the pilot, 3.2 to 3.4 h for the canonical plan and about 4 h for `paraphrase_ext` per arm, so about 22 GPU-hours for both arms. pi0.5 used 70.02 GPU-hours for 5,076 records, about 50 s per episode, so the 430 replication episodes take about 6 GPU-hours.
- `scripts/step6_compare.py`, changed before any step 6 episode ran: (1) condition `paraphrase_ext` with the same three comparisons (augmentation against control, each arm against the released checkpoint) in the same Holm family, and its own transition table; (2) every model's episodes now carry the weights of the plans the arms ran. Without (2), the released checkpoint's pilot episodes would have kept their `paraphrase_main` weights from `results/oft_goal/labels.csv`, so its weighted rate in the step 6 table would have used other weights than the arms. (3) The episode count per condition comes from the rows, not from the id prefix, because both paraphrase plans store ids that start with `paraphrase/`. `scripts/make_tables.py`: two columns and three comparison rows for `paraphrase_ext`, both written only when those results exist. New unit test: 61 passed, 1 skipped in both environments.
- pi0.5 audit clips: render job 15081152 completed in 00:05:21 on d23-14 (sacct, Tesla P100-PCIE-16GB), 200 clips of 140 frames in `audit/pi05/clips`. `audit/pi05/sheet.csv` goes into the repository now. `key.csv` stays out until the pi0.5 labels are scored, as for OpenVLA-OFT.

## 2026-11-30, CARC Discovery, step 6 results and the optional runs labeled

All jobs of 2026-11-28 and 2026-11-29 ended with state COMPLETED and exit code 0 (sacct). Every evaluation shard log starts with commit `184ec2f` and a Tesla V100-PCIE-32GB and has 0 lines with "Traceback" or "Error:". The run records say `184ec2f+dirty` because `run_eval.py` marks any output of `git status --porcelain`, and the only such output was the untracked `audit/pi05/key.csv`.

- Step 6 training, NVIDIA L40S (46,068 MiB), commit `184ec2f`: 15080565 (augmentation, p = 1) ran 2026-11-29 21:55:17 to 23:01:37 on b18-17, 15080566 (control, p = 0) ran 2026-11-30 01:46:31 to 03:13:53 on c04-02, together 2.57 GPU-hours. Checks: "instruction swaps: {'swapped': 16002}" and "{'kept': 16002}", "Max step 52000 reached!", "Saved merged model for Step 52000" in both logs, the action head and proprio projector of step 50,000 loaded from the teacher copies, `config.json` has the auto map (`AutoConfig`, `AutoModelForVision2Seq`), and `dataset_statistics.json` has the same 15 entries under `libero_goal_no_noops` as the released copy, with a largest absolute difference of 1.3e-05. The control arm ran at 2.63 s per step. All checks pass, so both arms are used.
- Step 6 evaluations, V100: 15084821 to 15084823 (augmentation) ran 2026-11-29 23:02 to 2026-11-30 01:28, 15084824 to 15084826 (control) ran 03:13 to 05:07, 21.55 GPU-hours. The logs show the model classes loaded from `oft_aug--52000_chkpt` and `oft_ctrl--52000_chkpt`.
- Optional runs, V100: 15081038 (`paraphrase_ext`, OpenVLA-OFT) 4.07 GPU-hours, 15081039 (`paraphrase_ext`, pi0.5) 5.88, 15081040 (`bddl_wording`, pi0.5) 3.10, 15084820 (`replication_pilot`, pi0.5) 5.81, together 18.86 GPU-hours.
- `scripts/label_runs.py` (analysis environment): `oft_goal` 5,685 episodes (353 s), `pi05` 6,185 (373 s), `oft_aug` and `oft_ctrl` 1,359 each (89 s and 86 s), 0 episodes with a `success_label_mismatch` or `env_done_mismatch` flag in all four. In every folder the 429 `paraphrase_ext` records came out as their own condition with the weights of their plan. Against the committed files of `oft_goal` and `pi05`, every changed line is an addition, apart from five Holm-adjusted p-values in `paired.json` that grew because each run's Holm family now holds more comparisons.
- New base results (success, weighted with the bootstrap interval, failure labels). OpenVLA-OFT `paraphrase_ext`: 271/429 = 63.2%, weighted 62.9% (58.5 to 67.3), A 88 (56%), B 26, C 34, D 10. pi0.5 `paraphrase_ext`: 320/429 = 74.6%, weighted 74.6% (70.5 to 78.4), A 94 (86%), B 9, C 6, D 0. pi0.5 `bddl_wording`: 217/250 = 86.8%, A 20, B 10, C 3 (OpenVLA-OFT: 171/250 = 68.4%). pi0.5 `replication`: 305/430 = 70.9%, weighted 70.6% (66.3 to 74.5, LIBERO-Para reports 71.4%), A 109 (87%), B 5, C 11, D 0. Paired against the training instruction: OpenVLA-OFT `paraphrase_ext` 31.0 points (key bootstrap 26.8 to 35.7), pi0.5 `paraphrase_ext` 22.6 (18.4 to 27.0), pi0.5 `bddl_wording` 8.8 (4.8 to 12.8), pi0.5 replication 29.1 (one key per task, no interval).
- Step 6 comparison, `scripts/step6_compare.py` into `results/step6/compare.json` (pairs: 430 pilot, 429 `paraphrase_ext`, 500 training-instruction episodes, all weights from the plans the arms ran).

| Model | Training instr. | Pilot | Pilot weighted | Pilot failures A / B / C / D / U | `paraphrase_ext` | weighted |
|---|---|---|---|---|---|---|
| Released checkpoint | 474/500 = 94.8% | 271/430 = 63.0% | 62.5% (58.2 to 66.9) | 96 / 24 / 29 / 9 / 1 | 271/429 = 63.2% | 62.9% |
| Control (training instructions) | 486/500 = 97.2% | 273/430 = 63.5% | 63.1% (58.9 to 67.6) | 93 / 24 / 27 / 10 / 3 | 261/429 = 60.8% | 60.4% |
| Augmentation (paraphrases) | 480/500 = 96.0% | 370/430 = 86.0% | 85.9% (82.4 to 88.9) | 17 / 16 / 27 / 0 / 0 | 362/429 = 84.4% | 84.1% |

- Paired differences (key bootstrap, exact McNemar, Holm over the nine comparisons). Pilot: augmentation against control 22.6 points (17.9 to 27.0), only augmentation 111, only control 14, Holm p 5.9e-19; augmentation against released 23.0 (18.4 to 27.4), Holm 2.1e-18; control against released 0.5 (-1.9 to 3.0), Holm 0.86. `paraphrase_ext`: augmentation against control 23.5 (19.1 to 28.2), Holm 2.8e-18; augmentation against released 21.2 (16.8 to 25.9), Holm 3.7e-15; control against released -2.3 (-5.6 to 0.7), Holm 0.74. Training instruction: augmentation against control -1.2 (-3.0 to 0.6), Holm 0.79; augmentation against released 1.2 (-1.0 to 3.4), Holm 0.79; control against released 2.4 (0.4 to 4.6), exact p 0.043, Holm 0.21.
- Transitions on the pilot, label under the released checkpoint to label under augmentation: of 96 A, 73 succeed, 12 stay A, 9 become C, 2 become B; of 24 B, 20 succeed; of 29 C, 22 succeed and 5 stay C; of 9 D, 8 become B and 1 C; of 271 successes, 254 stay successes and 11 become C. Under the control, 77 of the 96 A stay A and 5 succeed. `paraphrase_ext` shows the same pattern (of 88 A under the released checkpoint, 66 succeed under augmentation and 70 stay A under the control).
- `scripts/make_tables.py`: `step6.tex` and `step6_paired.tex` written; in `success.tex`, `labels.tex` and `paired.tex` the new conditions filled their rows and the five Holm values moved as above.
- Backup: `$HOME/vladiag_backup/runs_2026-11-30.tar` (1,420,410,880 bytes, 196 JSON files) holds `runs/` and `clips/` of the store, now with `oft_aug`, `oft_ctrl` and the new records of `oft_goal` and `pi05`. The step 6 checkpoints (15 GB each, `du`) stay on scratch only; they can be retrained from the recipe and the logged commands.

## 2026-11-30 (evening), CARC Discovery, task-file wording for both step 6 arms, relabel page

Nima, 2026-11-30: "commit, push, do extra run, add everything it fits in 4:30 presentation in slides. Also give me the 50 double labeling for making sure".

- Extra run, decided after the step 6 results were known: both arms on `plans/bddl_wording.jsonl` (250 episodes, the wording inside five LIBERO task files), a rewording from another source than the training pool. Submitted at 16:27:27 PST, V100, 3 h limit, `--array=0-3`, from commit `184ec2f`, account check 1: 15148109 (augmentation, run folder `oft_aug`) and 15148110 (control, `oft_ctrl`), each with `VD_POLICY_ARGS="checkpoint=$VLADIAG_STORE/step6/runs/oft_<arm>--52000_chkpt"`. Estimate about 5 GPU-hours for both.
- `scripts/step6_compare.py`: condition `bddl_wording` with the same three comparisons as a separate Holm family (`paired_added`), so the comparisons fixed before any step 6 episode keep their Holm values; it also gets a transition table. `scripts/make_tables.py`: a task-file wording column and three rows under their own heading, written only when those results exist. New unit test (the fixed family is identical with and without the added rows). 62 passed, 1 skipped in both environments. The rerun of `step6_compare.py` gives the same nine comparisons as above.
- Relabel of 50 OpenVLA-OFT audit clips (step 4 item 5), set up early at Nima's request: `random.Random(645).sample(sorted(clip ids), 50)` over the 200 clips of `audit/oft_goal/sheet.csv`, kept in that random order, written with empty labels to `audit/oft_goal/sheet_relabel.csv`. The labeling page is a new page with only these 50 clips and an empty label store, so it shows no first-pass label. Deviations from the plan, to report with the agreement: the plan says a week later (December 5), and Nima may label as early as 3 days after the first pass. Since the first pass, Nima was told that clip_0012 (one of the 50) shows the bottom drawer opened and that only success clips start before any motion. Corrected later on 2026-11-30: this line first said that Nima had seen three model labelings of all 200 clips; Nima did not look at them. Scoring when done: `scripts/audit.py agree --first audit/oft_goal/sheet.csv --second audit/oft_goal/sheet_relabel.csv`.
- Relabel done (step 4 item 5). The 50 labels were read from the page's store (50 documents, each label yes, no or unsure, no notes) and written into `audit/oft_goal/sheet_relabel.csv` in its order: 27 yes, 23 no. `scripts/audit.py agree --first audit/oft_goal/sheet.csv --second audit/oft_goal/sheet_relabel.csv` (saved as `audit/oft_goal/agreement.json`): n 50, agreement 1.0, Cohen's kappa 1.0. Since the first pass matched the checker on all 200 clips, the second pass also matches it on all 50. Timing from the stores (last save per clip): first pass 2026-11-26 19:51 to 20:46 PST for all 200 clips (the first-pass store equals `sheet.csv` on all 200), second pass 2026-11-30 16:55 to 17:02 PST, so the gap per clip is 3.84 to 3.88 days and the second pass took about 7 minutes. Deviations from the plan, as noted above: about four days instead of a week, and Nima knew the note on clip_0012 (in the sample) and the clip-start cue. Nima did not look at the model labelings, and the faster pace comes from knowing the wording and the rubric from the first pass (Nima, 2026-11-30). The shorter gap can raise the agreement, so the report gives the four-day gap with the result.
- Task-file wording results. 15148109 (augmentation) ran 16:27:50 to 17:05:18 PST and 15148110 (control) 16:32:21 to 17:39:46 PST, Tesla V100-PCIE-32GB, 4.71 GPU-hours, 0 lines with "Traceback" or "Error:", model classes loaded from `oft_aug--52000_chkpt` and `oft_ctrl--52000_chkpt`. The augmentation shards record commit `184ec2f` and the control shards `02c2d43`, which changed no evaluation code. `label_runs.py`: `oft_aug` and `oft_ctrl` now 1,609 episodes each, 0 mismatch flags (64 s and 69 s). Task-file wording: augmentation 187/250 = 74.8% (Wilson 69.1 to 79.8), failures A 33, B 17, C 10, D 1, U 2; control 171/250 = 68.4% (62.4 to 73.8), A 37, B 22, C 19, D 1; released checkpoint 171/250 = 68.4%, A 35, B 20, C 24. `step6_compare.py`, added family (Holm over its three comparisons): augmentation against control 6.4 points (key bootstrap 2.4 to 10.8), only augmentation 28, only control 12, exact p 0.017, Holm 0.0498; augmentation against released 6.4 (2.0 to 10.8), exact p 0.02, Holm 0.0498; control against released 0.0 (-3.2 to 2.8), p 1. No Holm value of the fixed family changed. Of the 35 A episodes of the released checkpoint, 13 succeed and 17 stay A after training on paraphrases, and 27 stay A under the control. So the fix carries over only in part to a rewording from another source. Tables, report text (abstract, introduction, method, results, discussion, limits, conclusion) and the talk slides updated.

## 2026-12-01, CARC Discovery, status check and backup

- Status check at 03:49 PST: no jobs of ours queued or running, `main` equal to `origin/main` at `4b9e6e0`, working tree clean apart from `audit/pi05/key.csv` (kept out until the pi0.5 audit is scored). The report builds with `latexmk -xelatex` (module texlive/2025): 7 pages, the conclusion and the references start on page 5, the appendix tables are on pages 6 and 7, 0 overfull boxes, 0 undefined references or citations, 0 missing characters, only the four usual font-shape warnings for TU/ptm.
- Backup: `$HOME/vladiag_backup/runs_2026-12-01.tar` (1,468,672,000 bytes) holds `runs/` and `clips/` of the store, now with the 500 task-file wording episodes of `oft_aug` and `oft_ctrl` (8 new run_meta files, 204 in all). Checked: 15,805 files in the store and 15,805 in the archive, tar exit 0. The two older archives are kept. The step 6 checkpoints stay on scratch only, as before.
- Remaining work started (Nima, 2026-12-01: "just start them"; added after the step 6 results, exploratory). "Mix" arm for OpenVLA-OFT: new `scripts/step6_mix_pool.py` wrote `results/step6/train_mix.json`, the LIBERO-Para training pool plus the LIBERO-Goal rewordings of LIBERO-PRO (arXiv 2510.03827, `libero_ood/ood_language.yaml`), 25 of 30 kept, 5 dropped because they equal a sentence in `plans/` (for example "switch on the stove"), each repeated so that LIBERO-PRO is about half of every task's list. `scripts/carc/finetune_oft.sbatch` takes the pool as a 4th argument. Teacher copy `teacher_mix` from `teacher_ctrl` (15,939,268,720 bytes, action head identical). Submitted at 14:01 PST from `4b9e6e0` plus these uncommitted changes: training 15229179 (L40S, 3:30 limit), then `paraphrase_pilot` 15229180, `bddl_wording` 15229181, `canonical` 15229182 (V100, `--array=0-3`, `afterok`, run folder `oft_mix`), account check 1 for all four. Estimate about 1.1 GPU-hours of training and about 9.5 of evaluation. The pi0.5 training test is not started.
