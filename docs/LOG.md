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
