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
