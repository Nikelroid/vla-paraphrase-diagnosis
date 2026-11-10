# Episode plans

One JSON object per line: episode id, condition, the initial-state key (`init_task`, `init_idx`), the reference task used for scoring, the exact instruction sent to the model, the LIBERO-Para paraphrase id if there is one, and a weight. `MANIFEST.json` lists the number of episodes and the checksum of every file.

These files were written once by `scripts/make_plans.py` with seed 645 from LIBERO-Para's `metrics/libero_para_metadata.csv` (repository commit 6338dd06). They are the reference for all runs. Do not regenerate them to change a sample. To add a plan, run the script again and check with `git diff plans/` that the existing files are unchanged.

| File | Episodes | Content |
|---|---|---|
| `canonical.jsonl` | 500 | 10 tasks, 50 initial states, training instruction |
| `paraphrase_pilot.jsonl` | 430 | one paraphrase per task and cell, each on its own initial state |
| `paraphrase_main.jsonl` | 1,288 | three paraphrases per task and cell (the pilot is a subset) |
| `paraphrase_ext.jsonl` | 429 | a fourth paraphrase per task and cell |
| `replication_pilot.jsonl` | 430 | the pilot paraphrases, all from initial state 0 as in LIBERO-Para's own protocol |
| `empty.jsonl` | 500 | empty instruction |
| `nonce.jsonl` | 500 | nonsense words with the word lengths of the training instruction |
| `counterfactual.jsonl` | 500 | training instruction of another task, scored against that task |
| `case.jsonl` | 500 | training instruction with a capital first letter |
| `bddl_wording.jsonl` | 250 | the wording inside the five LIBERO task files that differ from the training instruction |

`canonicalized_main.jsonl` is added in step 1 of the plan, after the retrieval file of the registered encoder exists.

The paraphrase texts are from LIBERO-Para (Kim, Kim, Kang, Kim and Jung, EMNLP 2026), released under the MIT license at https://github.com/cau-hai-lab/LIBERO-Para.
