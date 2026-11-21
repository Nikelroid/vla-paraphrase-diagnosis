# Plan

Dates: presentation on Thursday December 3, 2026 (4 minutes 30 seconds, no Q&A), report due Sunday December 6. There is no graded milestone in November, so the checkpoints below are self-set. The cluster work starts on Saturday November 21, and the targets below are set to fit. They leave no spare days. If a step runs late, the priority order below decides what is dropped. Each step ends with a gate. Do not start the next step before the gate passes, and write the outcome of each gate into `docs/LOG.md` with the date, the job id and the commit.

Priority if time runs short: step 1, step 2, the trajectory comparison of step 5, step 3, step 4. Step 6 is a stretch goal.

## Step 0. Setup on the cluster (target: November 22)

Done on the laptop: package, tests, plans, lexical retrieval baseline, checks of the task files and saved initial states. Nothing below has run on the cluster yet.

1. `bash scripts/carc/setup_envs.sh check`. Look at the home quota (the store needs about 60 GB) and at which GPU types are free.
2. `bash scripts/carc/setup_envs.sh sources`, then `analysis`, then `sim`. The `sim` step ends by running the unit tests against the real LIBERO task files, the initial-state check and the paraphrase-source check.
3. `sbatch scripts/carc/smoke_sim.sbatch`.
4. `bash scripts/carc/setup_envs.sh weights` (OpenVLA-OFT checkpoint, about 16 GB), then `sbatch scripts/carc/smoke_policy.sbatch openvla_oft`.

Gate 0:
- The unit tests pass in both environments, including `test_task_table_matches_libero_files`.
- `check_paraphrase_sources.py` reports that all 4,092 strings are identical in the CSV, the task files and the plans.
- The smoke log ends with `SMOKE SIM OK`. That covers off-screen rendering, a complete contact map, agreement of our goal check with LIBERO's, and fixtures that follow the fixture seed.
- OpenVLA-OFT succeeds on the canonical smoke episodes, and the repeated episode gives identical actions. Note the seconds per episode and the GPU type.

If a gate item fails, fix the cause before anything else. Typical causes are listed in `docs/SETUP_CARC.md`.

## Step 1. First numbers with OpenVLA-OFT (target: November 23)

1. `sbatch scripts/carc/retrieval.sbatch`. This gives the retrieval accuracy of the registered encoder on all 4,092 paraphrases and writes `plans/canonicalized_main.jsonl`. Commit the report, the retrieval file and the new plan.
2. `sbatch --array=0-3 scripts/carc/run_eval.sbatch plans/canonical.jsonl openvla_oft oft_goal`.
3. `sbatch --array=0-3 scripts/carc/run_eval.sbatch plans/paraphrase_pilot.jsonl openvla_oft oft_goal` and the same for `plans/replication_pilot.jsonl`.
4. `python scripts/label_runs.py --run $VLADIAG_STORE/runs/oft_goal --out results/oft_goal`.

Gate 1:
- Canonical success is within about 2 points of the published 97.9%. If it is lower, check the MuJoCo version, the GPU type and the image settings before going on.
- No episode carries a `success_label_mismatch` or `env_done_mismatch` flag.
- Weighted success on `replication_pilot` is compatible with the published 64.7% (the interval is about 4 to 5 points wide).
- Canonical failures are mostly label C. If many canonical failures are A or B, the label rules need a look before they are trusted on paraphrases.

Output: the first table of the project, with success per condition and the label shares of the pilot failures.

## Step 2. Full OpenVLA-OFT runs (target: November 27)

Run `paraphrase_main`, `canonicalized_main`, `empty`, `nonce`, `counterfactual` and `bddl_wording` in the same run folder (`oft_goal`), all on the GPU type used in step 1. Then label again and run `scripts/traj_labels.py`.

If OpenVLA-OFT turned out to be deterministic in gate 0, a canonicalized episode whose retrieval is right repeats the canonical episode of the same key. Run it anyway for the first 100 episodes to confirm, then reuse.

Gate 2: all plans complete (the run script reports 0 episodes left), labels and tables written, no mismatch flags.

## Step 3. pi0.5 (target: November 30)

1. `bash scripts/carc/setup_envs.sh openpi`, then `weights` again for the `pi05_libero` checkpoint. This item needs nothing from step 2, so it can be done while the step 2 jobs run.
2. `sbatch scripts/carc/smoke_policy.sbatch openpi`. The job starts the policy server and the client on one node.
3. Run `canonical`, `case`, `paraphrase_main` and `canonicalized_main` in the run folder `pi05`. Add `empty`, `nonce` and `counterfactual` if time allows.

Gate 3: canonical success within about 2 points of the published 97.6% (LIBERO-Para) or 98.0% (openpi). Note whether the repeated episode differs, which is expected because the server samples flow noise.

Fallback: if the openpi server cannot be made to run by November 28, drop pi0.5 from the main claims, say so in the report, and spend the time on step 4 and on `paraphrase_ext` for OpenVLA-OFT.

## Step 4. Success-check audit (target: November 28, relabel on December 5)

1. `python scripts/audit.py sample --labels results/oft_goal/labels.csv --out audit/oft_goal`.
2. `python scripts/render_clips.py --run $VLADIAG_STORE/runs/oft_goal --key audit/oft_goal/key.csv --out audit/oft_goal/clips` in a GPU job.
3. Label the 200 clips in `sheet.csv` (yes, no, unsure) without opening `key.csv`. About two hours.
4. `python scripts/audit.py score --dir audit/oft_goal`.
5. A week later (December 5), relabel 50 clips in a copy of the sheet and run `scripts/audit.py agree`. This comes after the presentation, so the self-agreement number goes into the report only.

Gate 4: every clip labeled, report written, self-agreement computed.

## Step 5. Analysis, slides and report (November 28 to December 6)

Build the slides on December 1 and 2 from what has passed its gate by then, and write the report from December 4 to 6.

Tables and figures the report needs:

1. Success per condition and model, with intervals, next to the published numbers.
2. Label shares of paraphrase failures per model, next to canonical failures and to the empty and nonce episodes.
3. Label shares by paraphrase type (object axis and action axis).
4. Trajectory class against behavior label (cross table).
5. Canonicalization: retrieval accuracy, closed-loop success for right and wrong retrievals, and what is still failing after it.
6. Audit: error rate per stratum, precision and recall.
7. Two or three short videos: one episode per label, and one success-check error if the audit finds any.

Presentation: 4 minutes 30 seconds, strict. Problem and the two competing explanations (45 s), method with one labeled video (60 s), main table and figure (90 s), baseline and audit (45 s), challenges and remaining work (30 s). Few words on the slides.

Report: conference format. The length for this year is not announced yet (earlier editions of the course asked for about 6 to 7 pages plus references).

## Step 6 (stretch). Act on the dominant failure type

Decide only after step 2. With the start on November 20, this fits before the report only if steps 0 to 2 finish early. Otherwise it is the first thing to do after December 6.

- If failures are mostly wrong task (A, B, or like the nonce episodes): the canonicalization baseline is already a fix on the language side. A stronger one with published evidence is a short LoRA run on paraphrases (Li et al., arXiv 2610.19438: rank 32, 2,000 steps for OpenVLA-OFT, about 27 GiB of GPU memory). Use paraphrases from strata that are not in the test plans.
- If failures are mostly right target but not completed (C): the language side is not the bottleneck, and a cheap fix is unlikely in the time left. Report the split by task and paraphrase type, and name action-pathway methods such as GSR as the direction.

## Open decisions

- Whether to run `paraphrase_ext` (429 more episodes per model).
- Whether the audit also covers pi0.5 episodes.
- Whether a second person labels part of the audit clips.
