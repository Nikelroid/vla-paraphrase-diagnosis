# Evaluation protocol

This file fixes how episodes are run, logged, labeled and compared. The constants live in `src/vladiag/protocol.py`. Change a choice here only before the data for it exists, and note the date.

## 1. Scope

- Benchmark: LIBERO-Goal, ten tasks in one shared scene. Task ids 0 to 9 follow LIBERO-Para's eval ids (alphabetical order of the task file names). The table is in `src/vladiag/tasks.py`.
- Paraphrases: the 4,092 instructions of LIBERO-Para, in 43 cells (4 object types by 11 action types, minus the cell where nothing changes) and 430 strata (task by cell).
- Models: OpenVLA-OFT with `moojink/openvla-7b-oft-finetuned-libero-goal`, and pi0.5 with the openpi checkpoint `pi05_libero`. Both run with the settings of their public LIBERO evaluations.
- Published reference numbers (LIBERO-Para, Table 2): OpenVLA-OFT 97.9% on LIBERO-Goal and 64.7% on LIBERO-Para, pi0.5 97.6% and 71.4%.

## 2. Episode loop

The loop copies the public evaluations of OpenVLA-OFT, openpi and LIBERO-Para.

1. Set the fixture seed, reset the environment, load the saved initial state.
2. Run 10 settling steps with the no-op action.
3. Run at most 300 policy steps at 20 Hz. OpenVLA-OFT executes chunks of 8 actions. pi0.5 executes the first 5 actions of each chunk.
4. Images are 256 by 256, rotated by 180 degrees, as in the public evaluations.
5. Success follows LIBERO's rule: the first step at which the goal of the reference task holds. The reference task is the task the instruction asks for.
6. After success the policy runs 20 more steps. Success and its step do not change. The extra steps show whether the goal still holds one second later (`goal_held`).

Two things differ from the public scripts on purpose. The fixture seed is set before every reset (section 3). And the episode ends on the reference task's goal, not on the environment's own goal, which matters only for the counterfactual condition.

## 3. Pairing and seeds

Every episode has an initial-state key (init task, init index). The saved state fixes the arm joints and the x, y of the four movable objects. It does not fix the cabinet, stove and rack, which LIBERO samples again at every reset within 2 cm. So `fixture_seed(init_task, init_idx)` is set before each reset. Two episodes with the same key then start from the same scene, whatever the condition or model.

OpenVLA-OFT regresses actions without sampling, so a repeated episode should give the same actions on the same GPU type. `scripts/smoke_policy.py` tests this. pi0.5 samples flow noise in the server, so repeated episodes can differ, and paired comparisons for pi0.5 are reported with intervals.

Use one GPU type for all conditions of a model. The OpenVLA-OFT authors report small differences between GPU types.

## 4. Conditions

All plans are in `plans/` and were generated once with seed 645 (`scripts/make_plans.py`).

| Plan | Episodes | Instruction | Scored against | Purpose |
|---|---|---|---|---|
| `canonical` | 500 | training instruction | own task | baseline, and the reference for pairing |
| `paraphrase_pilot` | 430 | one paraphrase per stratum | own task | first breakdown; subset of main |
| `paraphrase_main` | 1,288 | three paraphrases per stratum | own task | main result |
| `paraphrase_ext` | 429 | a fourth paraphrase per stratum | own task | only if compute allows |
| `replication_pilot` | 430 | pilot paraphrases, all from initial state 0 | own task | LIBERO-Para's own protocol, to compare with its numbers |
| `canonicalized_main` | 1,288 | nearest training instruction of each main paraphrase | own task | the training-free baseline |
| `empty` | 500 | empty string | none | behavior without language |
| `nonce` | 500 | nonsense words, same word lengths | none | behavior without usable language |
| `counterfactual` | 500 | training instruction of another task | the other task | can language override the scene default |
| `case` | 500 | training instruction with a capital first letter | own task | surface-form control for models that keep letter case |
| `bddl_wording` | 250 | wording inside five LIBERO task files | own task | small set of human-written rewordings |

Each paraphrase episode carries a weight (stratum size divided by draws). Weighted success estimates the rate over all 4,092 paraphrases.

Paraphrase strings are sent exactly as LIBERO-Para stores them, with capitals and punctuation. OpenVLA-OFT lowercases the instruction inside its prompt, so the `case` plan changes nothing for it and is run only for pi0.5.

The canonical instruction is always the string in `src/vladiag/tasks.py`. Do not take it from `task.language` of the LIBERO-Para fork or from the task files, which word five tasks differently.

## 5. What is logged at every step

Row 0 is the state after settling. Row t is the state after policy step t.

- `goals`: the goal of each of the ten tasks, evaluated with LIBERO's own predicate code.
- `aux`: top, middle and bottom drawer open, stove on.
- `contacts`: gripper contact with the four objects and three fixtures. `arm_contacts`: the same for the other robot links.
- `obj_pos`, `obj_quat`, `joint_qpos`, `eef_pos`, `gripper_qpos`.
- `sim_states`: the full simulator state, enough to replay and re-render the episode.
- `env_done`: LIBERO's own success flag. It must equal our goal check for the environment's task at every step. A mismatch is a bug.

## 6. Behavior labels

Computed by `src/vladiag/taxonomy.py`. The first rule that applies wins.

| Code | Meaning | Rule |
|---|---|---|
| S | success | the reference goal holds at some step |
| A | another task completed | the goal of another task holds for 5 steps in a row, or at the last step |
| B | wrong target | the first sustained gripper contact is with an object the task does not manipulate, or a cabinet task opened a drawer other than the instructed one |
| C | right target, not completed | the first sustained contact is with an instructed object |
| D | no contact | no sustained gripper contact at all |
| U | ambiguous | two objects share the earliest sustained contact |

Sustained means 5 control steps in a row (0.25 s). A goal that already holds at row 0 is ignored. D episodes are split into non-start (end effector moved less than 5 cm) and motion without contact, as in Jang et al.

For prompts without a task (empty, nonce) the codes are G (some task completed, with the list), T (touched something, nothing completed) and D.

The labels describe behavior. They are evidence about which task the robot acted on, not proof of the internal cause.

How the two explanations differ in what they predict. If paraphrases make the model pick the wrong task, failures should be mostly A and B, and should look like the empty and nonce episodes. If the model keeps the right task and the action pathway breaks, failures should be mostly C and D with the right object.

Note added on 2026-11-28. It writes down how `src/vladiag/taxonomy.py` decides five cases that the table above leaves open. No rule changed: `taxonomy.py`, `protocol.py` and `tasks.py` are unchanged since the first commit (`8eb8649`, 2026-11-10), before any episode ran, and `tests/test_taxonomy.py` tests all five cases.

- A reference goal that already holds at row 0 gives S, by LIBERO's success rule (section 2). The row-0 rule above applies to the other goals (A) and to the drawers.
- A drawer counts as opened in the same way as a goal: open for 5 steps in a row or at the last step, and not open at row 0.
- A cabinet task gets B for a wrong drawer only if the instructed drawer never opens. If the instructed drawer opens as well, the wrong-drawer rule does not apply.
- A tie for the earliest sustained contact gives U, whatever the roles of the tied objects.
- A first sustained contact with the destination of the task (the plate in "put the bowl on the plate") gives B, because B comes before C.

A check on 2026-11-28 found that the first four cases change no label in the OpenVLA-OFT and pi0.5 runs (`docs/LOG.md`, entry of 2026-11-28). The fifth case gives 10 of the 65 B paraphrase failures of OpenVLA-OFT and 6 of the 34 of pi0.5.

## 7. Trajectory classes

`scripts/traj_labels.py` reproduces the trajectory rule of LIBERO-Para and CALVIN-Para on our episodes: resample the end-effector path to 50 points, build a reference path and a threshold per task from successful canonical episodes, and call a failure Near-GT, Cross-NearGT (inside another task's envelope) or Far-GT. The cross table with the labels of section 6 shows what a far trajectory means in behavior.

## 8. Canonicalization baseline

A frozen sentence encoder (`sentence-transformers/all-mpnet-base-v2`, fixed in the September proposal, never tuned on LIBERO-Para) maps each paraphrase to the nearest of the ten training instructions by cosine similarity. The unchanged model then runs that instruction. Report retrieval accuracy on all 4,092 paraphrases, and closed-loop success separately for right and wrong retrievals. Other encoders (bag of words, a 40-instruction candidate list) are sensitivity checks only.

The lookup recovers success under both explanations, so it does not decide between them. It is a baseline that new methods should beat.

## 9. Statistics

- The ten tasks are fixed. Report per-task results and their average.
- Shares and rates come with Wilson intervals. Weighted rates use a bootstrap over episodes within tasks.
- Success differences between conditions use exact McNemar tests on paired episodes. When one canonical episode pairs with several paraphrase episodes, also report a bootstrap over initial-state keys.
- Several tests on one table get Holm correction.
- Report every condition that was run, including the ones that show nothing.

## 10. Success-check audit

Sample 100 episodes that LIBERO marks as success and 100 it marks as failure, from the canonical and paraphrase conditions, with task 1 oversampled (30%). Task 1 is the only one whose goal uses `In`, which for a region tests the bowl position against a box and has no contact term. Clips are re-rendered from saved states, cut to the same length and named by a random id. Label each clip yes, no or unsure without seeing the checker outcome. Report the error rate per stratum with Wilson intervals, precision and recall reweighted to all episodes with a stratified bootstrap, and self-agreement on a subset relabeled a week later. Commands are in `scripts/audit.py`.

## 11. Fixed before the data

Models and checkpoints, the plans and their seed, the label rules and thresholds, the encoder, and the audit design are fixed as of 2026-11-10. Anything decided after seeing results is reported as exploratory.

## 12. Still to verify on the cluster

- Contact mapping on the real simulator (`scripts/smoke_sim.py` checks that every object has geoms and that the gripper is found).
- Whether the canonical success of each model matches the published number with MuJoCo 3.3.2. If pi0.5 is off, try 3.2.3, which openpi's example pins.
- Whether a repeated OpenVLA-OFT episode is identical.
- The exact string each model receives for the empty prompt (logged as `prompt_as_sent`).
