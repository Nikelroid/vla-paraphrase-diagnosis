# Related work notes

Last checked on 2026-11-10. "Read" means the claim was checked in the paper's text or the repository on that day. "Abstract" means only the arXiv abstract page was checked. "To check" means it came from a search and has to be read before it is cited.

## The disagreement this project addresses

| Work | Claim | Status |
|---|---|---|
| LIBERO-Para, Kim et al., EMNLP 2026 (arXiv 2603.28301) | 4,092 paraphrases of the ten LIBERO-Goal instructions. Seven VLA configurations lose 22.8 to 51.9 points. OpenVLA-OFT 97.9 to 64.7, pi0.5 97.6 to 71.4. 79.5% to 95.5% of failures are far from successful trajectories by DTW (Far-GT), which the paper reads as planning-level failures that disrupt task identification. Each paraphrase is run once per seed, always from initial state 0, five seeds | Read (paper v2, repository) |
| CALVIN-Para, same repository, Appendix E of the paper | Adds a third trajectory class. A failure inside the DTW envelope of another task counts as executing the wrong task (Cross-NearGT). That is 1.75% of failures for FLOWER and 13.25% for RoboFlamingo. 95.4% and 79.1% are inside no envelope. No such analysis for LIBERO-Para itself | Read (repository README and results) |
| GSR, Yin and Zhang (arXiv 2608.02497) | VLA-Adapter, SmolVLA and pi0.5 keep the correct task identity internally, and failures come from feature shifts in the joint encoding of images and text. Retraining the action expert raises LIBERO-Para success, for example VLA-Adapter 46.82% to 70.94% | Read (paper v1) |

Neither side reports which task or object the robot acted on in a failed LIBERO-Para episode.

## Closest work to each part

### Behavior labels from simulator state

| Work | What it does | Difference from this project | Status |
|---|---|---|---|
| Jang et al., "VLA Policies Do Not Know When Not to Act" (arXiv 2610.41609, 2026-10-30) | LIBERO-Goal, six checkpoints (two GR00T N1.7, pi0.5, SmolVLA, Fast-WAM, Evo-1), 200 paired initial states. All ten goal predicates after every policy step, gripper contact with four objects and three fixtures, first contacted object. Outcomes: completion, attempt, non-contact motion, non-start. Prompts: empty, neutral, nonsense, infeasible, wrong task. With an empty prompt pi0.5 completes some task in 94.0% of episodes | Same logging, applied to prompts without a task. One paraphrase per task and no failure breakdown for it. No OpenVLA-OFT, no LIBERO-Para | Read (HTML) |
| Xie and Alanwar (arXiv 2609.07474) | OpenVLA-OFT and pi0.5 on LIBERO-Goal, Object and Spatial. Instruction swapped for another task of the scene and degraded over six levels. Completed task judged by every task's goal predicates. On LIBERO-Goal the instructed task is completed in 97% (both models) with the original sentence, 97% and 96% with a paraphrase, 67% and 77% with word dropout, 10 to 13% and 7 to 12% with gibberish or an empty string | Mild paraphrases that barely hurt. No contact logging, no LIBERO-Para | Read (HTML, first part) |
| Chen et al., "When Instructions Retrieve Trajectories" (arXiv 2609.39971) | pi0.5 and GR00T N1.7 on LIBERO-PRO. Failed rollouts often repeat the source behavior or switch to another demonstrated task. Human labels of rollout videos | Manual labels, position-swap and target-change probes, not paraphrases | Abstract |
| Kwon et al., "What Can One Sentence Fix?" (arXiv 2608.29967, CoRL 2026 workshop) | Four failure modes for OpenVLA-OFT and pi0.5 on LIBERO-90, labeled by hand | Manual, not paraphrases | Abstract |
| LIBERO-CF, Fang et al. (arXiv 2602.17659) and InstructMove, Zhao et al. (arXiv 2608.22990) | Grounding rate and stage-wise metrics | Cited in the first proposal | Read in September |
| Kurihara and Sunamoto, "Meaning Reaches Object Choice but Not Completion" (arXiv 2611.24076, 2026-11-18, CoRL 2026 Workshop on The Action Gap) | GR00T N1.7 on two LIBERO-Spatial tasks that differ only in the landmark word (bowl on the stove, bowl on the wooden cabinet). The bowl the policy comes within 10 cm of is scored apart from completion. Five unpresented synonyms per landmark send the policy to the named bowl in 237/250 and 223/250 episodes, nonce words in 0/150 and 4/150. On one task synonyms complete 67.6% against 100% with the training word; of its 81 failed synonym episodes, 54 approach the target bowl and none the other. Finetuning on diversified landmark words repairs completion, finetuning on the original instructions does not | One model, two tasks, landmark synonyms only. Its failures reach the right object and do not finish, the opposite of what we see on LIBERO-Goal | Read (v1, 2026-11-28) |
| CoBoVLA, Arora, Agarwal and Agrawal (arXiv 2611.22395, 2026-11-17) | Modular 250M VLA that passes the instruction through discrete step codes. 91.4% on LIBERO-Goal and 81.1% on all 4,092 LIBERO-Para paraphrases. From its own codes, 181 paraphrase episodes got the step codes of another LIBERO-Goal task, none of them succeeded, and in 175 the planner followed the action chain of that task | Attribution from one new model's internal codes, not from simulator state, and no end-to-end VLA | Read (v1, 2026-11-28) |

### Canonicalization

| Work | What it does | Difference | Status |
|---|---|---|---|
| Li et al., "Paraphrase Consensus Is Not Self-Consistency" (arXiv 2610.19438) | Own object-preserving paraphrases. One paraphrase costs OpenVLA-OFT 10.4 points on LIBERO-Goal. Ensembling over paraphrases does not recover it. LoRA training on paraphrases brings the effect to 0.0 (matched control 10.0 points worse). Mapping back to the training string was measured as retrieval accuracy only, not in rollouts | No closed-loop result for the lookup, no LIBERO-Para, no behavior labels | Read (HTML, first part) |
| Watts and Cui, "Rephrase Before You Act" (arXiv 2610.10526) | An LLM distills rewriting rules from scored phrasings and rewrites each instruction once for a frozen policy. 16 to 27% relative gains for pi0 on twelve held-out tasks | LLM rewriting with rules learned from rollouts. Ours is a plain lookup with no training signal | Abstract |
| TOWN-VLA, Zhou et al. (arXiv 2608.23224) | Rewrites prompts from retrieved demonstrations | Cited in the first proposal | Read in September |
| CoBoVLA (above) | A language stage trained on 27,222 paraphrases maps each instruction to step codes. It gives the canonical codes for 84.5% of the LIBERO-Para paraphrases; success is 91.0% when it does and 27.2% when it does not. A SmolVLA baseline trained with LoRA rank 32 on paraphrases (replacement probability 0.8, 3,000 steps) succeeds in 73 of 200 LIBERO-Para episodes, plain SmolVLA in 16 | Trained language stage inside a new architecture. Ours is a frozen encoder in front of unchanged policies | Read (v1, 2026-11-28) |
| CIA-SmolVLA, Zhang (IEEE ICIA 2026, DOI 10.1109/ICIA69307.2026.11780076) | Rewrites object and action aliases into canonical forms before a frozen SmolVLA, in closed loop on 8 LIBERO tasks and a small filtered LIBERO-Para subset | The closest work to our lookup. Must be read before the report states what is new | Abstract only, from a search on 2026-11-28 |

### Instruction controls

Empty, nonsense and wrong-task prompts are covered for these models and this scene by Jang et al. and by Xie and Alanwar (above), and earlier by LIBERO-PRO, LIBERO-CF and Grant et al. In this project they are reference classes for the labels, not a contribution.

### Success-check audit

| Work | What it does | Status |
|---|---|---|
| LIBERO-X, Wang et al. (arXiv 2602.06556) | Notes that `In` can fire once an object crosses a container boundary. No numbers | Read in September |
| Chen et al., "Faster and Better?" (arXiv 2609.37771) | 22 bugs and 4 design limitations across seven benchmarks, among them LIBERO-PRO and LIBERO-Plus. Permissive checkers "may accept an object entering a target region without verifying the manipulation that put it there"; the revised checkers in their table are RoboTwin and VLABench tasks. Suspected flaws are verified by hand | Abstract, plus the parts on permissive checkers (2026-11-28) |
| Jiang et al., "What Are We Actually Benchmarking in Robot Manipulation?" (arXiv 2606.04233) | Audit of five benchmarks for shortcuts and statistics | Read in September |
| SimAudit, Song et al., "Phantom Success, Silent Failure" (arXiv 2611.25179, 2026-11-18) | A language model reads the instruction and the checker code and proposes scenes where they may disagree; the scenes are rebuilt in simulation. 61 defects in 49 tasks of RoboTwin 2.0, RoboCasa365 and RoboDojo (40 phantom successes, 21 silent failures), each confirmed by two annotators. Repaired checkers change the verdict on up to 9.1% of a released policy's rollouts. Not LIBERO | Read (v1, 2026-11-28) |
| Draft "When Does a Simulated Success Hold?" (github.com/Makuma102/predicate-audit, branch `matlab-pipeline`, draft of 2026-11-11, no authors) | Continues the final states of all 2,000 LIBERO demonstrations for 5 s. With the gripper held, 18 (0.90%) no longer satisfy the goal; with it released, 75 (3.75%). All 20 `In` goals use a region whose contact test is always true. No policy rollouts and no human labels | Read (2026-11-28). Unpublished, so not cited |

Checked again on 2026-11-28: no paper found reports precision and recall of LIBERO's success check against blind human labels of policy episodes.

## To check before citing

OGAM (arXiv 2610.05878), "Encoded but Not in Control" (arXiv 2610.06235), IGAR (arXiv 2603.06001), CoVer-VLA (arXiv 2602.12281), arXiv 2611.08895, arXiv 2611.00602, arXiv 2611.09376, arXiv 2610.16242, ConflictVLA-Bench (arXiv 2609.31792), "No Free Checker" (arXiv 2609.09250, a survey of verifiers).

## Code and data

| Item | Location |
|---|---|
| LIBERO-Para | github.com/cau-hai-lab/LIBERO-Para (MIT) |
| OpenVLA-OFT | github.com/moojink/openvla-oft |
| openpi (pi0.5) | github.com/Physical-Intelligence/openpi |
| GSR and ParaVLA | github.com/AutoLab-SAI-SJTU/GSR-ParaVLA |
| Q-DIG | github.com/qdigvla/Q-DIG (generation pipeline) |

## What is still open as of 2026-11-10

1. Behavior labels of paraphrase failures on LIBERO-Para for OpenVLA-OFT and pi0.5.
2. Agreement between trajectory classes and state-based labels on the same episodes.
3. Closed-loop success of nearest-instruction canonicalization on LIBERO-Para.
4. Precision and recall of LIBERO's success check per predicate.

Checked again on 2026-11-28: all four are still open in this form. CoBoVLA and Kurihara and Sunamoto come close to item 1 (one modular model's own codes; one model on two LIBERO-Spatial tasks). CIA-SmolVLA comes close to item 3 and has not been read yet.
