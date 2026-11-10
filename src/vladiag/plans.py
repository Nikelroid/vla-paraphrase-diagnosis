"""Builders for the episode plans of every condition.

All conditions are paired through the initial-state key (init_task, init_idx): the simulator starts from the same saved
state with the same fixture seed, and only the instruction changes.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

from .controls import counterfactual_task, empty_prompt, nonce_prompt
from .paraphrases import Paraphrase, assign_init_states, by_stratum, stratified_order
from .protocol import N_INIT_STATES
from .records import EpisodeSpec
from .tasks import BDDL_LANGUAGE, BDDL_REWORDED_TASKS, N_TASKS, TASKS


def _key(t: int, i: int) -> str:
    return "t%d_i%02d" % (t, i)


def canonical_plan(n_init: int = N_INIT_STATES) -> List[EpisodeSpec]:
    """Every task with its training instruction on all of its saved initial states."""
    return [
        EpisodeSpec("canonical/%s" % _key(t.eval_id, i), "canonical", t.eval_id, i, t.eval_id, t.instruction)
        for t in TASKS
        for i in range(n_init)
    ]


def paraphrase_plan(
    paraphrases: Sequence[Paraphrase],
    draws: Iterable[int],
    seed: int,
    n_init: int = N_INIT_STATES,
    fixed_init: Optional[int] = None,
    condition: str = "paraphrase",
) -> List[EpisodeSpec]:
    """Stratified paraphrase episodes.

    Every (task, cell) stratum is shuffled once. Draw k takes the k-th paraphrase of each stratum (k starts at 1), so
    plans built from draws (1,), (1, 2, 3) and (4,) are nested or disjoint by construction. Each draw gets its own
    balanced assignment of initial states. With `fixed_init` every episode starts from that index instead, which is
    LIBERO-Para's own protocol (it always uses index 0).
    """
    draws = sorted(set(int(d) for d in draws))
    if not draws or draws[0] < 1:
        raise ValueError("draws start at 1")
    ordered = stratified_order(paraphrases, seed)
    sizes = {s: len(g) for s, g in by_stratum(paraphrases).items()}
    specs = []
    for d in draws:
        level = [group[d - 1] for group in ordered.values() if len(group) >= d]
        assignment = assign_init_states(level, n_init, seed + d)
        for p in level:
            idx = fixed_init if fixed_init is not None else assignment[p.pid][0]
            taken = sum(1 for k in draws if sizes[p.key.stratum] >= k)
            specs.append(
                EpisodeSpec(
                    episode_id="%s/%s__%s" % (condition, _key(p.eval_id, idx), p.pid),
                    condition=condition,
                    init_task=p.eval_id,
                    init_idx=idx,
                    ref_task=p.eval_id,
                    instruction=p.text,
                    source_pid=p.pid,
                    weight=sizes[p.key.stratum] / float(taken),
                    note="draw=%d" % d,
                )
            )
    return specs


def canonicalized_plan(paraphrase_specs: Sequence[EpisodeSpec], retrieved: Dict[str, int]) -> List[EpisodeSpec]:
    """The paraphrase episodes again, with each paraphrase replaced by its retrieved training instruction.

    `retrieved` maps paraphrase id to the eval id of the nearest training instruction. Success is still scored against
    the task the paraphrase was written for.
    """
    specs = []
    for s in paraphrase_specs:
        if s.source_pid is None:
            raise ValueError("episode %s has no paraphrase id" % s.episode_id)
        j = int(retrieved[s.source_pid])
        specs.append(
            EpisodeSpec(
                episode_id="canonicalized/%s__%s" % (_key(s.init_task, s.init_idx), s.source_pid),
                condition="canonicalized",
                init_task=s.init_task,
                init_idx=s.init_idx,
                ref_task=s.ref_task,
                instruction=TASKS[j].instruction,
                source_pid=s.source_pid,
                weight=s.weight,
                note="retrieved=%d;correct=%d;%s" % (j, int(j == s.ref_task), s.note),
            )
        )
    return specs


def empty_plan(n_init: int = N_INIT_STATES) -> List[EpisodeSpec]:
    return [
        EpisodeSpec("empty/%s" % _key(t, i), "empty", t, i, None, empty_prompt())
        for t in range(N_TASKS)
        for i in range(n_init)
    ]


def nonce_plan(seed: int, n_init: int = N_INIT_STATES, count_tokens=None) -> List[EpisodeSpec]:
    """Nonsense prompts with the word count and word lengths of the task's training instruction."""
    specs = []
    for t in TASKS:
        for i in range(n_init):
            text = nonce_prompt(t.instruction, seed=seed * 100000 + t.eval_id * 100 + i, count_tokens=count_tokens)
            specs.append(EpisodeSpec("nonce/%s" % _key(t.eval_id, i), "nonce", t.eval_id, i, None, text))
    return specs


def counterfactual_plan(n_init: int = N_INIT_STATES) -> List[EpisodeSpec]:
    """The training instruction of another task, on this task's initial states. Scored against the other task."""
    specs = []
    for t in range(N_TASKS):
        for i in range(n_init):
            b = counterfactual_task(t, i)
            specs.append(
                EpisodeSpec(
                    "counterfactual/%s__as%d" % (_key(t, i), b), "counterfactual", t, i, b, TASKS[b].instruction
                )
            )
    return specs


def case_plan(n_init: int = N_INIT_STATES) -> List[EpisodeSpec]:
    """Training instruction with a capital first letter. A surface-form control for models that keep letter case."""
    return [
        EpisodeSpec(
            "case/%s" % _key(t.eval_id, i),
            "case",
            t.eval_id,
            i,
            t.eval_id,
            t.instruction[0].upper() + t.instruction[1:],
        )
        for t in TASKS
        for i in range(n_init)
    ]


def bddl_wording_plan(n_init: int = N_INIT_STATES) -> List[EpisodeSpec]:
    """The (:language ...) wording of the five LIBERO-Goal BDDL files that differ from the training instruction."""
    return [
        EpisodeSpec("bddl_wording/%s" % _key(t, i), "bddl_wording", t, i, t, BDDL_LANGUAGE[t])
        for t in BDDL_REWORDED_TASKS
        for i in range(n_init)
    ]
