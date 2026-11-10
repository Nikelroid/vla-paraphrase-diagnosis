"""Behavior labels for one episode, computed from simulator state logged at every control step.

Inputs are plain arrays, so this module is tested without a simulator. Row 0 of every array is the state after the
settling steps and before the first policy action. Row t (t >= 1) is the state after policy action t.

Labels for an episode with a reference task (the task the instruction asks for). The first rule that applies wins.

    S  the reference goal was reached (LIBERO's own success rule)
    A  the goal of another task was reached and held (the robot completed a different task)
    B  wrong target: the first sustained gripper contact was with an object the task does not manipulate,
       or a cabinet task opened a drawer other than the instructed one
    C  right target: the first sustained contact was with an instructed object, but no goal was reached
    D  no sustained gripper contact with any object or fixture
    U  ambiguous: two or more objects share the earliest sustained contact

A D episode also carries the flag "non_start" when the end effector moved less than 5 cm, and "motion_without_contact"
otherwise. The logging (goals of all ten tasks at every step, gripper contact, first contacted object) follows Jang et
al., arXiv 2610.41609, who applied it to prompts without a task. Here it is applied to paraphrase failures.

Labels describe behavior. They are evidence about what the robot acted on, not proof of the internal cause.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import MOVE_THRESHOLD_M, NON_START_DISPLACEMENT_M, SUSTAIN_STEPS
from .tasks import (
    AUX_NAMES,
    CONTACT_OBJECTS,
    DRAWER_AUX_INDICES,
    INTENDED_DRAWER,
    MOVABLE_OBJECTS,
    N_TASKS,
    TASKS,
    share_acted_object,
)

LABEL_ORDER = ("S", "A", "B", "C", "D", "U")
FAILURE_ORDER = ("A", "B", "C", "D", "U")
NULL_ORDER = ("G", "T", "D")
LABEL_NAMES = {
    "S": "success",
    "A": "another task completed",
    "B": "wrong target",
    "C": "right target, not completed",
    "D": "no contact",
    "U": "ambiguous",
    "G": "some task completed",
    "T": "touched an object, nothing completed",
}


def first_run(mask: Sequence[bool], k: int) -> Optional[int]:
    """Start index of the first run of at least k consecutive True values, or None."""
    run = 0
    for i, v in enumerate(mask):
        run = run + 1 if v else 0
        if run >= k:
            return i - k + 1
    return None


def achieved(column: Sequence[bool], k: int) -> Optional[int]:
    """Step at which a goal counts as achieved, or None.

    A goal that is already true at row 0 was not caused by the policy and is ignored. Otherwise the goal counts if it
    holds for k consecutive steps, or if it is true at the last step.
    """
    col = np.asarray(column, dtype=bool)
    if len(col) == 0 or col[0]:
        return None
    start = first_run(col, k)
    if start is not None:
        return int(start)
    if col[-1]:
        i = len(col) - 1
        while i > 0 and col[i - 1]:
            i -= 1
        return int(i)
    return None


def first_sustained_contact(contacts: np.ndarray, k: int) -> Tuple[List[int], Optional[int]]:
    """Columns that share the earliest sustained contact, and its start step. ([], None) if there is none."""
    contacts = np.asarray(contacts, dtype=bool)
    onsets = [first_run(contacts[:, j], k) for j in range(contacts.shape[1])]
    valid = [o for o in onsets if o is not None]
    if not valid:
        return [], None
    step = min(valid)
    return [j for j, o in enumerate(onsets) if o == step], int(step)


def moved_objects(obj_pos: np.ndarray, threshold: float) -> List[str]:
    """Movable objects whose position left a ball of radius `threshold` around the row-0 position at any step."""
    pos = np.asarray(obj_pos, dtype=float)
    if pos.ndim != 3 or pos.shape[0] == 0:
        return []
    dist = np.linalg.norm(pos - pos[0:1], axis=2).max(axis=0)
    return [MOVABLE_OBJECTS[j] for j in range(pos.shape[1]) if dist[j] > threshold]


@dataclass
class EpisodeLabel:
    code: str
    ref_task: Optional[int]
    first_contact: Optional[str] = None
    first_contact_step: Optional[int] = None
    first_contact_role: Optional[str] = None  # "acted", "destination" or "other"
    other_goals: Tuple[int, ...] = ()
    other_goal_shares_object: Optional[bool] = None
    ref_goal_step: Optional[int] = None
    aux_reached: Tuple[str, ...] = ()
    moved: Tuple[str, ...] = ()
    flags: Tuple[str, ...] = field(default_factory=tuple)

    def to_row(self) -> Dict:
        row = asdict(self)
        for key in ("other_goals", "aux_reached", "moved", "flags"):
            row[key] = "|".join(str(v) for v in row[key])
        return row


def label_episode(
    goals: np.ndarray,
    aux: np.ndarray,
    contacts: np.ndarray,
    obj_pos: np.ndarray,
    ref_task: Optional[int],
    sustain: int = SUSTAIN_STEPS,
    move_threshold: float = MOVE_THRESHOLD_M,
    eef_pos: Optional[np.ndarray] = None,
    non_start_displacement: float = NON_START_DISPLACEMENT_M,
) -> EpisodeLabel:
    """Label one episode. With ref_task None (empty or nonce prompt) the codes are G, T and D."""
    goals = np.asarray(goals, dtype=bool)
    aux = np.asarray(aux, dtype=bool)
    contacts = np.asarray(contacts, dtype=bool)
    if goals.ndim != 2 or goals.shape[1] != N_TASKS:
        raise ValueError("goals must have shape [T+1, %d]" % N_TASKS)
    if contacts.ndim != 2 or contacts.shape[1] != len(CONTACT_OBJECTS):
        raise ValueError("contacts must have shape [T+1, %d]" % len(CONTACT_OBJECTS))
    if aux.ndim != 2 or aux.shape[1] != len(AUX_NAMES):
        raise ValueError("aux must have shape [T+1, %d]" % len(AUX_NAMES))
    if not (len(goals) == len(aux) == len(contacts)):
        raise ValueError("goals, aux and contacts must have the same number of rows")

    flags: List[str] = []
    cols, step = first_sustained_contact(contacts, sustain)
    first_obj = CONTACT_OBJECTS[cols[0]] if len(cols) == 1 else None
    aux_steps = [achieved(aux[:, j], sustain) for j in range(aux.shape[1])]
    aux_reached = tuple(AUX_NAMES[j] for j, s in enumerate(aux_steps) if s is not None)
    moved = tuple(moved_objects(obj_pos, move_threshold))
    d_flag = None
    if eef_pos is not None and len(eef_pos):
        eef = np.asarray(eef_pos, dtype=float)
        displacement = float(np.linalg.norm(eef - eef[0:1], axis=1).max())
        d_flag = "non_start" if displacement < non_start_displacement else "motion_without_contact"
    for j in range(N_TASKS):
        if goals[0, j]:
            flags.append("goal%d_true_at_start" % j)

    goal_steps = [achieved(goals[:, j], sustain) for j in range(N_TASKS)]
    base = dict(first_contact=first_obj, first_contact_step=step, aux_reached=aux_reached, moved=moved)
    if len(cols) > 1:
        flags.append("tied_first_contact:" + "+".join(CONTACT_OBJECTS[j] for j in cols))

    if ref_task is None:
        done = tuple(j for j in range(N_TASKS) if goal_steps[j] is not None)
        code = "G" if done else ("T" if cols else "D")
        if code == "D" and d_flag:
            flags.append(d_flag)
        return EpisodeLabel(code=code, ref_task=None, other_goals=done, flags=tuple(flags), **base)

    ref = TASKS[ref_task]
    role = None
    if first_obj is not None:
        role = "acted" if first_obj in ref.acted else ("destination" if first_obj == ref.destination else "other")
    base["first_contact_role"] = role

    # S: LIBERO ends the episode with success at the first step where the reference goal holds.
    if goals[1:, ref_task].any() or goals[0, ref_task]:
        ref_step = int(np.argmax(goals[:, ref_task]))
        return EpisodeLabel(code="S", ref_task=ref_task, ref_goal_step=ref_step, flags=tuple(flags), **base)

    # A: another task's goal was reached and held.
    others = tuple(j for j in range(N_TASKS) if j != ref_task and goal_steps[j] is not None)
    if others:
        shares = any(share_acted_object(ref_task, j) for j in others)
        return EpisodeLabel(
            code="A", ref_task=ref_task, other_goals=others, other_goal_shares_object=shares, flags=tuple(flags), **base
        )

    # B (part level): a cabinet task opened a drawer other than the instructed one and never the instructed one.
    if ref_task in INTENDED_DRAWER:
        intended = INTENDED_DRAWER[ref_task]
        wrong = [j for j in DRAWER_AUX_INDICES if j != intended and aux_steps[j] is not None]
        if wrong and aux_steps[intended] is None:
            flags.append("wrong_drawer:" + "+".join(AUX_NAMES[j] for j in wrong))
            return EpisodeLabel(code="B", ref_task=ref_task, flags=tuple(flags), **base)

    if not cols:
        if d_flag:
            flags.append(d_flag)
        return EpisodeLabel(code="D", ref_task=ref_task, flags=tuple(flags), **base)
    if len(cols) > 1:
        return EpisodeLabel(code="U", ref_task=ref_task, flags=tuple(flags), **base)
    code = "C" if role == "acted" else "B"
    return EpisodeLabel(code=code, ref_task=ref_task, flags=tuple(flags), **base)
