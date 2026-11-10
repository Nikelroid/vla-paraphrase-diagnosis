"""The ten LIBERO-Goal tasks: canonical instruction, goal predicate and object roles.

Task ids follow LIBERO-Para's eval ids, which are the alphabetical order of the LIBERO-Goal BDDL file names. The goal
predicates were read from those BDDL files. The ten files describe one scene: their regions, fixtures, objects and init
sections are identical, and only the language, obj_of_interest and goal sections differ. This is why the goal of every
task can be evaluated inside the environment of any other task.

The canonical instruction is the file-name form (for example "open the middle drawer of the cabinet"). Upstream LIBERO
builds task.language from the file name, the official OpenVLA-OFT and openpi evaluations send that string, and
LIBERO-Para's metadata lists it as the original instruction. The (:language ...) line inside five of the ten BDDL files
is worded differently (see BDDL_LANGUAGE), and LIBERO-Para's fork of LIBERO builds task.language from that line. So
never take the canonical string from task.language or from the BDDL file. Always take it from this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

Predicate = Tuple[str, ...]


@dataclass(frozen=True)
class Task:
    eval_id: int
    name: str  # BDDL file stem
    instruction: str  # canonical instruction, as in the training data
    goal: Tuple[Predicate, ...]  # conjunction; predicate names are lowercase as LIBERO expects
    acted: Tuple[str, ...]  # objects or fixtures the gripper has to manipulate, in order
    destination: Optional[str]  # object or fixture that receives the acted object, if any


MOVABLE_OBJECTS: Tuple[str, ...] = ("akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1")
FIXTURES: Tuple[str, ...] = ("wooden_cabinet_1", "flat_stove_1", "wine_rack_1")
# Columns of the gripper-contact matrix, in this order.
CONTACT_OBJECTS: Tuple[str, ...] = MOVABLE_OBJECTS + FIXTURES

# Extra predicates logged at every step. They are not goals of any task by themselves, but they show partial progress
# (the first stage of task 1) and part-level errors (the wrong drawer).
AUX_PREDICATES: Tuple[Predicate, ...] = (
    ("open", "wooden_cabinet_1_top_region"),
    ("open", "wooden_cabinet_1_middle_region"),
    ("open", "wooden_cabinet_1_bottom_region"),
    ("turnon", "flat_stove_1"),
)
AUX_NAMES: Tuple[str, ...] = ("open_top_drawer", "open_middle_drawer", "open_bottom_drawer", "stove_on")

# Drawer that a cabinet task is supposed to open, as an index into AUX_NAMES.
INTENDED_DRAWER: Dict[int, int] = {0: 1, 1: 0}
DRAWER_AUX_INDICES: Tuple[int, ...] = (0, 1, 2)

TASKS: Tuple[Task, ...] = (
    Task(
        0,
        "open_the_middle_drawer_of_the_cabinet",
        "open the middle drawer of the cabinet",
        (("open", "wooden_cabinet_1_middle_region"),),
        ("wooden_cabinet_1",),
        None,
    ),
    Task(
        1,
        "open_the_top_drawer_and_put_the_bowl_inside",
        "open the top drawer and put the bowl inside",
        (("in", "akita_black_bowl_1", "wooden_cabinet_1_top_region"),),
        ("wooden_cabinet_1", "akita_black_bowl_1"),
        "wooden_cabinet_1",
    ),
    Task(
        2,
        "push_the_plate_to_the_front_of_the_stove",
        "push the plate to the front of the stove",
        (("on", "plate_1", "main_table_stove_front_region"),),
        ("plate_1",),
        None,
    ),
    Task(
        3,
        "put_the_bowl_on_the_plate",
        "put the bowl on the plate",
        (("on", "akita_black_bowl_1", "plate_1"),),
        ("akita_black_bowl_1",),
        "plate_1",
    ),
    Task(
        4,
        "put_the_bowl_on_the_stove",
        "put the bowl on the stove",
        (("on", "akita_black_bowl_1", "flat_stove_1_cook_region"),),
        ("akita_black_bowl_1",),
        "flat_stove_1",
    ),
    Task(
        5,
        "put_the_bowl_on_top_of_the_cabinet",
        "put the bowl on top of the cabinet",
        (("on", "akita_black_bowl_1", "wooden_cabinet_1_top_side"),),
        ("akita_black_bowl_1",),
        "wooden_cabinet_1",
    ),
    Task(
        6,
        "put_the_cream_cheese_in_the_bowl",
        "put the cream cheese in the bowl",
        (("on", "cream_cheese_1", "akita_black_bowl_1"),),
        ("cream_cheese_1",),
        "akita_black_bowl_1",
    ),
    Task(
        7,
        "put_the_wine_bottle_on_the_rack",
        "put the wine bottle on the rack",
        (("on", "wine_bottle_1", "wine_rack_1_top_region"),),
        ("wine_bottle_1",),
        "wine_rack_1",
    ),
    Task(
        8,
        "put_the_wine_bottle_on_top_of_the_cabinet",
        "put the wine bottle on top of the cabinet",
        (("on", "wine_bottle_1", "wooden_cabinet_1_top_side"),),
        ("wine_bottle_1",),
        "wooden_cabinet_1",
    ),
    Task(
        9,
        "turn_on_the_stove",
        "turn on the stove",
        (("turnon", "flat_stove_1"),),
        ("flat_stove_1",),
        None,
    ),
)

N_TASKS = len(TASKS)

# The (:language ...) line of each LIBERO-Goal BDDL file, by eval id. Tasks 0, 1, 5, 6 and 8 differ from the canonical
# instruction in wording, the other five only in capitalization. They serve as a small set of human-written rewordings.
BDDL_LANGUAGE: Tuple[str, ...] = (
    "Open the middle layer of the drawer",
    "Open the top layer of the drawer and put the bowl inside",
    "Push the plate to the front of the stove",
    "Put the bowl on the plate",
    "Put the bowl on the stove",
    "Put the bowl on the top of the drawer",
    "Put the cream cheese on the bowl",
    "Put the wine bottle on the rack",
    "Put the wine bottle on the top of the drawer",
    "Turn on the stove",
)
BDDL_REWORDED_TASKS: Tuple[int, ...] = tuple(
    t.eval_id for t in TASKS if BDDL_LANGUAGE[t.eval_id].lower() != t.instruction
)


def task(eval_id: int) -> Task:
    return TASKS[int(eval_id)]


def canonical_instructions() -> List[str]:
    return [t.instruction for t in TASKS]


def task_by_instruction(text: str) -> Optional[Task]:
    """Task whose canonical instruction equals `text` after lowercasing and whitespace cleanup."""
    key = " ".join(text.lower().split())
    for t in TASKS:
        if t.instruction == key:
            return t
    return None


def share_acted_object(a: int, b: int) -> bool:
    """True if tasks a and b manipulate at least one common object (for example the bowl in tasks 3, 4 and 5)."""
    return bool(set(TASKS[a].acted) & set(TASKS[b].acted))
