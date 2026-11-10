import glob
import os

import pytest

from vladiag import bddl
from vladiag.tasks import (
    AUX_NAMES,
    AUX_PREDICATES,
    BDDL_LANGUAGE,
    BDDL_REWORDED_TASKS,
    CONTACT_OBJECTS,
    INTENDED_DRAWER,
    N_TASKS,
    TASKS,
    canonical_instructions,
    share_acted_object,
    task_by_instruction,
)  # fmt: skip

BDDL_TEXT = """(define (problem LIBERO_Tabletop_Manipulation)
  (:domain robosuite)
  (:language The tray is ready for the bowl)
  (:objects
    akita_black_bowl_1 - akita_black_bowl
  )
  (:goal
    (And (On akita_black_bowl_1 plate_1))
  )
)
"""


def test_task_table_is_consistent():
    assert N_TASKS == 10
    assert [t.eval_id for t in TASKS] == list(range(10))
    names = [t.name for t in TASKS]
    assert names == sorted(names), "eval ids follow the alphabetical order of the BDDL file names"
    for t in TASKS:
        assert t.instruction == t.name.replace("_", " ")
        assert t.goal and all(p[0] in ("on", "in", "open", "turnon") for p in t.goal)
        assert all(obj in CONTACT_OBJECTS for obj in t.acted)
        assert t.destination is None or t.destination in CONTACT_OBJECTS
    assert [t.eval_id for t in TASKS if any(p[0] == "in" for p in t.goal)] == [1]
    assert len(AUX_NAMES) == len(AUX_PREDICATES) == 4
    assert INTENDED_DRAWER == {0: 1, 1: 0}


def test_instruction_lookup_and_shared_objects():
    assert canonical_instructions()[9] == "turn on the stove"
    assert task_by_instruction("  Put the Bowl on the plate ").eval_id == 3
    assert task_by_instruction("place the bowl on the plate") is None
    assert share_acted_object(3, 4) and share_acted_object(7, 8) and share_acted_object(0, 1)
    assert not share_acted_object(3, 7)


def test_bddl_wording_differs_for_five_tasks():
    assert BDDL_REWORDED_TASKS == (0, 1, 5, 6, 8)
    for t in TASKS:
        if t.eval_id not in BDDL_REWORDED_TASKS:
            assert BDDL_LANGUAGE[t.eval_id].lower() == t.instruction


def test_read_language_and_goal():
    assert bddl.read_language(BDDL_TEXT) == "The tray is ready for the bowl"
    assert bddl.read_goal(BDDL_TEXT) == (("on", "akita_black_bowl_1", "plate_1"),)
    assert bddl.read_goal("(:goal (And (Open wooden_cabinet_1_middle_region)))") == (("open", "wooden_cabinet_1_middle_region"),)
    assert bddl.read_language("no language here") == ""


@pytest.mark.parametrize(
    "name, axis, obj_type, act_category, act_type, eval_id, variant",
    [
        ("act_pragmatical_hint_eval3_ver2", "act", "none", "pragmatical", "hint", 3, 2),
        ("act_lexical_same_polarity_contextual_eval0_ver10.bddl", "act", "none", "lexical", "same_polarity_contextual", 0, 10),
        ("obj_lexical_addition_deletion_eval5_ver9", "obj", "addition_deletion", "none", "none", 5, 9),
        ("/x/y/comp_lexical+structural_same_polarity_habitual+subordination_eval7_ver1.bddl", "comp", "same_polarity_habitual", "structural", "subordination", 7, 1),
        ("comp_lexical+lexical_addition_deletion+same_polarity_contextual_eval1_ver5", "comp", "addition_deletion", "lexical", "same_polarity_contextual", 1, 5),
    ],
)
def test_parse_paraphrase_id(name, axis, obj_type, act_category, act_type, eval_id, variant):
    key = bddl.parse_paraphrase_id(name)
    assert (key.axis, key.obj_type, key.act_category, key.act_type, key.eval_id, key.variant) == (
        axis, obj_type, act_category, act_type, eval_id, variant,
    )  # fmt: skip
    assert key.cell == "obj=%s|act=%s" % (obj_type, act_type)
    assert key.stratum == (eval_id, key.cell)


@pytest.mark.parametrize("bad", ["put_the_bowl_on_the_plate", "act_unknown_hint_eval1_ver0", "foo_lexical_x_eval1_ver0", "obj_structural_coordination_eval1_ver0"])
def test_parse_paraphrase_id_rejects(bad):
    with pytest.raises(ValueError):
        bddl.parse_paraphrase_id(bad)


def test_grid_has_43_cells():
    cells = set()
    for obj in bddl.OBJ_TYPES:
        for act in bddl.ACT_TYPES:
            if (obj, act) != ("none", "none"):
                cells.add((obj, act))
    assert len(cells) == 43


@pytest.mark.skipif(not os.environ.get("LIBERO_GOAL_BDDL_DIR"), reason="set LIBERO_GOAL_BDDL_DIR to check against LIBERO's files")
def test_task_table_matches_libero_files():
    files = sorted(glob.glob(os.path.join(os.environ["LIBERO_GOAL_BDDL_DIR"], "*.bddl")))
    assert [os.path.basename(f)[: -len(".bddl")] for f in files] == [t.name for t in TASKS]
    for f, t in zip(files, TASKS):
        with open(f) as handle:
            text = handle.read()
        assert bddl.read_goal(text) == t.goal
        assert bddl.read_language(text) == BDDL_LANGUAGE[t.eval_id]
