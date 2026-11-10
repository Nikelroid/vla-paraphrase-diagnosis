import numpy as np
import pytest

from vladiag.tasks import AUX_NAMES, CONTACT_OBJECTS, MOVABLE_OBJECTS
from vladiag.taxonomy import achieved, first_run, first_sustained_contact, label_episode, moved_objects

T = 60
COL = {name: i for i, name in enumerate(CONTACT_OBJECTS)}


def blank(t=T):
    return (
        np.zeros((t, 10), dtype=bool),
        np.zeros((t, len(AUX_NAMES)), dtype=bool),
        np.zeros((t, len(CONTACT_OBJECTS)), dtype=bool),
        np.zeros((t, len(MOVABLE_OBJECTS), 3)),
    )


def test_first_run_and_achieved():
    assert first_run([0, 1, 1, 0, 1, 1, 1], 3) == 4
    assert first_run([1, 1], 3) is None
    assert first_run([], 1) is None
    assert achieved([0, 0, 1, 1, 1, 0], 3) == 2
    assert achieved([0, 1, 0, 0, 1, 1], 3) == 4, "true at the last step counts from the start of the last run"
    assert achieved([0, 1, 1, 0, 0, 0], 3) is None, "a short blip does not count"
    assert achieved([1, 1, 1, 1], 2) is None, "a goal that holds before the first action is not the policy's doing"


def test_first_sustained_contact():
    contacts = np.zeros((20, 7), dtype=bool)
    contacts[3:5, 0] = True  # too short
    contacts[8:14, 2] = True
    contacts[10:16, 1] = True
    assert first_sustained_contact(contacts, 5) == ([2], 8)
    contacts[8:14, 5] = True
    assert first_sustained_contact(contacts, 5) == ([2, 5], 8)
    assert first_sustained_contact(np.zeros((20, 7), dtype=bool), 5) == ([], None)


def test_moved_objects():
    pos = np.zeros((10, 4, 3))
    pos[5:, 1, 0] = 0.05
    pos[5:, 2, 0] = 0.01
    assert moved_objects(pos, 0.02) == [MOVABLE_OBJECTS[1]]


def test_success():
    goals, aux, contacts, pos = blank()
    contacts[5:30, COL["akita_black_bowl_1"]] = True
    goals[40, 3] = True  # LIBERO's rule: the first step where the goal holds ends the episode
    label = label_episode(goals[:41], aux[:41], contacts[:41], pos[:41], ref_task=3)
    assert label.code == "S" and label.ref_goal_step == 40 and label.first_contact == "akita_black_bowl_1"
    assert label.first_contact_role == "acted"


def test_other_task_completed_with_the_same_object():
    goals, aux, contacts, pos = blank()
    contacts[5:30, COL["akita_black_bowl_1"]] = True
    goals[35:, 4] = True  # asked for bowl on plate (3), bowl ended on the stove (4)
    label = label_episode(goals, aux, contacts, pos, ref_task=3)
    assert label.code == "A" and label.other_goals == (4,) and label.other_goal_shares_object is True


def test_other_task_completed_with_another_object():
    goals, aux, contacts, pos = blank()
    contacts[5:30, COL["wine_bottle_1"]] = True
    goals[-1, 7] = True  # only true at the very end still counts
    label = label_episode(goals, aux, contacts, pos, ref_task=3)
    assert label.code == "A" and label.other_goals == (7,) and label.other_goal_shares_object is False
    assert label.first_contact_role == "other"


def test_wrong_target_and_destination_first():
    goals, aux, contacts, pos = blank()
    contacts[5:30, COL["cream_cheese_1"]] = True
    assert label_episode(goals, aux, contacts, pos, ref_task=3).code == "B"
    contacts[:] = False
    contacts[5:30, COL["plate_1"]] = True  # the plate is where the bowl should go, not what to grasp
    label = label_episode(goals, aux, contacts, pos, ref_task=3)
    assert label.code == "B" and label.first_contact_role == "destination"


def test_right_target_not_completed():
    goals, aux, contacts, pos = blank()
    contacts[2:4, COL["plate_1"]] = True  # a brush shorter than five steps is ignored
    contacts[10:40, COL["akita_black_bowl_1"]] = True
    pos[20:, 0, 2] = 0.1
    goals[25:27, 4] = True  # a two-step blip of another goal is ignored
    label = label_episode(goals, aux, contacts, pos, ref_task=3)
    assert label.code == "C" and label.first_contact_step == 10 and label.moved == ("akita_black_bowl_1",)


def test_wrong_drawer():
    goals, aux, contacts, pos = blank()
    contacts[5:30, COL["wooden_cabinet_1"]] = True
    aux[20:, 0] = True  # top drawer opened, the instruction asked for the middle one (task 0)
    label = label_episode(goals, aux, contacts, pos, ref_task=0)
    assert label.code == "B" and any(f.startswith("wrong_drawer:open_top_drawer") for f in label.flags)
    aux[30:, 1] = True  # later the middle drawer opens too, without the goal: the target was right after all
    assert label_episode(goals, aux, contacts, pos, ref_task=0).code == "C"
    aux[:] = False
    aux[20:, 0] = True  # for task 1 the top drawer is the intended one
    assert label_episode(goals, aux, contacts, pos, ref_task=1).code == "C"


def test_no_contact_split_and_ties():
    goals, aux, contacts, pos = blank()
    eef = np.zeros((T, 3))
    label = label_episode(goals, aux, contacts, pos, ref_task=3, eef_pos=eef)
    assert label.code == "D" and "non_start" in label.flags
    eef[30:, 0] = 0.2
    assert "motion_without_contact" in label_episode(goals, aux, contacts, pos, ref_task=3, eef_pos=eef).flags
    contacts[5:30, COL["akita_black_bowl_1"]] = True
    contacts[5:30, COL["plate_1"]] = True
    label = label_episode(goals, aux, contacts, pos, ref_task=3)
    assert label.code == "U" and label.first_contact is None and label.flags[0].startswith("tied_first_contact")


def test_prompts_without_a_task():
    goals, aux, contacts, pos = blank()
    assert label_episode(goals, aux, contacts, pos, ref_task=None).code == "D"
    contacts[5:30, COL["flat_stove_1"]] = True
    assert label_episode(goals, aux, contacts, pos, ref_task=None).code == "T"
    goals[40:, 9] = True
    label = label_episode(goals, aux, contacts, pos, ref_task=None)
    assert label.code == "G" and label.other_goals == (9,)


def test_goal_true_at_start_is_flagged_and_ignored_for_other_tasks():
    goals, aux, contacts, pos = blank()
    goals[:, 2] = True
    contacts[5:30, COL["akita_black_bowl_1"]] = True
    label = label_episode(goals, aux, contacts, pos, ref_task=3)
    assert label.code == "C" and "goal2_true_at_start" in label.flags
    assert label_episode(goals, aux, contacts, pos, ref_task=2).code == "S"


def test_shape_checks():
    goals, aux, contacts, pos = blank()
    with pytest.raises(ValueError):
        label_episode(goals[:, :9], aux, contacts, pos, ref_task=3)
    with pytest.raises(ValueError):
        label_episode(goals, aux, contacts[:-1], pos, ref_task=3)
    row = label_episode(goals, aux, contacts, pos, ref_task=3).to_row()
    assert row["code"] == "D" and row["other_goals"] == "" and row["flags"] == ""
