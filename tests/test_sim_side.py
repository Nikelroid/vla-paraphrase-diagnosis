"""Probe, rollout, record and analysis logic against the fake environment of conftest.py (no simulator needed)."""

import os
import pickle
import zipfile

import numpy as np
import pytest

from vladiag import analysis, audit, trajlabels
from vladiag.initstates import load_init_states
from vladiag.policies import make_policy
from vladiag.probes import SceneProbe
from vladiag.protocol import fixture_seed
from vladiag.records import EpisodeSpec, done_ids, iter_records, load_record, save_record
from vladiag.rollout import run_episode
from vladiag.tasks import CONTACT_OBJECTS

COL = {name: i for i, name in enumerate(CONTACT_OBJECTS)}
STATE = np.arange(79, dtype=float)


def spec(condition="canonical", init_task=3, init_idx=4, ref_task=3, instruction="put the bowl on the plate", pid=None):
    return EpisodeSpec("%s/t%d_i%02d%s" % (condition, init_task, init_idx, "__" + pid if pid else ""),
                       condition, init_task, init_idx, ref_task, instruction, pid)  # fmt: skip


def test_probe_maps_and_self_check(fake_env):
    env = fake_env(env_task=3)
    env.seed(0)
    env.reset()
    env.set_init_state(STATE)
    probe = SceneProbe(env)
    report = probe.self_check()
    assert report["env_task"] == 3 and report["gripper_geoms"] == 1 and report["arm_geoms"] == 1
    assert report["geoms_per_object"]["wooden_cabinet_1"] == 2, "the drawer body belongs to the cabinet"
    assert all(n >= 1 for n in report["geoms_per_object"].values())
    assert report["joints"] == ["cabinet_top_joint", "stove_knob_joint"]
    assert probe.goals().shape == (10,) and not probe.goals().any()


def test_success_episode(fake_env):
    script = {
        3: [("touch", "akita_black_bowl_1"), ("eef", [0.1, 0, 0])],
        12: [("move", "akita_black_bowl_1", [0.0, 0.1, 0.05])],
        20: [("goal", 3, True)],
    }
    env = fake_env(env_task=3, script=script)
    arrays, meta = run_episode(env, make_policy("zero"), spec(), STATE)
    assert meta["success"] and meta["steps"] == 20 and meta["env_done_mismatch"] == 0
    assert env.seeds == [fixture_seed(3, 4)] and meta["fixture_seed"] == fixture_seed(3, 4)
    assert arrays["goals"].shape == (21, 10) and arrays["actions"].shape == (20, 7)
    assert arrays["sim_states"].shape == (21, 79) and arrays["fixture_pos"].shape == (3, 3)
    assert arrays["chunk_starts"].tolist() == [0, 8, 16]
    assert arrays["contacts"][:, COL["akita_black_bowl_1"]].tolist() == [False] * 3 + [True] * 18
    assert not arrays["goals"][:20, 3].any() and arrays["goals"][20, 3]


def test_post_success_steps_show_whether_the_goal_holds(fake_env):
    script = {3: [("touch", "akita_black_bowl_1")], 20: [("goal", 3, True)], 26: [("goal", 3, False)]}
    arrays, meta = run_episode(fake_env(env_task=3, script=script), make_policy("zero"), spec(), STATE, post_success_steps=10)
    assert meta["success"] and meta["success_step"] == 20 and meta["steps"] == 30 and meta["goal_held"] is False
    assert arrays["goals"].shape[0] == 31 and arrays["goals"][20:26, 3].all() and not arrays["goals"][26:, 3].any()
    assert analysis.label_record({"spec": spec(), "meta": meta, **arrays})["code"] == "S"
    arrays, meta = run_episode(fake_env(env_task=3, script={300: [("goal", 3, True)]}), make_policy("zero"), spec(), STATE, post_success_steps=5)
    assert meta["success_step"] == 300 and meta["steps"] == 305 and meta["goal_held"] is True
    arrays, meta = run_episode(fake_env(env_task=3), make_policy("zero"), spec(), STATE, post_success_steps=5)
    assert not meta["success"] and meta["steps"] == 300 and meta["goal_held"] is None


def test_counterfactual_runs_past_the_environment_goal(fake_env, tmp_path):
    # Initial states and environment of task 3, instruction of task 9. The robot does task 3 anyway.
    script = {4: [("touch", "akita_black_bowl_1")], 15: [("goal", 3, True)]}
    env = fake_env(env_task=3, script=script)
    s = spec("counterfactual", 3, 7, 9, "turn on the stove")
    arrays, meta = run_episode(env, make_policy("zero"), s, STATE, max_steps=40)
    assert not meta["success"] and meta["steps"] == 40, "the episode must not stop on the environment's own goal"
    assert arrays["env_done"][14:].all() and meta["env_done_mismatch"] == 0

    path = save_record(str(tmp_path), s, arrays, meta)
    assert os.path.basename(path) == "t3_i07.npz" and done_ids(str(tmp_path)) == {s.episode_id}
    record = load_record(path)
    assert record["spec"] == s and record["meta"]["steps"] == 40 and record["goals"].dtype == bool
    row = analysis.label_record(record)
    assert row["code"] == "A" and row["other_goals"] == "3" and row["first_contact"] == "akita_black_bowl_1"
    assert row["first_contact_role"] == "other" and row["success"] == 0 and row["flags"] == ""


def test_touch_through_child_body_and_arm_contact(fake_env):
    script = {2: [("touch", "wooden_cabinet_1_cabinet_top"), ("arm_touch", "plate_1")], 9: [("aux", 0, True)]}
    env = fake_env(env_task=0, script=script)
    arrays, meta = run_episode(env, make_policy("zero"), spec("paraphrase", 0, 1, 0, "pull out the middle tray", "act_pragmatical_hint_eval0_ver1"), STATE, max_steps=30)
    assert arrays["contacts"][2:, COL["wooden_cabinet_1"]].all() and not arrays["contacts"][:, COL["plate_1"]].any()
    assert arrays["arm_contacts"][2:, COL["plate_1"]].all()
    assert arrays["aux"][9:, 0].all() and not arrays["aux"][:9, 0].any()
    row = analysis.label_record({"spec": spec("paraphrase", 0, 1, 0, "x", "act_pragmatical_hint_eval0_ver1"), "meta": meta, **arrays})
    assert row["code"] == "B" and "wrong_drawer" in row["flags"] and row["act_type"] == "hint" and row["axis"] == "act"


def test_random_policy_is_reproducible(fake_env):
    a = run_episode(fake_env(env_task=3), make_policy("random", seed=1), spec(), STATE, max_steps=16)[0]["actions"]
    b = run_episode(fake_env(env_task=3), make_policy("random", seed=1), spec(), STATE, max_steps=16)[0]["actions"]
    c = run_episode(fake_env(env_task=3), make_policy("random", seed=2), spec(), STATE, max_steps=16)[0]["actions"]
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.abs(a[:, :6]).max() <= 0.6 and set(np.unique(a[:, 6]).tolist()) <= {-1.0, 1.0}
    with pytest.raises(ValueError):
        make_policy("nope")


def test_record_requires_core_arrays(tmp_path):
    with pytest.raises(ValueError):
        save_record(str(tmp_path), spec(), {"actions": np.zeros((1, 7))}, {})


def _fake_init_file(path, payload):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", payload)
        archive.writestr("archive/version", "3\n")


def test_init_state_reader_is_safe(tmp_path):
    states = np.random.RandomState(0).rand(50, 79)
    good = str(tmp_path / "good.pruned_init")
    _fake_init_file(good, pickle.dumps(states, protocol=2))
    assert np.array_equal(load_init_states(good), states)

    class Evil:
        def __reduce__(self):
            return (os.system, ("echo should-never-run",))

    bad = str(tmp_path / "bad.pruned_init")
    _fake_init_file(bad, pickle.dumps(Evil(), protocol=2))
    with pytest.raises(pickle.UnpicklingError):
        load_init_states(bad)


def _rows(fake_env, tmp_path):
    """A few episodes in two conditions, saved and labeled, for the table functions."""
    out = str(tmp_path / "run")
    outcomes = {0: 20, 1: 20, 2: None, 3: 20}  # init index -> step of success under the canonical instruction
    for i, step in outcomes.items():
        script = {3: [("touch", "akita_black_bowl_1")]}
        if step:
            script[step] = [("goal", 3, True)]
        s = spec("canonical", 3, i)
        arrays, meta = run_episode(fake_env(env_task=3, script=script), make_policy("zero"), s, STATE, max_steps=30)
        save_record(out, s, arrays, meta)
    para = {0: ("goal", 3), 1: ("goal", 4), 2: ("touch", "wine_bottle_1"), 3: None}
    for i, what in para.items():
        script = {}
        if what and what[0] == "goal":
            script = {3: [("touch", "akita_black_bowl_1")], 18: [("goal", what[1], True)]}
        elif what:
            script = {3: [("touch", what[1])]}
        s = spec("paraphrase", 3, i, 3, "set the bowl onto the dish", "obj_lexical_same_polarity_habitual_eval3_ver%d" % i)
        arrays, meta = run_episode(fake_env(env_task=3, script=script), make_policy("zero"), s, STATE, max_steps=30)
        save_record(out, s, arrays, meta)
    return out, [analysis.label_record(r) for r in iter_records(out)]


def test_tables(fake_env, tmp_path):
    out, rows = _rows(fake_env, tmp_path)
    assert len(rows) == 8 and sorted(r["code"] for r in rows if r["condition"] == "paraphrase") == ["A", "B", "D", "S"]
    csv_path = os.path.join(out, "labels.csv")
    assert analysis.write_rows(csv_path, rows) == 8
    rows = analysis.read_rows(csv_path)

    table = {r["condition"]: r for r in analysis.success_table(rows, n_boot=50)}
    assert table["canonical"]["successes"] == 3 and table["canonical"]["rate"] == 0.75
    assert table["paraphrase"]["rate"] == 0.25 and table["paraphrase"]["weighted_rate"] == 0.25

    shares = {r["code"]: r["count"] for r in analysis.label_shares(rows, "paraphrase")}
    assert shares == {"A": 1, "B": 1, "C": 0, "D": 1, "U": 0}
    paired = analysis.paired_success(rows, "canonical", "paraphrase")
    assert (paired["n"], paired["both"], paired["only_a"], paired["only_b"], paired["neither"]) == (4, 1, 2, 0, 1)
    assert analysis.cross_tab(rows, "obj_type", "code", condition="paraphrase") == {"same_polarity_habitual": {"S": 1, "A": 1, "B": 1, "D": 1}}


def test_audit(fake_env, tmp_path):
    rows = []
    for i in range(60):
        task_id = 1 if i % 3 == 0 else 4
        rows.append({"episode_id": "e%03d" % i, "ref_task": task_id, "success": int(i % 2 == 0), "instruction": "x"})
    sample = audit.draw_audit_sample(rows, n_success=10, n_failure=10, focus_task=1, focus_share=0.3, seed=1)
    assert len(sample) == 20 and len({s["clip_id"] for s in sample}) == 20
    counts = {}
    for s in sample:
        counts[s["stratum"]] = counts.get(s["stratum"], 0) + 1
    assert counts == {"success/focus": 3, "success/other": 7, "failure/focus": 3, "failure/other": 7}
    assert {s["stratum"]: s["population"] for s in sample} == {"success/focus": 10, "success/other": 20, "failure/focus": 10, "failure/other": 20}

    sheet, key = str(tmp_path / "sheet.csv"), str(tmp_path / "key.csv")
    audit.write_audit_files(sample, sheet, key)
    sheet_rows, key_rows = audit.read_csv(sheet), audit.read_csv(key)
    assert "checker_success" not in sheet_rows[0] and "episode_id" not in sheet_rows[0], "the sheet must stay blind"
    truth = {k["clip_id"]: k for k in key_rows}
    for r in sheet_rows:  # the human agrees with the checker except on one focus-task success
        r["human_label"] = "yes" if truth[r["clip_id"]]["checker_success"] == "1" else "no"
    wrong = [r for r in sheet_rows if truth[r["clip_id"]]["stratum"] == "success/focus"][0]
    wrong["human_label"] = "no"
    report = audit.score_audit(key_rows, sheet_rows, n_boot=200)
    assert report["strata"]["success/focus"]["checker_errors"] == 1 and report["strata"]["failure/other"]["checker_errors"] == 0
    assert report["recall"] == 1.0
    assert report["precision"] == pytest.approx((10 * 2 / 3 + 20) / 30)
    assert report["precision_ci"][0] <= report["precision"] <= report["precision_ci"][1]
    sheet_rows[0]["human_label"] = "maybe"
    with pytest.raises(ValueError):
        audit.score_audit(key_rows, sheet_rows)
    assert audit.agreement(["yes", "no", "yes", "no"], ["yes", "no", "no", "no"]) == {"n": 4, "agreement": 0.75, "kappa": 0.5}


def test_trajectory_classes():
    t = np.linspace(0, 1, 80)[:, None]
    to_plate, to_stove = np.array([0.3, 0.0, 0.1]), np.array([0.0, 0.4, 0.1])
    rng = np.random.RandomState(0)
    success = {
        3: [t * to_plate + rng.normal(0, 0.003, (80, 3)) for _ in range(8)],
        4: [t[:60] * to_stove + rng.normal(0, 0.003, (60, 3)) for _ in range(8)],
    }
    envelopes = trajlabels.build_envelopes(success)
    assert set(envelopes) == {3, 4} and 0 < envelopes[3]["tau"] < 0.02
    assert trajlabels.resample(success[4][0]).shape == (50, 3)
    assert trajlabels.dtw(envelopes[3]["reference"], envelopes[3]["reference"]) == 0.0
    near = t * to_plate + rng.normal(0, 0.002, (80, 3))
    assert trajlabels.classify(near, 3, envelopes)[0] == "near"
    # A failed "bowl on the plate" episode whose path is the path of the stove task.
    kind, other, _ = trajlabels.classify(t[:60] * to_stove + rng.normal(0, 0.002, (60, 3)), 3, envelopes)
    assert (kind, other) == ("cross", 4)
    assert trajlabels.classify(t * np.array([-0.3, -0.3, 0.3]), 3, envelopes)[0] == "far"
    with pytest.raises(KeyError):
        trajlabels.classify(near, 7, envelopes)
