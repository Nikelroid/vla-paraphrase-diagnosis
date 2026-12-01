import csv
import importlib.util
import json
import os
import random

import pytest

from vladiag.records import EpisodeSpec, write_plan

SCRIPTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPTS, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_swap_instruction():
    swap = _load("finetune_oft_paraphrase").swap_instruction
    pool = {"turn on the stove": ["Switch the stove on", "Start the hob"]}
    rng = random.Random(0)
    assert all(swap("turn on the stove", pool, 1.0, rng) in pool["turn on the stove"] for _ in range(50))
    assert all(swap("turn on the stove", pool, 0.0, rng) == "turn on the stove" for _ in range(50))
    shown = [swap("turn on the stove", pool, 0.5, random.Random(1)) for _ in range(1)]
    assert shown[0] in pool["turn on the stove"] + ["turn on the stove"]
    with pytest.raises(KeyError):
        swap("open the oven", pool, 1.0, rng)


def test_pool_excludes_planned_ids_and_their_texts(tmp_path):
    build_pool = _load("step6_pool").build_pool
    rows = [
        {"pid": "a_eval9_ver0", "eval_id": "9", "text": "Switch the stove on"},  # planned for testing
        {"pid": "b_eval9_ver1", "eval_id": "9", "text": "switch the stove on"},  # same text under another id
        {"pid": "c_eval9_ver2", "eval_id": "9", "text": "Start the hob"},
        {"pid": "d_eval9_ver3", "eval_id": "9", "text": "Start  the hob"},  # repeat of a pool sentence
        {"pid": "e_eval0_ver0", "eval_id": "0", "text": "Pull out the middle drawer"},
    ]
    path = tmp_path / "retrieval.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pid", "eval_id", "text"])
        writer.writeheader()
        writer.writerows(rows)
    plan = tmp_path / "plan.jsonl"
    write_plan(str(plan), [EpisodeSpec(episode_id="paraphrase/t9_i00__a_eval9_ver0", condition="paraphrase", init_task=9, init_idx=0,
                                       ref_task=9, instruction="Switch the stove on", source_pid="a_eval9_ver0")])  # fmt: skip
    pool = build_pool(str(path), [str(plan)])
    assert pool["turn on the stove"] == ["Start the hob"]
    assert pool["open the middle drawer of the cabinet"] == ["Pull out the middle drawer"]
    assert len(pool) == 10 and json.dumps(pool)


def _labels(condition, episode_id, key, task, success, code, pid=""):
    return dict(condition=condition, episode_id=episode_id, init_key=key, init_task=task, ref_task=str(task), source_pid=pid, weight=1.0, success=int(success), code=code)


def test_step6_compare_pairs_the_same_episodes():
    compare = _load("step6_compare").compare
    base, aug, ctrl = [], [], []
    for i in range(20):
        key, task, pid = "t%d_i%02d" % (i % 2, i), i % 2, "p%d" % i
        eid = "paraphrase/%s__%s" % (key, pid)
        base.append(_labels("paraphrase", eid, key, task, i < 10, "S" if i < 10 else "A", pid))
        aug.append(_labels("paraphrase", eid, key, task, i < 18, "S" if i < 18 else "C", pid))
        ctrl.append(_labels("paraphrase", eid, key, task, i < 10, "S" if i < 10 else "A", pid))
        for rows in (base, aug, ctrl):
            rows.append(_labels("canonical", "canonical/" + key, key, task, True, "S"))
    base.append(_labels("paraphrase", "paraphrase/t0_i99__x", "t0_i99", 0, False, "A", "x"))  # not run by the arms
    out = compare(base, {"aug": aug, "ctrl": ctrl})
    assert out["episodes"] == {"paraphrase": 20, "paraphrase_ext": 0, "canonical": 20, "bddl_wording": 0}
    t = out["paired"]["aug:paraphrase_vs_ctrl:paraphrase"]
    assert (t["n"], t["only_a"], t["only_b"]) == (20, 8, 0)
    assert out["transitions"]["paraphrase"]["aug"]["A"] == {"S": 8, "A": 0, "B": 0, "C": 2, "D": 0, "U": 0}
    assert out["paired"]["ctrl:paraphrase_vs_base:paraphrase"]["only_a"] == 0
    assert all("p_holm" in t for t in out["paired"].values())
    assert {s["condition"] for s in out["success"]} == {m + ":" + c for m in ("base", "aug", "ctrl") for c in ("paraphrase", "canonical")}



def test_step6_compare_extension_set_and_weights():
    compare = _load("step6_compare").compare
    base, aug, ctrl = [], [], []
    for i in range(8):
        key, task = "t%d_i%02d" % (i % 2, i), i % 2
        for cond, pid in (("paraphrase", "p%d" % i), ("paraphrase_ext", "q%d" % i)):
            eid = "paraphrase/%s__%s" % (key, pid)  # both plans store the condition name paraphrase
            for rows, ok, w in ((base, i < 2, 5.0 if i == 0 else 1.0), (aug, i < 6, 1.0 + i), (ctrl, i < 4, 1.0 + i)):
                rows.append(dict(_labels(cond, eid, key, task, ok, "S" if ok else "A", pid), weight=w))
    out = compare(base, {"aug": aug, "ctrl": ctrl})
    assert out["episodes"] == {"paraphrase": 8, "paraphrase_ext": 8, "canonical": 0, "bddl_wording": 0}
    t = out["paired"]["aug:paraphrase_ext_vs_ctrl:paraphrase_ext"]
    assert (t["n"], t["only_a"], t["only_b"]) == (8, 2, 0)
    succ = {s["condition"]: s for s in out["success"]}
    # the released checkpoint's rows take the arms' weights: its successes i = 0 and 1 weigh 1 and 2 of 36
    assert succ["base:paraphrase"]["weighted_rate"] == pytest.approx(3 / 36)
    assert set(out["transitions"]) == {"paraphrase", "paraphrase_ext", "bddl_wording"}
    assert out["transitions"]["paraphrase_ext"]["aug"]["A"]["S"] == 4


def test_step6_added_condition_keeps_the_fixed_family():
    compare = _load("step6_compare").compare
    rows = {m: [] for m in ("base", "aug", "ctrl")}
    for i in range(16):
        key, task, pid = "t%d_i%02d" % (i % 2, i), i % 2, "p%d" % i
        for m, ok in (("base", i < 8), ("aug", i < 14), ("ctrl", i < 7)):
            rows[m].append(_labels("paraphrase", "paraphrase/%s__%s" % (key, pid), key, task, ok, "S" if ok else "A", pid))
    fixed = compare(rows["base"], {"aug": rows["aug"], "ctrl": rows["ctrl"]})
    for i in range(10):
        key, task = "t%d_i%02d" % (i % 2, i), i % 2
        for m, ok in (("base", i < 5), ("aug", i < 9), ("ctrl", i < 4)):
            rows[m].append(_labels("bddl_wording", "bddl_wording/" + key, key, task, ok, "S" if ok else "B"))
    both = compare(rows["base"], {"aug": rows["aug"], "ctrl": rows["ctrl"]})
    assert {k: v["p_holm"] for k, v in both["paired"].items()} == {k: v["p_holm"] for k, v in fixed["paired"].items()}
    assert fixed["paired_added"] == {} and both["episodes"]["bddl_wording"] == 10
    t = both["paired_added"]["aug:bddl_wording_vs_ctrl:bddl_wording"]
    assert (t["n"], t["only_a"], t["only_b"]) == (10, 5, 0) and "p_holm" in t
    assert both["transitions"]["bddl_wording"]["aug"]["B"]["S"] == 4

def test_step6_tables_from_compare(tmp_path):
    compare, tables = _load("step6_compare").compare, _load("make_tables")
    rows = {m: [] for m in ("base", "aug", "ctrl")}
    for i in range(12):
        key, pid = "t%d_i%02d" % (i % 3, i), "p%d" % i
        for m, ok in (("base", i < 6), ("aug", i < 11), ("ctrl", i < 7)):
            rows[m].append(_labels("paraphrase", "paraphrase/%s__%s" % (key, pid), key, i % 3, ok, "S" if ok else "A", pid))
            rows[m].append(_labels("canonical", "canonical/" + key, key, i % 3, True, "S"))
    out = compare(rows["base"], {"aug": rows["aug"], "ctrl": rows["ctrl"]})
    (tmp_path / "results" / "step6").mkdir(parents=True)
    (tmp_path / "results" / "step6" / "compare.json").write_text(json.dumps(out))
    tables.ROOT = str(tmp_path)
    tables.step6_table(str(tmp_path))
    text = (tmp_path / "step6.tex").read_text()
    assert "Augmentation (paraphrases) & 100.0 [75.8, 100.0] & 91.7" in text and text.count("\\\\") == 5
    assert "augmentation vs control" in (tmp_path / "step6_paired.tex").read_text()
