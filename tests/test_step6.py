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
