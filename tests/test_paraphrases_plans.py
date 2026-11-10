import collections

import pytest

from vladiag import plans
from vladiag.controls import counterfactual_task, nonce_prompt
from vladiag.paraphrases import assign_init_states, by_stratum, load_metadata_csv, stratified_order, stratified_sample
from vladiag.records import read_plan, shard, write_plan
from vladiag.tasks import BDDL_REWORDED_TASKS, TASKS


def test_load_metadata(metadata_csv):
    items = load_metadata_csv(metadata_csv)
    assert len(items) == 10 * 13
    assert [p.pid for p in items] == sorted(p.pid for p in items)
    strata = by_stratum(items)
    assert len(strata) == 10 * 4
    assert sorted(set(len(g) for g in strata.values())) == [1, 4]
    first = [p for p in items if p.pid == "comp_lexical+pragmatical_addition_deletion+hint_eval3_ver2"][0]
    assert first.text == "Could you put the bowl on the plate now2?" and first.eval_id == 3
    assert first.key.obj_type == "addition_deletion" and first.key.act_type == "hint"


def test_load_metadata_rejects_wrong_original(tmp_path, metadata_csv):
    text = open(metadata_csv).read()
    assert ",turn on the stove,0.8" in text
    text = text.replace(",turn on the stove,0.8", ",turn on the oven,0.8", 1)
    bad = tmp_path / "bad.csv"
    bad.write_text(text)
    with pytest.raises(ValueError):
        load_metadata_csv(str(bad))


def test_stratified_sampling_is_nested_and_deterministic(metadata_csv):
    items = load_metadata_csv(metadata_csv)
    one = {p.pid for p in stratified_sample(items, 1, seed=7)}
    three = {p.pid for p in stratified_sample(items, 3, seed=7)}
    assert one < three and len(one) == 40 and len(three) == 30 * 3 + 10
    assert one == {p.pid for p in stratified_sample(list(reversed(items)), 1, seed=7)}
    assert one != {p.pid for p in stratified_sample(items, 1, seed=8)}
    order = stratified_order(items, seed=7)
    assert all(sorted(p.pid for p in group) == [p.pid for p in by_stratum(items)[s]] for s, group in order.items())


def test_init_assignment_is_balanced(metadata_csv):
    items = load_metadata_csv(metadata_csv)
    sample = stratified_sample(items, 3, seed=1)
    assignment = assign_init_states(sample, n_init=5, seed=1)
    for t in TASKS:
        used = collections.Counter(assignment[p.pid][0] for p in sample if p.eval_id == t.eval_id)
        assert set(used) == set(range(5)) and max(used.values()) - min(used.values()) <= 1


def test_plans(metadata_csv, tmp_path):
    items = load_metadata_csv(metadata_csv)
    canonical = plans.canonical_plan()
    assert len(canonical) == 500 and all(s.instruction == TASKS[s.init_task].instruction for s in canonical)

    pilot = plans.paraphrase_plan(items, draws=(1,), seed=3)
    main = plans.paraphrase_plan(items, draws=(1, 2, 3), seed=3)
    ext = plans.paraphrase_plan(items, draws=(4,), seed=3)
    assert {s.episode_id for s in pilot} <= {s.episode_id for s in main}
    assert not {s.source_pid for s in ext} & {s.source_pid for s in main}
    assert len(pilot) == 40 and len(main) == 100 and len(ext) == 30
    assert abs(sum(s.weight for s in main) - len(items)) < 1e-9, "weights add up to the full benchmark"
    assert all(s.ref_task == s.init_task and 0 <= s.init_idx < 50 for s in main)

    replication = plans.paraphrase_plan(items, draws=(1,), seed=3, fixed_init=0, condition="replication")
    assert {s.source_pid for s in replication} == {s.source_pid for s in pilot}
    assert all(s.init_idx == 0 and s.condition == "replication" for s in replication)

    retrieved = {s.source_pid: (s.ref_task if i % 4 else (s.ref_task + 1) % 10) for i, s in enumerate(main)}
    canonicalized = plans.canonicalized_plan(main, retrieved)
    assert len(canonicalized) == len(main)
    for c, m in zip(canonicalized, main):
        assert (c.init_task, c.init_idx, c.ref_task, c.source_pid) == (m.init_task, m.init_idx, m.ref_task, m.source_pid)
        assert c.instruction == TASKS[retrieved[m.source_pid]].instruction
    assert sum("correct=0" in c.note for c in canonicalized) == 25

    assert all(s.instruction == "" and s.ref_task is None for s in plans.empty_plan())
    counterfactual = plans.counterfactual_plan()
    assert all(s.ref_task != s.init_task and s.instruction == TASKS[s.ref_task].instruction for s in counterfactual)
    pairs = collections.Counter((s.init_task, s.ref_task) for s in counterfactual)
    assert len(pairs) == 90 and set(pairs.values()) <= {5, 6}
    assert all(s.instruction[0].isupper() and s.instruction.lower() == TASKS[s.ref_task].instruction for s in plans.case_plan())
    assert len(plans.bddl_wording_plan()) == 50 * len(BDDL_REWORDED_TASKS)

    path = str(tmp_path / "plans" / "main.jsonl")
    assert write_plan(path, main) == 100
    loaded = read_plan(path)
    assert loaded == sorted(main, key=lambda s: s.episode_id)
    shards = [shard(loaded, i, 7) for i in range(7)]
    assert sorted(s.episode_id for part in shards for s in part) == [s.episode_id for s in loaded]
    with pytest.raises(ValueError):
        write_plan(path, main + main[:1])


def test_nonce_prompts():
    reference = "open the top drawer and put the bowl inside"
    a, b = nonce_prompt(reference, seed=1), nonce_prompt(reference, seed=1)
    assert a == b != nonce_prompt(reference, seed=2)
    assert [len(w) for w in a.split()] == [max(2, len(w)) for w in reference.split()]
    scene_words = set(" ".join(t.instruction for t in TASKS).split())
    for seed in range(200):
        assert not set(nonce_prompt(reference, seed=seed).split()) & scene_words
    exact = nonce_prompt(reference, seed=5, count_tokens=lambda s: len(s.replace(" ", "")) // 3)
    assert len(exact.replace(" ", "")) // 3 == len(reference.replace(" ", "")) // 3
    nonce = plans.nonce_plan(seed=9, n_init=2)
    assert len(nonce) == 20 and len({s.instruction for s in nonce}) == 20


def test_counterfactual_rotation():
    for t in range(10):
        targets = [counterfactual_task(t, i) for i in range(50)]
        assert t not in targets and len(set(targets)) == 9
