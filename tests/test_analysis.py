import pytest

from vladiag import analysis
from vladiag.records import EpisodeSpec


def _spec(episode_id, weight):
    return EpisodeSpec(episode_id=episode_id, condition="p", init_task=0, init_idx=0, ref_task=0, instruction="x", weight=weight)


def test_plan_weights_take_the_plan_of_the_whole_condition():
    pilot = [_spec("p/a", 3.0)]
    main = [_spec("p/a", 1.0), _spec("p/b", 1.0), _spec("p/c", 1.0)]
    plans = {"pilot": pilot, "main": main}
    # p/a was run under the pilot plan and reused by the main plan, so its record carries the pilot weight
    rows = [
        {"condition": "p", "episode_id": "p/a", "weight": 3.0},
        {"condition": "p", "episode_id": "p/b", "weight": 1.0},
        {"condition": "p", "episode_id": "p/c", "weight": 1.0},
        {"condition": "q", "episode_id": "q/a", "weight": 2.0},
    ]
    assert analysis.plan_weights(rows, plans) == {"p": "main", "q": None}
    assert [r["weight"] for r in rows] == [1.0, 1.0, 1.0, 2.0]
    only_pilot = [{"condition": "p", "episode_id": "p/a", "weight": 7.0}]
    assert analysis.plan_weights(only_pilot, plans) == {"p": "pilot"} and only_pilot[0]["weight"] == 3.0
    with pytest.raises(ValueError):
        analysis.plan_weights(only_pilot, {"pilot": pilot, "copy": [_spec("p/a", 2.0)]})


def test_extension_plan_is_its_own_condition():
    main = [_spec("p/a", 2.0), _spec("p/b", 2.0)]
    ext = [_spec("p/c", 4.0)]
    rows = [{"condition": "p", "episode_id": e, "weight": 9.0} for e in ("p/a", "p/b", "p/c")]
    assert analysis.split_condition(rows, ext, "p_ext") == 1
    assert [r["condition"] for r in rows] == ["p", "p", "p_ext"]
    # without the split, condition p would hold p/a, p/b and p/c, which no plan matches
    assert analysis.plan_weights(rows, {"main": main, "ext": ext}) == {"p": "main", "p_ext": "ext"}
    assert [r["weight"] for r in rows] == [2.0, 2.0, 4.0]


def _row(condition, key, task, success, pid=""):
    return {"condition": condition, "episode_id": "%s/%s__%s" % (condition, key, pid), "init_key": key,
            "init_task": task, "success": success, "source_pid": pid}  # fmt: skip


def test_paired_success_counts_keys_and_bootstraps_them():
    rows = []
    for t in range(2):
        for i in range(4):
            key = "t%d_i%02d" % (t, i)
            rows.append(_row("canonical", key, t, 1))
            for j in range(3):
                rows.append(_row("paraphrase", key, t, int(j == 0 and i % 2 == 0), pid="p%d" % j))
    out = analysis.paired_success(rows, "canonical", "paraphrase")
    assert (out["n"], out["keys"], out["both"], out["only_a"], out["only_b"]) == (24, 8, 4, 20, 0)
    assert out["diff_lo"] <= out["diff_a_minus_b"] <= out["diff_hi"]
    assert 2 / 3 <= out["diff_lo"] and out["diff_hi"] <= 1.0

    # one key per task, as in the replication pilot: resampling cannot show the variation between keys
    first = [r for r in rows if r["init_key"].endswith("i00")]
    out = analysis.paired_success(first, "canonical", "paraphrase")
    assert (out["n"], out["keys"], out["diff_lo"], out["diff_hi"]) == (6, 2, None, None)

    lookup = [_row("canonicalized", r["init_key"], r["init_task"], 1, pid=r["source_pid"]) for r in rows if r["condition"] == "paraphrase"]
    out = analysis.paired_success(rows + lookup, "canonicalized", "paraphrase", with_pid=True)
    assert (out["n"], out["keys"], out["only_a"], out["only_b"]) == (24, 8, 20, 0)
