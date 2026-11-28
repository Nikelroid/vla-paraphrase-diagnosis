#!/usr/bin/env python
"""Exploratory checks, added on 2026-11-28 after the results were seen. Report them as exploratory. CPU only.

    python scripts/exploratory_checks.py --run $VLADIAG_STORE/runs/oft_goal --labels results/oft_goal/labels.csv \
        --out results/oft_goal/exploratory.json

1. Wrong task or default. For each A failure of the paraphrase condition, the goals it completed are compared with
   the goals completed by the empty and the nonce episode on the same initial-state key, and with the task that the
   sentence encoder retrieved for the paraphrase (note of plans/canonicalized_main.jsonl). As a placebo, the same
   goals are compared with the empty and nonce episodes on the other keys of the same task.
2. Weighted label shares among the paraphrase failures and the weighted success rate, with a bootstrap over
   initial-state keys within tasks, so that all episodes of one key stay together.
3. Trajectory classes of the successful paraphrase episodes, with the envelopes of scripts/traj_labels.py. The path
   ends at the success step, as the reference paths do. A sound rule should call most of them Near-GT. The full
   recorded path (with the 20 steps after success) is classified as well.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter, defaultdict

import numpy as np

from vladiag import analysis, trajlabels
from vladiag.records import load_record, read_plan, record_path
from vladiag.stats import bootstrap_ci, share_table
from vladiag.taxonomy import FAILURE_ORDER

PLAN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plans")


def goal_set(row):
    return frozenset(int(g) for g in row["other_goals"].split("|") if g != "")


def default_and_retrieval(rows, retrieved):
    """Check 1."""
    empty = {r["init_key"]: goal_set(r) for r in rows if r["condition"] == "empty"}
    nonce = {r["init_key"]: goal_set(r) for r in rows if r["condition"] == "nonce"}
    keys_of_task = defaultdict(list)
    for key in empty:
        keys_of_task[int(key[1 : key.index("_")])].append(key)
    a_rows = [r for r in rows if r["condition"] == "paraphrase" and r["code"] == "A"]
    out = {"a_failures": len(a_rows), "empty_keys": len(empty), "nonce_keys": len(nonce)}
    tests = {
        "empty_same": lambda g, k: g == empty[k],
        "empty_overlap": lambda g, k: bool(g & empty[k]),
        "nonce_same": lambda g, k: g == nonce[k],
        "nonce_overlap": lambda g, k: bool(g & nonce[k]),
        "either_same": lambda g, k: g == empty[k] or g == nonce[k],
    }
    for name, test in tests.items():
        same_key = sum(test(goal_set(r), r["init_key"]) for r in a_rows)
        placebo = []
        for r in a_rows:
            others = [k for k in keys_of_task[r["init_task"]] if k != r["init_key"] and k in nonce]
            placebo.append(np.mean([test(goal_set(r), k) for k in others]))
        out[name] = {"same_key": same_key, "placebo_other_keys": float(np.sum(placebo))}

    cross = Counter()
    for r in a_rows:
        ref, got = int(r["ref_task"]), retrieved[r["source_pid"]]
        lookup = "lookup_right" if got == ref else ("lookup_did" if got in goal_set(r) else "lookup_other")
        cross[(lookup, "default_same" if tests["either_same"](goal_set(r), r["init_key"]) else "default_other")] += 1
    out["lookup_by_default"] = {"%s,%s" % k: v for k, v in sorted(cross.items())}
    wrong = [r for r in rows if r["condition"] == "paraphrase" and retrieved[r["source_pid"]] != int(r["ref_task"])]
    out["paraphrases_with_wrong_lookup"] = {
        "episodes": len(wrong),
        "success": sum(r["success"] for r in wrong),
        "a_with_retrieved_goal": sum(r["code"] == "A" and retrieved[r["source_pid"]] in goal_set(r) for r in wrong),
        "a_retrieved_goal_only": sum(r["code"] == "A" and goal_set(r) == {retrieved[r["source_pid"]]} for r in wrong),
        "codes": dict(Counter(r["code"] for r in wrong)),
    }
    out["a_goal_sets"] = {"|".join(map(str, sorted(g))): n for g, n in Counter(goal_set(r) for r in a_rows).most_common(8)}
    return out


def key_bootstrap(rows, n_boot=2000, seed=0):
    """Check 2."""
    para = [r for r in rows if r["condition"] == "paraphrase"]
    keys = sorted({r["init_key"] for r in para})
    pos = {k: i for i, k in enumerate(keys)}
    task = [None] * len(keys)
    w_all, w_success, w_fail = np.zeros(len(keys)), np.zeros(len(keys)), np.zeros(len(keys))
    w_code = {c: np.zeros(len(keys)) for c in FAILURE_ORDER}
    for r in para:
        i = pos[r["init_key"]]
        task[i] = r["init_task"]
        w_all[i] += r["weight"]
        w_success[i] += r["weight"] * r["success"]
        if r["code"] != "S":
            w_fail[i] += r["weight"]
            w_code[r["code"]][i] += r["weight"]

    def ci(num, den):
        return bootstrap_ci(len(keys), lambda idx: float(num[idx].sum() / den[idx].sum()), n_boot=n_boot, seed=seed, strata=task)

    unweighted = {s["code"]: s for s in share_table([r["code"] for r in para if r["code"] != "S"], FAILURE_ORDER)}
    out = {"episodes": len(para), "keys": len(keys), "weight_sum": float(w_all.sum())}
    out["success"] = {"weighted": float(w_success.sum() / w_all.sum()), "key_ci": ci(w_success, w_all)}
    out["shares"] = {}
    for c in FAILURE_ORDER:
        out["shares"][c] = {
            "count": unweighted[c]["count"], "unweighted": unweighted[c]["share"],
            "wilson": (unweighted[c]["lo"], unweighted[c]["hi"]),
            "weighted": float(w_code[c].sum() / w_fail.sum()), "key_ci": ci(w_code[c], w_fail),
        }  # fmt: skip
    return out


def success_trajectories(run, rows):
    """Check 3."""
    success_paths = {}
    for r in rows:
        if r["condition"] == "canonical" and r["success"]:
            record = load_record(record_path(run, r["episode_id"]))
            stop = record["meta"].get("success_step") or len(record["eef_pos"]) - 1
            success_paths.setdefault(int(r["ref_task"]), []).append(record["eef_pos"][: stop + 1])
    envelopes = trajlabels.build_envelopes(success_paths)
    counts = {"cut": Counter(), "full": Counter()}
    by_task = {"cut": defaultdict(Counter), "full": defaultdict(Counter)}
    ratio = []
    for r in rows:
        if r["condition"] != "paraphrase" or not r["success"]:
            continue
        ref = int(r["ref_task"])
        record = load_record(record_path(run, r["episode_id"]))
        stop = record["meta"].get("success_step") or len(record["eef_pos"]) - 1
        for name, path in (("cut", record["eef_pos"][: stop + 1]), ("full", record["eef_pos"])):
            kind, _, dist = trajlabels.classify(path, ref, envelopes)
            counts[name][kind] += 1
            by_task[name][ref][kind] += 1
            if name == "cut":
                ratio.append(dist[ref] / envelopes[ref]["tau"])
    return {
        "successes": sum(counts["cut"].values()),
        "tau": {t: e["tau"] for t, e in envelopes.items()},
        "classes_cut_at_success": dict(counts["cut"]),
        "classes_full_path": dict(counts["full"]),
        "by_task_cut": {t: dict(c) for t, c in sorted(by_task["cut"].items())},
        "dtw_over_tau_cut": {q: float(np.quantile(ratio, q)) for q in (0.5, 0.9, 0.99)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="run folder with the episode records")
    parser.add_argument("--labels", required=True, help="labels.csv of that run")
    parser.add_argument("--out", required=True, help="output json")
    parser.add_argument("--plans", default=PLAN_DIR)
    args = parser.parse_args()

    rows = analysis.read_rows(args.labels)
    plans = {os.path.basename(p)[: -len(".jsonl")]: read_plan(p) for p in sorted(glob.glob(os.path.join(args.plans, "*.jsonl")))}
    analysis.plan_weights(rows, plans)
    retrieved = {}
    for s in plans["canonicalized_main"]:
        note = dict(part.split("=") for part in s.note.split(";"))
        retrieved[s.source_pid] = int(note["retrieved"])

    result = {
        "check1_default_and_retrieval": default_and_retrieval(rows, retrieved),
        "check2_key_bootstrap": key_bootstrap(rows),
        "check3_success_trajectories": success_trajectories(args.run, rows),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps(result, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
