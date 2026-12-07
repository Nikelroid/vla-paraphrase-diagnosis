#!/usr/bin/env python
"""Checks added during the final review of the report on 2026-12-06, after all results (exploratory). CPU only.

    VLADIAG_STORE=... python scripts/review_checks.py --out results/review_checks.json

1. Probe baselines. The probe of scripts/probe_analysis.py (action positions) is refit and its matches with a completed
   task among the label A failures are compared with its own predictions shuffled over these failures (10,000 times),
   shuffled within the instructed task, and with a constant answer for every task.
2. Trajectory classes with comparable path lengths. The reference paths end at success, failed paths have 300 steps.
   The classes are recomputed with every failed path cut at step 90 (near the median success step, no label is used) and
   with label A paths cut at the step where the other task's goal starts to hold for five steps.
3. Evaluation paraphrases that equal a training paraphrase once case and punctuation are ignored.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import re

import numpy as np
from probe_analysis import fit_probe, goal_set, load_labels

from vladiag import trajlabels
from vladiag.records import load_record, read_plan, record_path

CODES, CLASSES, CUT = "ABCDU", ("near", "cross", "far"), 90


def ok(row) -> bool:
    return row["success"] in ("1", "True", "true")


def probe_baselines(store: str, repeats: int = 10000) -> dict:
    d, labels = np.load(store + "/probe/oft_goal/hidden.npz", allow_pickle=False), load_labels("results/oft_goal/labels.csv")
    cond, eid, ref, rng = d["condition"].astype(str), d["episode_id"].astype(str), d["ref_task"].astype(int), np.random.default_rng(645)
    train = np.flatnonzero(cond == "canonical")
    groups = {c: np.array([i for i in np.flatnonzero(cond == "paraphrase") if not ok(labels[eid[i]]) and labels[eid[i]]["code"] == c]) for c in "AC"}
    a, c = groups["A"], groups["C"]
    done = np.zeros((len(a), 10), bool)
    for k, i in enumerate(a):
        done[k, list(goal_set(labels[eid[i]]["other_goals"]))] = True
    out = {"n_A": len(a), "n_C": len(c), "constant_answer_matches": done.sum(0).tolist(), "layers": {}}
    feats, rows = d["action"].astype(np.float32), np.arange(len(a))
    for li, layer in enumerate(d["layers"].tolist()):
        if layer == 0:
            continue
        scaler, clf = fit_probe(feats[train, li], ref[train])
        pa, pc = clf.predict(scaler.transform(feats[a, li])), clf.predict(scaler.transform(feats[c, li]))
        hits = int(done[rows, pa].sum())
        over_all, within = [], []
        for _ in range(repeats):
            over_all.append(done[rows, rng.permutation(pa)].sum())
            q = pa.copy()
            for t in range(10):
                ix = np.flatnonzero(ref[a] == t)
                q[ix] = q[rng.permutation(ix)]
            within.append(done[rows, q].sum())
        out["layers"][layer] = {
            "A_completed": hits, "A_instructed": int((pa == ref[a]).sum()), "C_instructed": int((pc == ref[c]).sum()),
            "shuffled_mean": round(float(np.mean(over_all)), 1), "shuffled_max": int(max(over_all)), "shuffled_p": (1 + int(np.sum(np.array(over_all) >= hits))) / (repeats + 1),
            "shuffled_within_task_mean": round(float(np.mean(within)), 1), "shuffled_within_task_p": (1 + int(np.sum(np.array(within) >= hits))) / (repeats + 1),
        }  # fmt: skip
    return out


def other_goal_step(goals: np.ndarray, ref: int):
    """First step at which another task's goal starts to hold for five steps in a row."""
    best = None
    for t in range(goals.shape[1]):
        if t == ref or goals[0, t]:
            continue
        run = 0
        for k in range(len(goals)):
            run = run + 1 if goals[k, t] else 0
            if run == 5:
                best = k - 4 if best is None else min(best, k - 4)
                break
    return best


def path_lengths(store: str, name: str) -> dict:
    run, rows, paths = "%s/runs/%s" % (store, name), list(csv.DictReader(open("results/%s/labels.csv" % name))), {}
    for r in rows:
        if r["condition"] == "canonical" and ok(r):
            rec = load_record(record_path(run, r["episode_id"]))
            stop = rec["meta"].get("success_step") or len(rec["eef_pos"]) - 1
            paths.setdefault(int(r["ref_task"]), []).append(rec["eef_pos"][: stop + 1])
    env = trajlabels.build_envelopes(paths)
    tables = {k: collections.Counter() for k in ("full_path", "cut_at_step_%d" % CUT, "A_cut_at_other_goal")}
    for r in rows:
        if r["condition"] != "paraphrase" or ok(r):
            continue
        rec, ref, code = load_record(record_path(run, r["episode_id"])), int(r["ref_task"]), r["code"]
        path = rec["eef_pos"]
        step = other_goal_step(np.asarray(rec["goals"]).astype(bool), ref) if code == "A" else None
        full = trajlabels.classify(path, ref, env)[0]
        tables["full_path"][full, code] += 1
        tables["cut_at_step_%d" % CUT][trajlabels.classify(path[: CUT + 1], ref, env)[0], code] += 1
        tables["A_cut_at_other_goal"][full if step is None else trajlabels.classify(path[: step + 1], ref, env)[0], code] += 1
    out = {k: {c: {x: t[c, x] for x in CODES} for c in CLASSES} for k, t in tables.items()}
    out["median_success_step"] = float(np.median([len(p) - 1 for v in paths.values() for p in v]))
    return out


def pool_overlap() -> dict:
    def norm(text):
        return " ".join(re.sub(r"[^a-z0-9 ]", "", text.lower()).split())

    pool = {norm(t): t for texts in json.load(open("results/step6/train_paraphrases.json")).values() for t in texts}
    plans = ("paraphrase_pilot", "paraphrase_ext", "bddl_wording")
    return {p: [[s.instruction, pool[norm(s.instruction)]] for s in read_plan("plans/%s.jsonl" % p) if norm(s.instruction) in pool] for p in plans}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    store = os.environ["VLADIAG_STORE"]
    out = {"probe_openvla_oft": probe_baselines(store), "pool_overlap_ignoring_punctuation": pool_overlap(),
           "trajectory_classes": {m: path_lengths(store, m) for m in ("oft_goal", "pi05")}}  # fmt: skip
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
