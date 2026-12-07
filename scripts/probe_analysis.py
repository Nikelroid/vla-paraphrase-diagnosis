#!/usr/bin/env python
"""Which task do OpenVLA-OFT's hidden states point to when a reworded instruction fails? CPU only.

    python scripts/probe_analysis.py --hidden $VLADIAG_STORE/probe/oft_goal/hidden.npz \\
        --labels results/oft_goal/labels.csv --out results/probe/oft_goal

Added on 2026-12-02, after the main results (exploratory). Input is the output of scripts/probe_hidden.py. For each
layer and span (prompt tokens, action positions), a linear probe (multinomial logistic regression on standardized
features) is fit on the 500 training-instruction episodes with their task as the class. Its accuracy there is measured
by 5-fold cross-validation grouped by initial state. The probe fit on all 500 then reads the reworded episodes and the
empty-prompt episodes. For each reworded failure that completed another task (label A), the probe's task is compared
with the instructed task and with the task the robot completed (other_goals; a set such as 4|9 counts as a match when
the probe's task is in it). A nearest-centroid reading (cosine similarity to the mean of each task's training-instruction
episodes) is reported next to it as a check that does not depend on the probe's fit. The probe shows what is linearly
readable in the hidden states, not what the model uses.
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler


def load_labels(path: str) -> dict:
    with open(path, newline="") as f:
        return {r["episode_id"]: r for r in csv.DictReader(f)}


def goal_set(text: str) -> set:
    return {int(x) for x in text.split("|") if x.strip() != ""}


def fit_probe(x, y, c=0.05, seed=645):
    scaler = StandardScaler().fit(x)
    clf = LogisticRegression(C=c, max_iter=3000, random_state=seed).fit(scaler.transform(x), y)
    return scaler, clf


def readings(x_train, y_train, groups, x_test, c=0.05):
    """Probe accuracy on the training instructions (grouped CV), and the probe's and the centroid's task for x_test."""
    cv_hits = 0
    for tr, te in GroupKFold(n_splits=5).split(x_train, y_train, groups):
        scaler, clf = fit_probe(x_train[tr], y_train[tr], c)
        cv_hits += int((clf.predict(scaler.transform(x_train[te])) == y_train[te]).sum())
    scaler, clf = fit_probe(x_train, y_train, c)
    probe = clf.predict(scaler.transform(x_test))
    cent = np.stack([x_train[y_train == k].mean(0) for k in range(10)])
    cent = cent / np.linalg.norm(cent, axis=1, keepdims=True)
    xt = x_test / np.linalg.norm(x_test, axis=1, keepdims=True)
    centroid = np.argmax(xt @ cent.T, axis=1)
    return cv_hits / len(y_train), probe, centroid


def summarize(pred, rows, labels):
    """Shares of the instructed task and of the completed task among the probe's readings, by outcome label."""
    out = {}
    groups = {"success": [], "A": [], "B": [], "C": [], "D": []}
    for i, r in enumerate(rows):
        lab = labels[r["episode_id"]]
        key = "success" if lab["success"] in ("1", "True", "true") else lab["code"]
        if key in groups:
            groups[key].append(i)
    for key, idx in groups.items():
        if not idx:
            continue
        instructed = sum(int(pred[i] == rows[i]["ref_task"]) for i in idx)
        entry = {"n": len(idx), "instructed": instructed, "instructed_share": round(instructed / len(idx), 4)}
        if key == "A":
            done = sum(int(pred[i] in goal_set(labels[rows[i]["episode_id"]]["other_goals"])) for i in idx)
            entry.update(completed=done, completed_share=round(done / len(idx), 4),
                         neither=len(idx) - instructed - done, neither_share=round((len(idx) - instructed - done) / len(idx), 4))  # fmt: skip
        out[key] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hidden", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--c", type=float, default=0.05, help="inverse L2 strength of the probe")
    args = parser.parse_args()
    d = np.load(args.hidden, allow_pickle=False)
    labels = load_labels(args.labels)
    cond = d["condition"].astype(str)
    eid = d["episode_id"].astype(str)
    ref = d["ref_task"].astype(int)
    init_idx = d["init_idx"].astype(int)
    tr = np.flatnonzero(cond == "canonical")
    para = [i for i in np.flatnonzero(cond == "paraphrase") if eid[i] in labels]
    empty = [i for i in np.flatnonzero(cond == "empty") if eid[i] in labels]
    rows_para = [{"episode_id": eid[i], "ref_task": int(ref[i])} for i in para]
    result = {"episodes": {"canonical": len(tr), "paraphrase": len(para), "empty": len(empty)}, "c": args.c,
              "layers": d["layers"].tolist(), "spans": {}}  # fmt: skip
    for span in ("prompt", "action"):
        feats = d[span].astype(np.float32)
        per_layer = []
        for li, layer in enumerate(d["layers"].tolist()):
            x_tr, y_tr = feats[tr, li], ref[tr]
            test_idx = para + empty
            cv, probe, centroid = readings(x_tr, y_tr, init_idx[tr], feats[test_idx, li], args.c)
            pp, cp = probe[: len(para)], centroid[: len(para)]
            pe, ce = probe[len(para) :], centroid[len(para) :]
            entry = {"layer": layer, "canonical_cv_accuracy": round(cv, 4),
                     "probe": summarize(pp, rows_para, labels), "centroid": summarize(cp, rows_para, labels)}  # fmt: skip
            # empty prompt: does the probe's task match a task the robot completed (G episodes)?
            hits_p = hits_c = n_g = 0
            for j, i in enumerate(empty):
                goals = goal_set(labels[eid[i]]["other_goals"])
                if goals:
                    n_g += 1
                    hits_p += int(pe[j] in goals)
                    hits_c += int(ce[j] in goals)
            entry["empty"] = {"n_completed_some_task": n_g, "probe_matches_completed": hits_p, "centroid_matches_completed": hits_c,
                              "probe_task_counts": np.bincount(pe, minlength=10).tolist()}  # fmt: skip
            per_layer.append(entry)
            a = entry["probe"].get("A", {})
            print("%-6s layer %2d  cv %.3f | success->instructed %.3f | A: instructed %.3f completed %.3f | centroid A: instructed %.3f completed %.3f"
                  % (span, layer, cv, entry["probe"]["success"]["instructed_share"], a.get("instructed_share", float("nan")), a.get("completed_share", float("nan")),
                     entry["centroid"]["A"]["instructed_share"], entry["centroid"]["A"]["completed_share"]), flush=True)  # fmt: skip
        result["spans"][span] = per_layer
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "probe.json"), "w") as f:
        json.dump(result, f, indent=1)
    print("wrote %s" % os.path.join(args.out, "probe.json"))


if __name__ == "__main__":
    main()
