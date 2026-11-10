#!/usr/bin/env python
"""Trajectory-based failure classes (Near-GT, Cross-NearGT, Far-GT) next to the state-based labels. CPU only.

    python scripts/traj_labels.py --run $VLADIAG_STORE/runs/oft_goal --labels results/oft_goal/labels.csv --out results/oft_goal

The reference paths come from the successful canonical episodes. Every failed episode of --condition is classified by
DTW distance as in LIBERO-Para and CALVIN-Para, and the result is cross-tabulated with our labels. This tests whether a
far trajectory means that the robot acted on another task.
"""

from __future__ import annotations

import argparse
import json
import os

from vladiag import trajlabels
from vladiag.analysis import read_rows, write_rows
from vladiag.records import load_record, record_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--reference", default="canonical")
    parser.add_argument("--condition", default="paraphrase")
    args = parser.parse_args()

    rows = read_rows(args.labels)
    success_paths = {}
    for r in rows:
        if r["condition"] == args.reference and r["success"]:
            record = load_record(record_path(args.run, r["episode_id"]))
            stop = record["meta"].get("success_step") or len(record["eef_pos"]) - 1
            success_paths.setdefault(int(r["ref_task"]), []).append(record["eef_pos"][: stop + 1])
    envelopes = trajlabels.build_envelopes(success_paths)
    print("envelopes: " + ", ".join("task %d tau %.4f (n=%d)" % (t, e["tau"], e["n"]) for t, e in envelopes.items()))

    out_rows, table = [], {}
    for r in rows:
        if r["condition"] != args.condition or r["success"] or r["ref_task"] == "":
            continue
        ref = int(r["ref_task"])
        if ref not in envelopes:
            continue
        record = load_record(record_path(args.run, r["episode_id"]))
        kind, other, distances = trajlabels.classify(record["eef_pos"], ref, envelopes)
        out_rows.append({
            "episode_id": r["episode_id"], "ref_task": ref, "state_label": r["code"], "traj_label": kind,
            "traj_other_task": "" if other is None else other, "state_other_goals": r["other_goals"],
            "dtw_ref": "%.5f" % distances[ref], "tau_ref": "%.5f" % envelopes[ref]["tau"],
        })  # fmt: skip
        table.setdefault(kind, {}).setdefault(r["code"], 0)
        table[kind][r["code"]] += 1

    os.makedirs(args.out, exist_ok=True)
    if out_rows:
        write_rows(os.path.join(args.out, "traj_labels.csv"), out_rows, fields=list(out_rows[0].keys()))
    with open(os.path.join(args.out, "traj_vs_state.json"), "w") as f:
        json.dump(table, f, indent=2, sort_keys=True)
        f.write("\n")
    print("failed %s episodes: %d" % (args.condition, len(out_rows)))
    for kind in ("near", "cross", "far"):
        print("  %-5s %s" % (kind, json.dumps(table.get(kind, {}), sort_keys=True)))


if __name__ == "__main__":
    main()
