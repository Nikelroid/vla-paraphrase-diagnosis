#!/usr/bin/env python
"""Label every episode record under a run folder and print the summary tables. CPU only.

    python scripts/label_runs.py --run $VLADIAG_STORE/runs/oft_goal --out results/oft_goal

Writes labels.csv (one row per episode), success.csv (success per condition), shares.csv (behavior labels per
condition) and paired.json (exact paired comparisons against the canonical condition, with a bootstrap over
initial-state keys and Holm-adjusted p-values).

Episode weights come from the plan files, not from the records: a record reused from a nested plan (the pilot
episodes inside paraphrase_main) keeps the weight of the plan it was run under (see analysis.plan_weights).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

from vladiag import analysis
from vladiag.records import iter_records, read_plan
from vladiag.stats import holm
from vladiag.taxonomy import LABEL_NAMES

PLAN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plans")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="folder with episode records (searched recursively)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--plans", default=PLAN_DIR, help="folder with the plan files that give the episode weights")
    args = parser.parse_args()

    rows = [analysis.label_record(r) for r in iter_records(args.run)]
    rows = [r for r in rows if not r["condition"].startswith("smoke")]
    if not rows:
        raise SystemExit("no episode records under %s" % args.run)
    plans = {os.path.basename(p)[: -len(".jsonl")]: read_plan(p) for p in sorted(glob.glob(os.path.join(args.plans, "*.jsonl")))}
    if "paraphrase_ext" in plans:
        renamed = analysis.split_condition(rows, plans["paraphrase_ext"], "paraphrase_ext")
        if renamed:
            print("%d records of plan paraphrase_ext are reported as condition paraphrase_ext" % renamed)
    before = [r["weight"] for r in rows]
    source = analysis.plan_weights(rows, plans)
    print("episode weights per condition")
    for condition in sorted(source):
        idx = [i for i, r in enumerate(rows) if r["condition"] == condition]
        replaced = sum(1 for i in idx if abs(rows[i]["weight"] - before[i]) > 1e-12)
        origin = "plan %s" % source[condition] if source[condition] else "no plan with exactly these episodes, record weights kept"
        print("  %-16s %s, sum %.1f, %d record weights replaced" % (condition, origin, sum(rows[i]["weight"] for i in idx), replaced))
    os.makedirs(args.out, exist_ok=True)
    analysis.write_rows(os.path.join(args.out, "labels.csv"), rows)
    rows = analysis.read_rows(os.path.join(args.out, "labels.csv"))

    flagged = [r for r in rows if "mismatch" in r["flags"]]
    print("%d episodes, %d with a success or env_done mismatch flag" % (len(rows), len(flagged)))

    success = analysis.success_table(rows)
    analysis.write_rows(os.path.join(args.out, "success.csv"), success, fields=list(success[0].keys()) if success else ["condition"])
    print("\nsuccess per condition")
    for s in success:
        print("  %-16s %4d/%-4d = %.3f  (Wilson %.3f to %.3f)   weighted %.3f (%.3f to %.3f)" % (s["condition"], s["successes"], s["n"], s["rate"], s["lo"], s["hi"], s["weighted_rate"], s["weighted_lo"], s["weighted_hi"]))

    share_rows = []
    print("\nbehavior labels (failures only for conditions with a reference task)")
    for condition in sorted(set(r["condition"] for r in rows)):
        for s in analysis.label_shares(rows, condition):
            share_rows.append(dict(condition=condition, name=LABEL_NAMES.get(s["code"], s["code"]), **s))
        line = ", ".join("%s %d (%.0f%%)" % (s["code"], s["count"], 100 * s["share"]) for s in analysis.label_shares(rows, condition) if s["n"])
        print("  %-16s %s" % (condition, line or "no episodes"))
    analysis.write_rows(os.path.join(args.out, "shares.csv"), share_rows, fields=["condition", "code", "name", "count", "n", "share", "lo", "hi"])

    paired = {}
    conditions = set(r["condition"] for r in rows)
    if "canonical" in conditions:
        for other in sorted(conditions - {"canonical", "empty", "nonce", "counterfactual"}):
            paired["canonical_vs_" + other] = analysis.paired_success(rows, "canonical", other)
    if {"paraphrase", "canonicalized"} <= conditions:
        paired["canonicalized_vs_paraphrase"] = analysis.paired_success(rows, "canonicalized", "paraphrase", with_pid=True)
    for name, p in zip(list(paired), holm([t["p_mcnemar_exact"] for t in paired.values()])):
        paired[name]["p_holm"] = p
    with open(os.path.join(args.out, "paired.json"), "w") as f:
        json.dump(paired, f, indent=2)
        f.write("\n")
    for name, table in paired.items():
        interval = "%.3f to %.3f" % (table["diff_lo"], table["diff_hi"]) if table["diff_lo"] is not None else "none (one key per task)"
        print("\n%s: n=%d on %d keys, rates %.3f vs %.3f, only first %d, only second %d, exact p=%.2g (Holm %.2g), difference %.3f, key bootstrap %s" % (name, table["n"], table["keys"], table["rate_a"] or 0, table["rate_b"] or 0, table["only_a"], table["only_b"], table["p_mcnemar_exact"], table["p_holm"], table["diff_a_minus_b"] or 0, interval))
    print("\nwrote " + args.out)


if __name__ == "__main__":
    main()
