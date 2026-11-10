#!/usr/bin/env python
"""Label every episode record under a run folder and print the summary tables. CPU only.

    python scripts/label_runs.py --run $VLADIAG_STORE/runs/oft_goal --out results/oft_goal

Writes labels.csv (one row per episode), success.csv (success per condition), shares.csv (behavior labels per
condition) and paired.json (exact paired comparisons against the canonical condition).
"""

from __future__ import annotations

import argparse
import json
import os

from vladiag import analysis
from vladiag.records import iter_records
from vladiag.taxonomy import LABEL_NAMES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="folder with episode records (searched recursively)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    rows = [analysis.label_record(r) for r in iter_records(args.run)]
    rows = [r for r in rows if not r["condition"].startswith("smoke")]
    if not rows:
        raise SystemExit("no episode records under %s" % args.run)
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
    with open(os.path.join(args.out, "paired.json"), "w") as f:
        json.dump(paired, f, indent=2)
        f.write("\n")
    for name, table in paired.items():
        print("\n%s: n=%d, rates %.3f vs %.3f, only first %d, only second %d, exact p=%.2g" % (name, table["n"], table["rate_a"] or 0, table["rate_b"] or 0, table["only_a"], table["only_b"], table["p_mcnemar_exact"]))
    print("\nwrote " + args.out)


if __name__ == "__main__":
    main()
