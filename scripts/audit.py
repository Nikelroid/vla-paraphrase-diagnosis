#!/usr/bin/env python
"""Audit of LIBERO's success check: draw the sample, then score the filled sheet. CPU only.

    python scripts/audit.py sample --labels results/oft_goal/labels.csv --out audit/oft_goal
    (render the clips with scripts/render_clips.py --key audit/oft_goal/key.csv, then fill human_label in sheet.csv)
    python scripts/audit.py score --dir audit/oft_goal
    python scripts/audit.py agree --first audit/oft_goal/sheet.csv --second audit/oft_goal/sheet_week2.csv

The sheet holds only the clip id and the instruction. Do not open key.csv before the sheet is complete.
"""

from __future__ import annotations

import argparse
import json
import os

from vladiag import audit
from vladiag.analysis import read_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample")
    p.add_argument("--labels", required=True, help="labels.csv from scripts/label_runs.py")
    p.add_argument("--out", required=True)
    p.add_argument("--conditions", default="canonical,paraphrase", help="conditions to sample from")
    p.add_argument("--n-success", type=int, default=100)
    p.add_argument("--n-failure", type=int, default=100)
    p.add_argument("--focus-task", type=int, default=1)
    p.add_argument("--focus-share", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=645)
    p = sub.add_parser("score")
    p.add_argument("--dir", required=True)
    p = sub.add_parser("agree")
    p.add_argument("--first", required=True)
    p.add_argument("--second", required=True)
    args = parser.parse_args()

    if args.command == "sample":
        wanted = set(args.conditions.split(","))
        rows = [r for r in read_rows(args.labels) if r["condition"] in wanted]
        sample = audit.draw_audit_sample(rows, args.n_success, args.n_failure, args.focus_task, args.focus_share, args.seed)
        audit.write_audit_files(sample, os.path.join(args.out, "sheet.csv"), os.path.join(args.out, "key.csv"))
        print("wrote %d clips to %s (question: %s)" % (len(sample), args.out, audit.QUESTION))
    elif args.command == "score":
        report = audit.score_audit(audit.read_csv(os.path.join(args.dir, "key.csv")), audit.read_csv(os.path.join(args.dir, "sheet.csv")))
        with open(os.path.join(args.dir, "audit_report.json"), "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        print(json.dumps(report, indent=2))
    else:
        first = {r["clip_id"]: r["human_label"] for r in audit.read_csv(args.first)}
        second = {r["clip_id"]: r["human_label"] for r in audit.read_csv(args.second) if r["human_label"].strip()}
        shared = sorted(set(first) & set(second))
        print(json.dumps(audit.agreement([first[c] for c in shared], [second[c] for c in shared]), indent=2))


if __name__ == "__main__":
    main()
