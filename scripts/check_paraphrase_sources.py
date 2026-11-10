#!/usr/bin/env python
"""Check that the committed plans, LIBERO-Para's metadata CSV and its BDDL files hold the same paraphrase strings.

    python scripts/check_paraphrase_sources.py --libero-para third_party/LIBERO-Para

The plans store the string from the CSV. LIBERO-Para's evaluation scripts read the string from the BDDL file. If the two
differ for any paraphrase, our episodes would not send what their benchmark sends, so this must report zero mismatches.
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

from vladiag.paraphrases import load_bddl_dir, load_metadata_csv
from vladiag.records import read_plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--libero-para", required=True, help="LIBERO-Para checkout")
    parser.add_argument("--plans", default="plans")
    args = parser.parse_args()

    csv_items = {p.pid: p for p in load_metadata_csv(os.path.join(args.libero_para, "metrics", "libero_para_metadata.csv"))}
    bddl_items = {p.pid: p for p in load_bddl_dir(os.path.join(args.libero_para, "libero", "libero", "bddl_files", "libero_para"))}
    print("csv rows: %d, bddl files: %d" % (len(csv_items), len(bddl_items)))

    problems = 0
    if set(csv_items) != set(bddl_items):
        problems += 1
        print("ids differ: %d only in csv, %d only in bddl" % (len(set(csv_items) - set(bddl_items)), len(set(bddl_items) - set(csv_items))))
    exact = sum(1 for pid in csv_items if pid in bddl_items and csv_items[pid].text == bddl_items[pid].text)
    loose = sum(1 for pid in csv_items if pid in bddl_items and csv_items[pid].text.lower() == bddl_items[pid].text.lower())
    print("identical strings: %d, identical ignoring case: %d" % (exact, loose))
    if exact != len(csv_items):
        problems += 1
        shown = 0
        for pid in sorted(csv_items):
            if pid in bddl_items and csv_items[pid].text != bddl_items[pid].text and shown < 5:
                print("  %s\n    csv : %r\n    bddl: %r" % (pid, csv_items[pid].text, bddl_items[pid].text))
                shown += 1

    for path in sorted(glob.glob(os.path.join(args.plans, "*.jsonl"))):
        bad = [s for s in read_plan(path) if s.condition in ("paraphrase", "replication") and bddl_items.get(s.source_pid) is not None and bddl_items[s.source_pid].text != s.instruction]
        print("%-28s %s" % (os.path.basename(path), "ok" if not bad else "%d strings differ from the BDDL files" % len(bad)))
        problems += bool(bad)

    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
