#!/usr/bin/env python
"""Training paraphrases for step 6: every LIBERO-Para paraphrase that no test plan uses. CPU only.

    python scripts/step6_pool.py --out results/step6/train_paraphrases.json

The pool holds the paraphrases that are in neither plans/paraphrase_main.jsonl nor plans/paraphrase_ext.jsonl, so no
test sentence is ever trained on. The texts are the 4,092 LIBERO-Para strings as results/retrieval/all-mpnet-base-v2/
retrieval.csv stores them. The keys are the training instructions in lower case, which is how the OpenVLA-OFT trainer
reads the instruction of a demonstration.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter

from vladiag.records import read_plan
from vladiag.tasks import canonical_instructions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_pool(retrieval_csv: str, plan_files) -> dict:
    with open(retrieval_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    specs = [s for path in plan_files for s in read_plan(path)]
    used = {s.source_pid for s in specs}
    known = {r["pid"] for r in rows}
    if not used <= known:
        raise ValueError("%d planned paraphrases are missing from %s" % (len(used - known), retrieval_csv))

    def norm(text):
        return " ".join(text.lower().split())

    # LIBERO-Para repeats some sentences under different ids, so a sentence is excluded by its text, not only its id.
    test_texts = {norm(s.instruction) for s in specs}
    canon = canonical_instructions()
    pool = {c.lower(): [] for c in canon}
    seen = set()
    for r in sorted(rows, key=lambda r: r["pid"]):
        key = (int(r["eval_id"]), norm(r["text"]))
        if r["pid"] in used or key[1] in test_texts or key in seen:
            continue
        seen.add(key)
        pool[canon[key[0]].lower()].append(r["text"])
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--retrieval", default=os.path.join(ROOT, "results", "retrieval", "all-mpnet-base-v2", "retrieval.csv"))
    args = parser.parse_args()
    plans = [os.path.join(ROOT, "plans", name + ".jsonl") for name in ("paraphrase_main", "paraphrase_ext")]
    pool = build_pool(args.retrieval, plans)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(pool, f, indent=1, sort_keys=True)
        f.write("\n")
    sizes = Counter({k: len(v) for k, v in pool.items()})
    print("wrote %d paraphrases for %d training instructions to %s" % (sum(sizes.values()), len(pool), args.out))
    for k in sorted(pool):
        print("  %4d  %s" % (sizes[k], k))


if __name__ == "__main__":
    main()
