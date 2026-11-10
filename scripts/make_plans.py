#!/usr/bin/env python
"""Write the episode plans of every condition to plans/.

The committed plan files are the reference. Run this again only to add a plan (for example the canonicalized condition
once a retrieval file exists), and check with `git diff plans/` that the existing files did not change.

    python scripts/make_plans.py --metadata third_party/LIBERO-Para/metrics/libero_para_metadata.csv
    python scripts/make_plans.py --metadata ... --retrieval results/retrieval/all-mpnet-base-v2/retrieval.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

from vladiag import plans
from vladiag.paraphrases import load_metadata_csv
from vladiag.records import read_plan, write_plan

SEED = 645


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", required=True, help="LIBERO-Para metrics/libero_para_metadata.csv")
    parser.add_argument("--out", default="plans")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--retrieval", default=None, help="retrieval.csv from scripts/retrieval_offline.py")
    args = parser.parse_args()

    paraphrases = load_metadata_csv(args.metadata)
    with open(args.metadata, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()

    built = {
        "canonical": plans.canonical_plan(),
        "paraphrase_pilot": plans.paraphrase_plan(paraphrases, draws=(1,), seed=args.seed),
        "paraphrase_main": plans.paraphrase_plan(paraphrases, draws=(1, 2, 3), seed=args.seed),
        "paraphrase_ext": plans.paraphrase_plan(paraphrases, draws=(4,), seed=args.seed),
        "replication_pilot": plans.paraphrase_plan(
            paraphrases, draws=(1,), seed=args.seed, fixed_init=0, condition="replication"
        ),
        "empty": plans.empty_plan(),
        "nonce": plans.nonce_plan(seed=args.seed),
        "counterfactual": plans.counterfactual_plan(),
        "case": plans.case_plan(),
        "bddl_wording": plans.bddl_wording_plan(),
    }
    if args.retrieval:
        with open(args.retrieval, newline="") as f:
            retrieved = {row["pid"]: int(row["retrieved"]) for row in csv.DictReader(f)}
        built["canonicalized_main"] = plans.canonicalized_plan(built["paraphrase_main"], retrieved)

    # The pilot must be a subset of the main plan, with the same initial states.
    main_ids = {s.episode_id for s in built["paraphrase_main"]}
    assert all(s.episode_id in main_ids for s in built["paraphrase_pilot"]), "pilot is not nested in main"

    manifest = {"seed": args.seed, "metadata_sha256": digest, "n_paraphrases": len(paraphrases), "plans": {}}
    manifest_path = os.path.join(args.out, "MANIFEST.json")
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest["plans"] = json.load(f).get("plans", {})
    for name, specs in built.items():
        path = os.path.join(args.out, name + ".jsonl")
        n = write_plan(path, specs)
        with open(path, "rb") as f:
            manifest["plans"][name] = {"episodes": n, "sha256": hashlib.sha256(f.read()).hexdigest()}
        print("%-20s %5d episodes" % (name, n))
        assert len(read_plan(path)) == n
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
