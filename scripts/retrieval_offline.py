#!/usr/bin/env python
"""Offline accuracy of the nearest-instruction lookup on all LIBERO-Para paraphrases. CPU only, no simulator.

    python scripts/retrieval_offline.py --metadata third_party/LIBERO-Para/metrics/libero_para_metadata.csv
    python scripts/retrieval_offline.py --metadata ... --encoder hashing

Writes report.json (accuracy overall, per task, per paraphrase type, confusion matrix) and retrieval.csv (one row per
paraphrase) under <out>/<encoder name>/. retrieval.csv is the input of the canonicalized condition.
"""

from __future__ import annotations

import argparse
import json
import os
import re

from vladiag.analysis import write_rows
from vladiag.canonicalize import (
    DEFAULT_ENCODER,
    HashingEncoder,
    NearestInstruction,
    SentenceTransformerEncoder,
    retrieval_report,
    retrieval_rows,
)
from vladiag.paraphrases import load_metadata_csv
from vladiag.stats import wilson
from vladiag.tasks import canonical_instructions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", required=True, help="LIBERO-Para metrics/libero_para_metadata.csv")
    parser.add_argument("--encoder", default=DEFAULT_ENCODER, help='Sentence-Transformers model name, or "hashing"')
    parser.add_argument("--extra-candidates", default=None, help="text file with more candidate instructions, one per line")
    parser.add_argument("--out", default="results/retrieval")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    paraphrases = load_metadata_csv(args.metadata)
    candidates = canonical_instructions()
    if args.extra_candidates:
        with open(args.extra_candidates) as f:
            extra = [" ".join(line.lower().split()) for line in f if line.strip()]
        candidates += [c for c in extra if c not in candidates]

    encoder = HashingEncoder() if args.encoder == "hashing" else SentenceTransformerEncoder(args.encoder, device=args.device)
    index = NearestInstruction(encoder, candidates)
    lookup = index.lookup([p.text for p in paraphrases])
    report = retrieval_report(paraphrases, lookup, n_candidates=len(candidates))
    report["encoder"] = getattr(encoder, "name", args.encoder)
    report["n_candidates"] = len(candidates)
    report["accuracy_ci95"] = list(wilson(report["correct"], report["n"]))

    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", report["encoder"].split("/")[-1])
    if len(candidates) > 10:
        slug += "_%dway" % len(candidates)
    out_dir = os.path.join(args.out, slug)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    rows = retrieval_rows(paraphrases, lookup, candidates)
    write_rows(os.path.join(out_dir, "retrieval.csv"), rows, fields=list(rows[0].keys()))

    lo, hi = report["accuracy_ci95"]
    print("encoder: %s, candidates: %d" % (report["encoder"], len(candidates)))
    print("accuracy: %d / %d = %.4f (95%% Wilson %.4f to %.4f)" % (report["correct"], report["n"], report["accuracy"], lo, hi))
    for name in ("per_axis", "per_obj_type", "per_act_type", "per_task"):
        print(name + ": " + ", ".join("%s %.3f" % (k, v["accuracy"]) for k, v in report[name].items() if v["n"]))
    print("wrote " + out_dir)


if __name__ == "__main__":
    main()
