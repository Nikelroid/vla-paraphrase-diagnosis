#!/usr/bin/env python
"""Training rewordings from two sources, for the step 6 "mix" arm. CPU only.

    python scripts/step6_mix_pool.py --libero-pro <LIBERO-PRO checkout>/libero_ood/ood_language.yaml \\
        --out results/step6/train_mix.json

Added on 2026-12-01, after the step 6 results were known, to test whether more varied training rewordings carry the
fix over to new wording. The pool keeps every LIBERO-Para training paraphrase of results/step6/train_paraphrases.json
(scripts/step6_pool.py) and adds the LIBERO-Goal rewordings of LIBERO-PRO (arXiv 2510.03827, file
libero_ood/ood_language.yaml of github.com/Zxy-MLlab/LIBERO-PRO, three per task), a second source by other authors.
Each LIBERO-PRO sentence is repeated so that it makes up about half of its task's list. A uniform draw in
scripts/finetune_oft_paraphrase.py then picks either source with about equal chance. A LIBERO-PRO sentence is dropped
when it equals a training instruction, a sentence of any plan in plans/ or a task-file wording, after lower-casing,
straight apostrophes and whitespace cleanup, so no test sentence is trained on. The output has the format of
train_paraphrases.json; a second file <out>_meta.json records the counts, the repeats and the dropped sentences.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import yaml

from vladiag.records import read_plan
from vladiag.tasks import BDDL_LANGUAGE, canonical_instructions

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(text: str) -> str:
    return " ".join(text.replace("’", "'").replace("‘", "'").lower().split()).rstrip(".")


def build_mix(pool: dict, pro: dict, banned: set) -> tuple:
    canon = {c.lower() for c in canonical_instructions()}
    mix, meta = {}, {"source": "LIBERO-PRO libero_ood/ood_language.yaml, key libero_goal", "tasks": {}}
    for key, sentences in pro.items():
        instruction = key.replace("_", " ").lower()
        if instruction not in pool or instruction not in canon:
            raise KeyError("LIBERO-PRO task %r is not a LIBERO-Goal training instruction" % key)
        kept = [s for s in sentences if norm(s) not in banned]
        dropped = [s for s in sentences if norm(s) in banned]
        para = list(pool[instruction])
        repeat = max(1, round(len(para) / len(kept))) if kept else 0
        mix[instruction] = para + [s for s in kept for _ in range(repeat)]
        meta["tasks"][instruction] = {"libero_para": len(para), "libero_pro_kept": kept, "libero_pro_dropped": dropped,
                                      "repeat": repeat, "share_libero_pro": round(len(kept) * repeat / len(mix[instruction]), 4)}  # fmt: skip
    missing = sorted(set(pool) - set(mix))
    if missing:
        raise KeyError("LIBERO-PRO has no rewordings for %s" % missing)
    return mix, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--libero-pro", required=True, help="libero_ood/ood_language.yaml of LIBERO-PRO")
    parser.add_argument("--pool", default=os.path.join(ROOT, "results", "step6", "train_paraphrases.json"))
    parser.add_argument("--plans", default=os.path.join(ROOT, "plans"))
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "step6", "train_mix.json"))
    args = parser.parse_args()
    with open(args.pool) as f:
        pool = json.load(f)
    with open(args.libero_pro) as f:
        pro = yaml.safe_load(f)["libero_goal"]
    banned = {norm(c) for c in canonical_instructions()} | {norm(t) for t in BDDL_LANGUAGE}
    for path in sorted(glob.glob(os.path.join(args.plans, "*.jsonl"))):
        banned |= {norm(s.instruction) for s in read_plan(path)}
    mix, meta = build_mix(pool, pro, banned)
    with open(args.out, "w") as f:
        json.dump(mix, f, indent=1, sort_keys=True)
    with open(args.out[: -len(".json")] + "_meta.json", "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
    for instruction, m in sorted(meta["tasks"].items()):
        print("%-45s LIBERO-Para %4d, LIBERO-PRO kept %d (x%d), dropped %d, share %.3f"
              % (instruction, m["libero_para"], len(m["libero_pro_kept"]), m["repeat"], len(m["libero_pro_dropped"]), m["share_libero_pro"]))  # fmt: skip
    print("wrote %s" % args.out)


if __name__ == "__main__":
    main()
