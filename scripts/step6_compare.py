#!/usr/bin/env python
"""Compare the two step 6 arms with each other and with the released OpenVLA-OFT checkpoint. CPU only.

    python scripts/step6_compare.py --base results/oft_goal/labels.csv \
        --arm aug=results/step6/oft_aug/labels.csv --arm ctrl=results/step6/oft_ctrl/labels.csv \
        --out results/step6/compare.json

The comparisons were fixed on 2026-11-28, before any step 6 episode ran:
- Each arm runs the paraphrase pilot (430 episodes, none of their paraphrases is in the training pool) and the 500
  training-instruction episodes. Episodes pair on the initial-state key and the paraphrase id, so a pair is the same
  episode under two models. The released checkpoint contributes its episodes with the same ids.
- Comparisons per condition: augmentation against control (the main test) and each arm against the released
  checkpoint. Exact McNemar test, Holm over all comparisons, and the success difference with a 95% bootstrap
  interval over initial-state keys within tasks (PROTOCOL.md section 9).
- Success per model and condition with Wilson intervals and the weighted rate (plan weights).
- Behavior labels of the failures per model, and for the paraphrase episodes a transition table from the label
  under the released checkpoint to the label under each arm.
Added on 2026-11-29, before any step 6 episode ran: both arms also run plans/paraphrase_ext.jsonl (429 episodes, none of
their paraphrases is in the training pool), reported as condition paraphrase_ext (scripts/label_runs.py), with the same
three comparisons in the same Holm family. Every model's episodes carry the weights of the plans the arms ran, because the
released checkpoint ran the pilot episodes under paraphrase_main, whose weights differ.
Added on 2026-11-30, after the results above were known: both arms also run plans/bddl_wording.jsonl (250 episodes, the
wording inside the LIBERO task files), a rewording from another source than the training pool. Its three comparisons form
their own Holm family ("paired_added"), so the fixed family ("paired") does not change.
Added on 2026-12-05, after all OpenVLA-OFT results: the same comparisons for the two pi0.5 arms (scripts/openpi_step6.py)
with --base results/pi05/labels.csv, --arm aug=results/step6/pi05_aug/labels.csv, --arm ctrl=results/step6/pi05_ctrl/labels.csv
and --out results/step6/compare_pi05.json. These arms ran only the pilot and the task-file wording, so each Holm family
holds the three comparisons of one plan.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Sequence

from vladiag import analysis
from vladiag.stats import holm

CONDITIONS = ("paraphrase", "paraphrase_ext", "canonical")  # fixed before any step 6 episode ran
PARAPHRASES = ("paraphrase", "paraphrase_ext")
ADDED = ("bddl_wording",)  # added after the results of CONDITIONS were known, separate Holm family
CODES = ("S", "A", "B", "C", "D", "U")


def tagged(rows: Sequence[Dict], model: str, ids: set) -> List[Dict]:
    """Copies of the rows of CONDITIONS and ADDED whose episode is in `ids`, with the condition renamed to model:condition."""
    out = []
    for r in rows:
        if r["condition"] in CONDITIONS + ADDED and r["episode_id"] in ids:
            out.append(dict(r, condition="%s:%s" % (model, r["condition"])))
    return out


def transitions(rows: Sequence[Dict], before: str, after: str) -> Dict[str, Dict[str, int]]:
    """Counts of (label under `before`, label under `after`) over episodes present in both conditions."""
    first = {r["episode_id"]: r["code"] for r in rows if r["condition"] == before}
    table = {a: {b: 0 for b in CODES} for a in CODES}
    for r in rows:
        if r["condition"] == after and r["episode_id"] in first:
            table[first[r["episode_id"]]][r["code"]] += 1
    return table


def family(rows: Sequence[Dict], conditions: Sequence[str], models: Sequence[str], main: Sequence[str]) -> Dict:
    """Per condition: the two main arms against each other and each model against the released checkpoint, with Holm
    over all comparisons of this family."""
    pairs = []
    for cond in conditions:
        pairs.append(("%s:%s" % (main[0], cond), "%s:%s" % (main[1], cond)))
        pairs += [("%s:%s" % (model, cond), "base:%s" % cond) for model in models]
    paired = {}
    for a, b in pairs:
        table = analysis.paired_success(rows, a, b, with_pid=True)
        if table["n"]:
            paired["%s_vs_%s" % (a, b)] = table
    for name, p in zip(list(paired), holm([t["p_mcnemar_exact"] for t in paired.values()])):
        paired[name]["p_holm"] = p
    return paired


def compare(base: Sequence[Dict], arms: Dict[str, Sequence[Dict]], main: Sequence[str] = ("aug", "ctrl")) -> Dict:
    ids = set.intersection(*[{r["episode_id"] for r in rows if r["condition"] in CONDITIONS + ADDED} for rows in arms.values()])
    first = next(iter(arms.values()))
    weight = {r["episode_id"]: r["weight"] for r in first if r["episode_id"] in ids}
    rows = tagged(base, "base", ids)
    for model, arm_rows in arms.items():
        rows += tagged(arm_rows, model, ids)
    for r in rows:
        r["weight"] = weight[r["episode_id"]]
    out = {"episodes": {c: sum(1 for r in first if r["condition"] == c and r["episode_id"] in ids) for c in CONDITIONS + ADDED}}
    out["success"] = analysis.success_table(rows)
    out["shares"] = {c: analysis.label_shares(rows, c) for c in sorted(set(r["condition"] for r in rows))}

    out["paired"] = family(rows, CONDITIONS, list(arms), main)
    out["paired_added"] = family(rows, ADDED, list(arms), main)
    out["transitions"] = {c: {model: transitions(rows, "base:" + c, "%s:%s" % (model, c)) for model in arms} for c in PARAPHRASES + ADDED}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True, help="labels.csv of the released checkpoint (results/oft_goal)")
    parser.add_argument("--arm", action="append", required=True, help="name=labels.csv, once per arm")
    parser.add_argument("--out", required=True)
    parser.add_argument("--main", default="aug,ctrl", help="the two arms compared head to head (added 2026-12-02 for the mix arm)")
    args = parser.parse_args()
    arms = {}
    for item in args.arm:
        name, path = item.split("=", 1)
        arms[name] = analysis.read_rows(path)
    result = compare(analysis.read_rows(args.base), arms, main=tuple(args.main.split(",")))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    print("paired episodes per condition: %s" % result["episodes"])
    for s in result["success"]:
        print("  %-18s %4d/%-4d = %.3f (Wilson %.3f to %.3f), weighted %.3f (%.3f to %.3f)" % (s["condition"], s["successes"], s["n"], s["rate"], s["lo"], s["hi"], s["weighted_rate"], s["weighted_lo"], s["weighted_hi"]))
    for cond, shares in result["shares"].items():
        print("  failures %-18s %s" % (cond, ", ".join("%s %d" % (s["code"], s["count"]) for s in shares if s["n"])))
    for name, t in list(result["paired"].items()) + [("(added) " + k, v) for k, v in result["paired_added"].items()]:
        interval = "%.3f to %.3f" % (t["diff_lo"], t["diff_hi"]) if t["diff_lo"] is not None else "none"
        print("  %s: n=%d, rates %.3f vs %.3f, only first %d, only second %d, exact p=%.2g (Holm %.2g), difference %.3f (%s)" % (name, t["n"], t["rate_a"], t["rate_b"], t["only_a"], t["only_b"], t["p_mcnemar_exact"], t["p_holm"], t["diff_a_minus_b"], interval))
    for cond, tables in result["transitions"].items():
        for model, table in tables.items():
            print("  %s, base label -> %s label: %s" % (cond, model, {a: {b: n for b, n in row.items() if n} for a, row in table.items() if any(row.values())}))
    print("wrote " + args.out)


if __name__ == "__main__":
    main()
