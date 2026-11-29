#!/usr/bin/env python
"""LaTeX tables for the report, built only from the files in results/ and audit/. CPU only.

    python scripts/make_tables.py --out docs/report/tables

Writes one booktabs tabular per file: success.tex (success per condition), labels.tex (behavior labels per condition),
axis.tex (paraphrase failures by LIBERO-Para axis), traj.tex (trajectory class against behavior label), lookup.tex
(nearest-instruction lookup, right against wrong retrieval), audit.tex (success-check audit) and paired.tex (paired
comparisons with the bootstrap over initial-state keys and Holm-adjusted p-values). Rates are percentages with 95%
intervals: Wilson for plain rates, the bootstrap of success.csv for weighted rates.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter

from vladiag.records import read_plan
from vladiag.stats import wilson

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = (("oft_goal", "OpenVLA-OFT"), ("pi05", "$\\pi_{0.5}$"))
PUBLISHED = {"oft_goal": {"canonical": 97.9, "paraphrase": 64.7}, "pi05": {"canonical": 97.6, "paraphrase": 71.4}}
NAMES = {"canonical": "Training instruction", "paraphrase": "Paraphrase", "replication": "Paraphrase, initial state 0",
         "canonicalized": "Nearest training instruction", "case": "Capitalized first letter", "bddl_wording": "Task-file wording",
         "counterfactual": "Another task's instruction", "empty": "Empty prompt", "nonce": "Nonsense prompt"}  # fmt: skip


def read_csv(*parts):
    with open(os.path.join(ROOT, *parts), newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return "%.1f" % (100 * x)


def ci(lo, hi):
    return "[%.1f, %.1f]" % (100 * lo, 100 * hi)


def rate_ci(k, n):
    lo, hi = wilson(k, n)
    return "%s %s" % (pct(k / n), ci(lo, hi)) if n else "none"


def write(out, name, lines):
    with open(os.path.join(out, name), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote %s/%s" % (out, name))


def success_table(out):
    succ = {run: {r["condition"]: r for r in read_csv("results", run, "success.csv")} for run, _ in RUNS}
    order = ("canonical", "paraphrase", "replication", "canonicalized", "case", "bddl_wording", "counterfactual")
    lines = ["\\begin{tabular}{lrllrll}", "\\toprule",
             " & \\multicolumn{3}{c}{OpenVLA-OFT} & \\multicolumn{3}{c}{$\\pi_{0.5}$} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
             "Condition & $n$ & Success & Weighted & $n$ & Success & Weighted \\\\", "\\midrule"]  # fmt: skip
    for cond in order:
        cells = [NAMES[cond]]
        for run, _ in RUNS:
            r = succ[run].get(cond)
            if r is None:
                cells += ["", "not run", ""]
                continue
            n, k = int(r["n"]), int(r["successes"])
            weighted = cond in ("paraphrase", "replication", "canonicalized")
            cells += ["%d" % n, rate_ci(k, n), "%s %s" % (pct(float(r["weighted_rate"])), ci(float(r["weighted_lo"]), float(r["weighted_hi"]))) if weighted else ""]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\midrule", "Published~\\cite{kim2026liberopara} & & %s & %s & & %s & %s \\\\" % (
        PUBLISHED["oft_goal"]["canonical"], PUBLISHED["oft_goal"]["paraphrase"], PUBLISHED["pi05"]["canonical"], PUBLISHED["pi05"]["paraphrase"]),
        "\\bottomrule", "\\end{tabular}"]  # fmt: skip
    write(out, "success.tex", lines)


def labels_table(out):
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule", "Model & Condition & $n$ & A or G & B & C or T & D & U \\\\", "\\midrule"]
    for gi, (run, model) in enumerate(RUNS):
        shares = read_csv("results", run, "shares.csv")
        for cond in ("canonical", "paraphrase", "canonicalized", "empty", "nonce"):
            items = {s["code"]: s for s in shares if s["condition"] == cond}
            n = int(next(iter(items.values()))["n"])

            def cell(*codes, items=items, n=n):
                hit = [items[c] for c in codes if c in items]
                if not hit:
                    return ""
                k = sum(int(h["count"]) for h in hit)
                return "%d (%s)" % (k, pct(k / n)) if n else "0"

            name = NAMES[cond] + (", failures" if cond in ("canonical", "paraphrase", "canonicalized") else "")
            lines.append("%s & %s & %d & %s & %s & %s & %s & %s \\\\" % (model if cond == "canonical" else "", name, n, cell("A", "G"), cell("B"), cell("C", "T"), cell("D"), cell("U")))
        if gi == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "labels.tex", lines)


def axis_table(out):
    groups = (("Action words only", lambda r: r["axis"] == "act"), ("Object words only", lambda r: r["axis"] == "obj"),
              ("Both", lambda r: r["axis"] == "comp"), ("Objects: words added or deleted", lambda r: r["obj_type"] == "addition_deletion"),
              ("Objects: contextual synonym", lambda r: r["obj_type"] == "same_polarity_contextual"),
              ("Objects: habitual synonym", lambda r: r["obj_type"] == "same_polarity_habitual"),
              ("Actions: lexical", lambda r: r["act_category"] == "lexical"), ("Actions: pragmatic", lambda r: r["act_category"] == "pragmatical"),
              ("Actions: structural", lambda r: r["act_category"] == "structural"))  # fmt: skip
    rows = {run: [r for r in read_csv("results", run, "labels.csv") if r["condition"] == "paraphrase"] for run, _ in RUNS}
    lines = ["\\begin{tabular}{lrllll}", "\\toprule",
             " & & \\multicolumn{2}{c}{OpenVLA-OFT} & \\multicolumn{2}{c}{$\\pi_{0.5}$} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Paraphrase type & $n$ & Success & A among failures & Success & A among failures \\\\", "\\midrule"]  # fmt: skip
    for i, (name, test) in enumerate(groups):
        cells = [name]
        for j, (run, _) in enumerate(RUNS):
            sub = [r for r in rows[run] if test(r)]
            fails = [r for r in sub if r["code"] != "S"]
            if j == 0:
                cells.append("%d" % len(sub))
            cells += [rate_ci(sum(r["success"] == "1" for r in sub), len(sub)), "%d of %d" % (sum(r["code"] == "A" for r in fails), len(fails))]
        lines.append(" & ".join(cells) + " \\\\")
        if i == 2:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "axis.tex", lines)


def traj_table(out):
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule", "Model & Trajectory class & A & B & C & D & U & All \\\\", "\\midrule"]
    names = (("near", "Near-GT"), ("cross", "Cross-NearGT"), ("far", "Far-GT"))
    for gi, (run, model) in enumerate(RUNS):
        with open(os.path.join(ROOT, "results", run, "traj_vs_state.json")) as f:
            table = json.load(f)
        for k, (key, name) in enumerate(names):
            row = table.get(key, {})
            lines.append("%s & %s & %s \\\\" % (model if k == 0 else "", name, " & ".join("%d" % row.get(c, 0) for c in "ABCDU") + " & %d" % sum(row.values())))
        if gi == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "traj.tex", lines)


def lookup_table(out):
    note = {}
    for s in read_plan(os.path.join(ROOT, "plans", "canonicalized_main.jsonl")):
        fields = dict(part.split("=") for part in s.note.split(";"))
        note[s.source_pid] = (int(fields["retrieved"]), fields["correct"] == "1")
    retrieval = json.load(open(os.path.join(ROOT, "results", "retrieval", "all-mpnet-base-v2", "report.json")))
    lines = ["\\begin{tabular}{llrlrrrrr}", "\\toprule", "Model & Lookup & $n$ & Success & A & B & C & D & Did retrieved task \\\\", "\\midrule"]
    for gi, (run, model) in enumerate(RUNS):
        rows = [r for r in read_csv("results", run, "labels.csv") if r["condition"] == "canonicalized"]
        for k, (name, want) in enumerate((("right", True), ("wrong", False))):
            sub = [r for r in rows if note[r["source_pid"]][1] == want]
            fails = [r for r in sub if r["code"] != "S"]
            codes = Counter(r["code"] for r in fails)
            did = sum(1 for r in fails if r["code"] == "A" and str(note[r["source_pid"]][0]) in r["other_goals"].split("|"))
            lines.append("%s & %s & %d & %s & %d & %d & %d & %d & %s \\\\" % (
                model if k == 0 else "", name, len(sub), rate_ci(sum(r["success"] == "1" for r in sub), len(sub)),
                codes["A"], codes["B"], codes["C"], codes["D"], "%d of %d" % (did, len(fails)) if not want else ""))  # fmt: skip
        if gi == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "lookup.tex", lines)
    print("  retrieval accuracy %d of %d" % (retrieval["correct"], retrieval["n"]))


def audit_table(out):
    with open(os.path.join(ROOT, "audit", "oft_goal", "audit_report.json")) as f:
        report = json.load(f)
    names = (("success/focus", "Checker success, task 1"), ("success/other", "Checker success, other tasks"),
             ("failure/focus", "Checker failure, task 1"), ("failure/other", "Checker failure, other tasks"))  # fmt: skip
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule", "Stratum & Episodes & Labeled & Human yes & Errors & 95\\% upper bound \\\\", "\\midrule"]
    for key, name in names:
        s = report["strata"][key]
        lines.append("%s & %d & %d & %d & %d & %s \\\\" % (name, s["population"], s["labeled"], s["human_yes"], s["checker_errors"], pct(s["hi"])))
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "audit.tex", lines)


def paired_table(out):
    names = {"canonical_vs_paraphrase": "Training instr. vs paraphrase", "canonical_vs_canonicalized": "Training instr. vs nearest instr.",
             "canonicalized_vs_paraphrase": "Nearest instr. vs paraphrase", "canonical_vs_case": "Training instr. vs capitalized",
             "canonical_vs_bddl_wording": "Training instr. vs task-file wording", "canonical_vs_replication": "Training instr. vs state-0 paraphrase"}  # fmt: skip
    lines = ["\\begin{tabular}{llrrrll}", "\\toprule", "Model & Comparison & Pairs & Keys & Only first / second & Difference [key CI] & Holm $p$ \\\\", "\\midrule"]
    for gi, (run, model) in enumerate(RUNS):
        with open(os.path.join(ROOT, "results", run, "paired.json")) as f:
            paired = json.load(f)
        for k, name in enumerate(n for n in names if n in paired):
            t = paired[name]
            diff = "%s %s" % (pct(t["diff_a_minus_b"]), ci(t["diff_lo"], t["diff_hi"]) if t["diff_lo"] is not None else "(one key per task)")
            lines.append("%s & %s & %d & %d & %d / %d & %s & %.2g \\\\" % (model if k == 0 else "", names[name], t["n"], t["keys"], t["only_a"], t["only_b"], diff, t["p_holm"]))
        if gi == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "paired.tex", lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "report", "tables"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for build in (success_table, labels_table, axis_table, traj_table, lookup_table, audit_table, paired_table):
        build(args.out)


if __name__ == "__main__":
    main()
