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
from vladiag.tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = (("oft_goal", "OpenVLA-OFT"), ("pi05", "$\\pi_{0.5}$"))
NAMES = {"canonical": "Training instruction", "paraphrase": "Paraphrase: main set", "paraphrase_ext": "Paraphrase: extension set (fourth per stratum)", "replication": "Paraphrase: initial state 0",
         "canonicalized": "Nearest-instruction lookup", "case": "Training instruction: first letter capitalized", "bddl_wording": "Task-file instructions",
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
    order = ("canonical", "paraphrase", "paraphrase_ext", "replication", "canonicalized", "case", "bddl_wording", "counterfactual")
    lines = ["\\begin{tabular}{lrllrll}", "\\toprule",
             " & \\multicolumn{3}{c}{OpenVLA-OFT} & \\multicolumn{3}{c}{$\\pi_{0.5}$} \\\\",
             "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
             "Condition & Episodes & Success (\\%) & Weighted success (\\%) & Episodes & Success (\\%) & Weighted success (\\%) \\\\", "\\midrule"]  # fmt: skip
    for cond in order:
        cells = [NAMES[cond]]
        for run, _ in RUNS:
            r = succ[run].get(cond)
            if r is None:
                cells += ["", "Not run", ""]
                continue
            n, k = int(r["n"]), int(r["successes"])
            weighted = cond in ("paraphrase", "paraphrase_ext", "replication", "canonicalized")
            cells += ["%d" % n, rate_ci(k, n), "%s %s" % (pct(float(r["weighted_rate"])), ci(float(r["weighted_lo"]), float(r["weighted_hi"]))) if weighted else ""]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]  # the published rates are in the note under the table
    write(out, "success.tex", lines)


def labels_table(out):
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule", " & & & A or G: & B: wrong & C or T: contact & D: no & U: tied \\\\",
             "Model & Condition and denominator & Episodes & task completed & object or drawer & without completion & sustained contact & first contact \\\\", "\\midrule"]
    for gi, (run, model) in enumerate(RUNS):
        shares = read_csv("results", run, "shares.csv")
        for cond in ("canonical", "paraphrase", "paraphrase_ext", "canonicalized", "empty", "nonce"):
            items = {s["code"]: s for s in shares if s["condition"] == cond}
            if not items:
                continue
            n = int(next(iter(items.values()))["n"])

            def cell(*codes, items=items, n=n):
                hit = [items[c] for c in codes if c in items]
                if not hit:
                    return ""
                k = sum(int(h["count"]) for h in hit)
                return "%d (%s)" % (k, pct(k / n)) if n else "0"

            name = {"paraphrase": "Paraphrase, main set", "paraphrase_ext": "Paraphrase, extension set"}.get(cond, NAMES[cond])
            name += ": all episodes" if cond in ("empty", "nonce") else ": failed episodes"
            lines.append("%s & %s & %d & %s & %s & %s & %s & %s \\\\" % (model if cond == "canonical" else "", name, n, cell("A", "G"), cell("B"), cell("C", "T"), cell("D"), cell("U")))
        if gi == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "labels.tex", lines)


def axis_table(out):
    groups = (("Action words only", lambda r: r["axis"] == "act"), ("Object words only", lambda r: r["axis"] == "obj"),
              ("Both action and object words", lambda r: r["axis"] == "comp"), ("Object wording: words added or deleted", lambda r: r["obj_type"] == "addition_deletion"),
              ("Object wording: contextual synonym", lambda r: r["obj_type"] == "same_polarity_contextual"),
              ("Object wording: habitual synonym", lambda r: r["obj_type"] == "same_polarity_habitual"),
              ("Action wording: lexical", lambda r: r["act_category"] == "lexical"), ("Action wording: pragmatic", lambda r: r["act_category"] == "pragmatical"),
              ("Action wording: structural", lambda r: r["act_category"] == "structural"))  # fmt: skip
    rows = {run: [r for r in read_csv("results", run, "labels.csv") if r["condition"] == "paraphrase"] for run, _ in RUNS}
    lines = ["\\begin{tabular}{lrllll}", "\\toprule",
             " & & \\multicolumn{2}{c}{OpenVLA-OFT} & \\multicolumn{2}{c}{$\\pi_{0.5}$} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}", "Rewording type & Episodes & Success (\\%) & A failures / all failures & Success (\\%) & A failures / all failures \\\\", "\\midrule"]  # fmt: skip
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
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule", "Model & Trajectory class & A & B & C & D & U & Total failures \\\\", "\\midrule"]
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
    lines = ["\\begin{tabular}{llrlrrrrr}", "\\toprule", " & & & & & & & & Retrieved task completed \\\\",
             "Model & Retrieval & Episodes & Success (\\%) & A & B & C & D & among failures \\\\", "\\midrule"]
    for gi, (run, model) in enumerate(RUNS):
        rows = [r for r in read_csv("results", run, "labels.csv") if r["condition"] == "canonicalized"]
        for k, (name, want) in enumerate((("Correct", True), ("Incorrect", False))):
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
    names = (("success/focus", "Checker success: task 1"), ("success/other", "Checker success: other tasks"),
             ("failure/focus", "Checker failure: task 1"), ("failure/other", "Checker failure: other tasks"))  # fmt: skip
    lines = ["\\begin{tabular}{lrrrrr}", "\\toprule", " & Eligible & Audited & Human success & & Upper 95\\% bound on \\\\",
             "Sampling stratum & episodes & clips & labels & Disagreements & disagreement rate (\\%) \\\\", "\\midrule"]
    for key, name in names:
        s = report["strata"][key]
        lines.append("%s & %d & %d & %d & %d & %s \\\\" % (name, s["population"], s["labeled"], s["human_yes"], s["checker_errors"], pct(s["hi"])))
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "audit.tex", lines)


def paired_table(out):
    names = {"canonical_vs_paraphrase": "Training instruction vs paraphrase", "canonical_vs_canonicalized": "Training instruction vs nearest-instruction lookup",
             "canonicalized_vs_paraphrase": "Nearest-instruction lookup vs paraphrase", "canonical_vs_case": "Training instruction vs first-letter-capitalized instruction",
             "canonical_vs_bddl_wording": "Training instruction vs task-file instructions", "canonical_vs_replication": "Training instruction vs initial-state-0 paraphrase",
             "canonical_vs_paraphrase_ext": "Training instruction vs extension paraphrase"}  # fmt: skip
    lines = ["\\begin{tabular}{llrrrll}", "\\toprule", " & & Episode & Distinct & Success in first & Difference in & Holm- \\\\",
             "Model & Comparison: first vs second & pairs & keys & only / second only & percentage points [95\\% CI] & adjusted $p$ \\\\", "\\midrule"]
    for gi, (run, model) in enumerate(RUNS):
        with open(os.path.join(ROOT, "results", run, "paired.json")) as f:
            paired = json.load(f)
        for k, name in enumerate(n for n in names if n in paired):
            t = paired[name]
            diff = pct(t["diff_a_minus_b"]) + (" " + ci(t["diff_lo"], t["diff_hi"]) if t["diff_lo"] is not None else "; one key per task")
            lines.append("%s & %s & %d & %d & %d / %d & %s & %.2g \\\\" % (model if k == 0 else "", names[name], t["n"], t["keys"], t["only_a"], t["only_b"], diff, t["p_holm"]))
        if gi == 0:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "paired.tex", lines)


STEP6_MODELS = (("base", "Released checkpoint"), ("ctrl", "Control, trained on training instructions"), ("aug", "Paraphrase augmentation"))
STEP6_PAIRS = {"aug:paraphrase_vs_ctrl:paraphrase": "Pilot paraphrases: augmentation vs control", "aug:paraphrase_vs_base:paraphrase": "Pilot paraphrases: augmentation vs released",
               "ctrl:paraphrase_vs_base:paraphrase": "Pilot paraphrases: control vs released",
               "aug:paraphrase_ext_vs_ctrl:paraphrase_ext": "Extension paraphrases: augmentation vs control", "aug:paraphrase_ext_vs_base:paraphrase_ext": "Extension paraphrases: augmentation vs released",
               "ctrl:paraphrase_ext_vs_base:paraphrase_ext": "Extension paraphrases: control vs released", "aug:canonical_vs_ctrl:canonical": "Training instructions: augmentation vs control",
               "aug:canonical_vs_base:canonical": "Training instructions: augmentation vs released", "ctrl:canonical_vs_base:canonical": "Training instructions: control vs released"}  # fmt: skip
# added after the step 6 results were known, with its own Holm family (scripts/step6_compare.py, "paired_added")
STEP6_ADDED = {"aug:bddl_wording_vs_ctrl:bddl_wording": "Task-file instructions: augmentation vs control", "aug:bddl_wording_vs_base:bddl_wording": "Task-file instructions: augmentation vs released",
               "ctrl:bddl_wording_vs_base:bddl_wording": "Task-file instructions: control vs released"}  # fmt: skip


# the mix arm (added 2026-12-03 after all step 6 results, results/step6/compare_mix.json)
MIX_PAIRS = {"mix:paraphrase_vs_aug:paraphrase": "Pilot paraphrases: mixed-source vs augmentation", "mix:paraphrase_vs_base:paraphrase": "Pilot paraphrases: mixed-source vs released",
             "mix:canonical_vs_aug:canonical": "Training instructions: mixed-source vs augmentation", "mix:canonical_vs_base:canonical": "Training instructions: mixed-source vs released"}  # fmt: skip
MIX_ADDED = {"mix:bddl_wording_vs_aug:bddl_wording": "Task-file instructions: mixed-source vs augmentation", "mix:bddl_wording_vs_base:bddl_wording": "Task-file instructions: mixed-source vs released"}  # fmt: skip


def load_json(*parts):
    path = os.path.join(ROOT, *parts)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def step6_cells(res, model, name, canonical, ext, bddl):
    """One row of a step 6 table: success per condition, the weighted pilot rate and the pilot failure labels A to D and U."""
    succ = {s["condition"]: s for s in res["success"]}
    c, p = succ.get(model + ":canonical"), succ.get(model + ":paraphrase")
    shares = {s["code"]: s for s in res["shares"].get(model + ":paraphrase", [])}
    cells = [name]
    if canonical:
        cells.append(rate_ci(int(c["successes"]), int(c["n"])) if c else "Not run")
    cells.append(rate_ci(int(p["successes"]), int(p["n"])) if p else "")
    cells.append("%s %s" % (pct(p["weighted_rate"]), ci(p["weighted_lo"], p["weighted_hi"])) if p else "")
    cells += ["%d" % int(shares[k]["count"]) if k in shares else "" for k in ("A", "B", "C", "D", "U")]
    if ext:
        e = succ.get(model + ":paraphrase_ext")
        cells += [rate_ci(int(e["successes"]), int(e["n"])) if e else "Not run", "%s %s" % (pct(e["weighted_rate"]), ci(e["weighted_lo"], e["weighted_hi"])) if e else "Not run"]
    if bddl:
        w = succ.get(model + ":bddl_wording")
        cells.append(rate_ci(int(w["successes"]), int(w["n"])) if w else "Not run")
    return cells


def step6_table(out):
    """Step 6 tables from results/step6/compare.json (scripts/step6_compare.py), if it exists."""
    path = os.path.join(ROOT, "results", "step6", "compare.json")
    if not os.path.exists(path):
        print("no %s, step6 tables skipped" % path)
        return
    with open(path) as f:
        res = json.load(f)
    succ = {s["condition"]: s for s in res["success"]}
    ext = any(k.endswith(":paraphrase_ext") for k in succ)  # the second held-out set (plans/paraphrase_ext.jsonl)
    bddl = any(k.endswith(":bddl_wording") for k in succ)  # added later: the wording inside the LIBERO task files
    lines = ["\\begin{tabular}{lllrrrrrr%s%s}" % ("ll" if ext else "", "l" if bddl else ""), "\\toprule",
             " & Training instructions & \\multicolumn{7}{c}{Pilot}%s%s \\\\" % (" & \\multicolumn{2}{c}{Extension}" if ext else "", " & Task-file instructions" if bddl else ""),
             "\\cmidrule(lr){3-9}" + ("\\cmidrule(lr){10-11}" if ext else ""),
             "Model and training arm & Success (\\%%) & Success (\\%%) & Weighted success (\\%%) & A & B & C & D & U%s%s \\\\" % (" & Success (\\%) & Weighted success (\\%)" if ext else "", " & Success (\\%)" if bddl else ""), "\\midrule"]  # fmt: skip
    rows = [(res, model, name) for model, name in STEP6_MODELS]
    mix = load_json("results", "step6", "compare_mix.json")  # added 2026-12-05: the mix arm (trained 2026-12-03), its own file
    if mix is not None:
        rows.append((mix, "mix", "Mixed-source augmentation, adding LIBERO-PRO"))
    pi05 = load_json("results", "step6", "compare_pi05.json")  # added 2026-12-05: the same two arms for pi0.5, its own file
    ncol = 9 + 2 * ext + bddl
    if pi05 is not None:
        lines.append("\\multicolumn{%d}{l}{OpenVLA-OFT} \\\\" % ncol)
    for r, model, name in rows:
        lines.append(" & ".join(step6_cells(r, model, name, canonical=True, ext=ext, bddl=bddl)) + " \\\\")
    if pi05 is not None:
        lines += ["\\midrule", "\\multicolumn{%d}{l}{$\\pi_{0.5}$} \\\\" % ncol]
        # the released pi0.5 ran the training instructions and the extension set in the main evaluation
        main = [s for s in read_csv("results", "pi05", "success.csv") if s["condition"] in ("canonical", "paraphrase_ext")]
        known = {s["condition"] for s in pi05["success"]}
        pi05["success"] += [dict(s, condition="base:" + s["condition"], **{k: float(s[k]) for k in ("weighted_rate", "weighted_lo", "weighted_hi")}) for s in main if "base:" + s["condition"] not in known]
        for model, name in STEP6_MODELS:
            lines.append(" & ".join(step6_cells(pi05, model, name, canonical=True, ext=ext, bddl=bddl)) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "step6.tex", lines)
    lines = ["\\begin{tabular}{lrrlll}", "\\toprule", " & Episode & Distinct & Success in first & Difference in & Holm- \\\\",
             "Evaluation set and comparison: first vs second & pairs & keys & only / second only & percentage points [95\\% CI] & adjusted $p$ \\\\", "\\midrule",
             "\\multicolumn{6}{l}{OpenVLA-OFT: nine comparisons specified after the main results but before these runs; one Holm correction across all nine.} \\\\"]
    for key, name in STEP6_PAIRS.items():
        t = res["paired"].get(key)
        if t is not None:
            lines.append(paired_line(name, t))
    added = [(k, n) for k, n in STEP6_ADDED.items() if k in res.get("paired_added", {})]
    if added:
        lines += ["\\midrule", "\\multicolumn{6}{l}{OpenVLA-OFT: task-file comparisons added after the results above; a separate Holm correction across these three comparisons.} \\\\"]
    for key, name in added:
        lines.append(paired_line(name, res["paired_added"][key]))
    if mix is not None:
        lines += ["\\midrule", "\\multicolumn{6}{l}{OpenVLA-OFT: mixed-source comparisons added afterward; separate Holm corrections for families of eight and four tests, six of them shown.} \\\\"]
        for fam, pairs in (("paired", MIX_PAIRS), ("paired_added", MIX_ADDED)):
            for key, name in pairs.items():
                if key in mix.get(fam, {}):
                    lines.append(paired_line(name, mix[fam][key]))
    if pi05 is not None:
        lines += ["\\midrule", "\\multicolumn{6}{l}{$\\pi_{0.5}$: comparisons added after all OpenVLA-OFT results; a separate Holm correction across the three comparisons within each evaluation set.} \\\\"]
        for fam, pairs in (("paired", STEP6_PAIRS), ("paired_added", STEP6_ADDED)):
            for key, name in pairs.items():
                if key in pi05.get(fam, {}):
                    lines.append(paired_line(name, pi05[fam][key]))
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "step6_paired.tex", lines)


def task_table(out):
    """Success by task for the released checkpoints, and how often the lookup retrieves the correct instruction."""
    conditions, models = ("canonical", "paraphrase", "canonicalized"), ("oft_goal", "pi05")
    rows = {m: [r for r in read_csv("results", m, "labels.csv") if r["condition"] in conditions] for m in models}
    with open(os.path.join(ROOT, "plans", "canonicalized_main.jsonl")) as f:
        plan = [json.loads(line) for line in f]
    names = {t.eval_id: t.instruction for t in TASKS}
    right = {t: [p["instruction"] == names[t] for p in plan if p["ref_task"] == t] for t in names}
    rate = {}
    for m in models:
        for c in conditions:
            for t in names:
                wins = [r["success"] in ("1", "True") for r in rows[m] if r["condition"] == c and r["ref_task"] == str(t)]
                rate[m, c, t] = 100 * sum(wins) / len(wins)
    lines = ["\\begin{tabular}{rlrrrrrrr}", "\\toprule", " & & & \\multicolumn{3}{c}{OpenVLA-OFT} & \\multicolumn{3}{c}{$\\pi_{0.5}$} \\\\", "\\cmidrule(lr){4-6} \\cmidrule(lr){7-9}",
             "Task & Training instruction & Correct retrieval & Training & Paraphrase & Lookup & Training & Paraphrase & Lookup \\\\", "\\midrule"]  # fmt: skip
    for t in sorted(names):
        cells = ["%.1f" % rate[m, c, t] for m in models for c in conditions]
        lines.append("%d & %s & %.1f & %s \\\\" % (t, names[t], 100 * sum(right[t]) / len(right[t]), " & ".join(cells)))
    means = ["%.1f" % (sum(rate[m, c, t] for t in names) / len(names)) for m in models for c in conditions]
    lines += ["\\midrule", " & Average over tasks & %.1f & %s \\\\" % (sum(100 * sum(v) / len(v) for v in right.values()) / len(right), " & ".join(means)), "\\bottomrule", "\\end{tabular}"]
    write(out, "tasks.tex", lines)


def paired_line(name, t):
    diff = "%s %s" % (pct(t["diff_a_minus_b"]), ci(t["diff_lo"], t["diff_hi"]) if t["diff_lo"] is not None else "")
    return "%s & %d & %d & %d / %d & %s & %.2g \\\\" % (name, t["n"], t["keys"], t["only_a"], t["only_b"], diff, t["p_holm"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(ROOT, "docs", "report", "tables"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for build in (success_table, labels_table, axis_table, traj_table, lookup_table, audit_table, paired_table, step6_table, task_table):
        build(args.out)


if __name__ == "__main__":
    main()
