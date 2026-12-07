#!/usr/bin/env python
"""Figures for the slides and the report, built only from the files in results/. CPU only.

    python scripts/make_figures.py --out results/figures

Writes each figure as PNG (slides) and PDF (report):

- fig_success: success per model for the training instruction, the LIBERO-Para paraphrases and the paraphrases mapped
  to the nearest training instruction, with 95% intervals (Wilson for the training instruction, the weighted
  bootstrap of success.csv for the other two) and the published numbers of LIBERO-Para, Table 2.
- fig_probe (added 2026-12-02, when results/probe/oft_goal/probe.json exists): the share of paraphrase episodes whose
  hidden state at the action positions points to the instructed task, or to the completed task for A failures, by layer.
- fig_labels: behavior labels of failed episodes under the training instruction and under paraphrases, next to all
  episodes of the empty and the nonsense prompt, as stacked bars with the Wilson interval of the first segment.

Colors follow the Okabe-Ito palette and keep the same meaning in every figure of the project.
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = (("oft_goal", "OpenVLA-OFT"), ("pi05", "$\\mathbf{\\pi_{0.5}}$"))
PUBLISHED = {"oft_goal": {"canonical": 0.979, "paraphrase": 0.647}, "pi05": {"canonical": 0.976, "paraphrase": 0.714}}

# behavior labels; A and G share a color because both mean that the robot completed some task
LABEL_COLOR = {"A": "#D55E00", "G": "#D55E00", "B": "#E69F00", "C": "#0072B2", "T": "#F0E442", "D": "#000000", "U": "#BBBBBB"}
LABEL_TEXT = {"A": "white", "G": "white", "B": "black", "C": "white", "T": "black", "D": "white", "U": "black"}
LABEL_ORDER = ("A", "G", "B", "C", "T", "D", "U")
LEGEND = (
    ("A", "A: another task completed; G: a task\ncompleted without a task instruction"),
    ("B", "B: wrong object or drawer"),
    ("C", "C: correct object contacted;\ntask not completed"),
    ("T", "T: object contacted; no task completed"),
    ("D", "D: no sustained contact"),
    ("U", "U: tied first contact"),
)
SUCCESS_BARS = (
    ("canonical", "training instruction", "#333333", False),
    ("paraphrase", "LIBERO-Para paraphrase", "#999999", True),
    ("canonicalized", "paraphrase mapped to the nearest training instruction", "#56B4E9", True),
)

plt.rcParams.update({"font.size": 14, "axes.spines.top": False, "axes.spines.right": False})


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, "%s.%s" % (name, ext)), dpi=200, bbox_inches="tight")
    plt.close(fig)


def success_figure(out):
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.26
    for g, (run, _model) in enumerate(RUNS):
        rows = {r["condition"]: r for r in read_csv(os.path.join(ROOT, "results", run, "success.csv"))}
        for b, (condition, name, color, weighted) in enumerate(SUCCESS_BARS):
            r = rows[condition]
            rate = float(r["weighted_rate" if weighted else "rate"])
            lo, hi = float(r["weighted_lo" if weighted else "lo"]), float(r["weighted_hi" if weighted else "hi"])
            x = g + (b - 1) * (width + 0.02)
            ax.bar(x, 100 * rate, width, color=color, label=name if g == 0 else None)
            ax.errorbar(x, 100 * rate, yerr=[[100 * (rate - lo)], [100 * (hi - rate)]], fmt="none", ecolor="black", capsize=4)
            ax.text(x, 100 * rate - 4, "%.1f" % (100 * rate), ha="center", va="top", fontsize=13, color="white" if b == 0 else "black")
            if condition in PUBLISHED[run]:
                ax.plot(x, 100 * PUBLISHED[run][condition], marker="D", color="#CC79A7", markersize=9, markeredgecolor="black",
                        linestyle="none", label="published (LIBERO-Para)" if g == 0 and b == 0 else None, zorder=3)  # fmt: skip
    ax.set_xticks(range(len(RUNS)))
    ax.set_xticklabels([model for _, model in RUNS])
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("success (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, frameon=False, fontsize=12)
    save(fig, out, "fig_success")


def label_figure(out):
    groups = []
    for run, model in RUNS:
        shares = read_csv(os.path.join(ROOT, "results", run, "shares.csv"))
        bars = []
        for condition, name in (("canonical", "Training instruction:\nfailed episodes"), ("paraphrase", "Paraphrase:\nfailed episodes"),
                                ("empty", "Empty prompt:\nall episodes"), ("nonce", "Nonsense prompt:\nall episodes")):  # fmt: skip
            items = {s["code"]: s for s in shares if s["condition"] == condition}
            bars.append((name, [(c, items[c]) for c in LABEL_ORDER if c in items]))
        groups.append((model, bars))

    n_rows = sum(len(b) for _, b in groups) + len(groups) - 1
    fig, ax = plt.subplots(figsize=(5.4, 0.265 * n_rows + 0.3))
    y, ticks, names = 0, [], []
    for gi, (model, bars) in enumerate(groups):
        ax.text(0.0, y - 0.62, model, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=9.5, fontweight="bold")
        for name, items in bars:
            left = 0.0
            for i, (code, s) in enumerate(items):
                share = float(s["share"])
                if share <= 0:
                    continue
                ax.barh(y, share, left=left, color=LABEL_COLOR[code], edgecolor="white", height=0.66)
                if share >= 0.07:
                    ax.text(left + share / 2, y, "%s %.0f%%" % (code, 100 * share), ha="center", va="center", color=LABEL_TEXT[code], fontsize=8 if share >= 0.1 else 6.5)
                if i == 0:  # interval of the first segment, drawn in the gap under the bar so that it does not cross the text
                    lo, hi = float(s["lo"]), float(s["hi"])
                    ax.errorbar(share, y + 0.47, xerr=[[share - lo], [hi - share]], fmt="none", ecolor="black", capsize=2, elinewidth=1.0)
                left += share
            ax.text(1.01, y, "n = %s" % items[0][1]["n"], transform=ax.get_yaxis_transform(), va="center", fontsize=8.5)
            ticks.append(y)
            names.append(name)
            y += 1
        y += 1 if gi < len(groups) - 1 else 0
    ax.set_yticks(ticks)
    ax.set_yticklabels(names, fontsize=8, linespacing=0.95)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0", "25", "50", "75", "100"], fontsize=8.5)
    ax.set_xlabel("Episodes (%)", fontsize=9, labelpad=1)
    handles = [Patch(facecolor=LABEL_COLOR[c], edgecolor="black" if c in ("T", "U") else LABEL_COLOR[c], label=text) for c, text in LEGEND]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.4, -0.13), ncol=2, frameon=False, fontsize=8.5, columnspacing=1.0, handlelength=1.2, labelspacing=0.25)
    save(fig, out, "fig_labels")


def probe_figure(out):
    """Added 2026-12-02: the probe of scripts/probe_analysis.py, at the action positions, by layer."""
    path = os.path.join(ROOT, "results", "probe", "oft_goal", "probe.json")
    if not os.path.exists(path):
        return False
    import json

    with open(path) as f:
        rows = [e for e in json.load(f)["spans"]["action"] if e["layer"] > 0]
    x = [e["layer"] for e in rows]

    def share(key, field):
        return [100 * e["probe"][key][field] / e["probe"][key]["n"] for e in rows]

    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    ax.plot(x, share("success", "instructed"), "-o", color="#009E73", lw=2.5, ms=4, label="Successful episodes: instructed task")
    ax.plot(x, share("C", "instructed"), "-o", color=LABEL_COLOR["C"], lw=2.5, ms=4, label="C failures: instructed task")
    ax.plot(x, share("A", "completed"), "-o", color=LABEL_COLOR["A"], lw=2.5, ms=4, label="A failures: completed task")
    ax.plot(x, share("A", "instructed"), "--o", color=LABEL_COLOR["A"], lw=2.5, ms=4, label="A failures: instructed task")
    ax.set_xticks(x)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Language-model layer")
    ax.set_ylabel("Episodes assigned to\nindicated task (%)")
    ax.legend(frameon=False, fontsize=11, loc="upper center", bbox_to_anchor=(0.45, -0.3), ncol=2)
    save(fig, out, "fig_probe")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(ROOT, "results", "figures"))
    args = parser.parse_args()
    success_figure(args.out)
    label_figure(args.out)
    extra = " and fig_probe" if probe_figure(args.out) else ""
    print("wrote fig_success, fig_labels%s (png, pdf) to %s" % (extra, args.out))


if __name__ == "__main__":
    main()
