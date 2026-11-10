"""Audit of LIBERO's automatic success check against blind human labels.

Episodes are sampled in four strata: checker says success or failure, crossed with the focus task or the other tasks.
The focus task is task 1 (open the top drawer and put the bowl inside), the only LIBERO-Goal task whose goal uses the
In predicate. For a region target, In only tests whether the bowl's position lies inside the region's box (the contact
term is always true for regions in LIBERO's code), so it could fire while the bowl is still held. Whether that happens
in practice is what the audit measures. The human sees a re-rendered clip with a coded name and no checker outcome.
"""

from __future__ import annotations

import csv
import os
import random
from typing import Dict, List, Sequence

import numpy as np

from .stats import wilson

HUMAN_LABELS = ("yes", "no", "unsure")
QUESTION = "At the end of the clip, has the robot completed the task in the instruction?"


def _stratum(row: Dict, focus_task: int) -> str:
    outcome = "success" if int(row["success"]) else "failure"
    group = "focus" if str(row["ref_task"]) == str(focus_task) else "other"
    return "%s/%s" % (outcome, group)


def draw_audit_sample(
    rows: Sequence[Dict],
    n_success: int = 100,
    n_failure: int = 100,
    focus_task: int = 1,
    focus_share: float = 0.3,
    seed: int = 0,
) -> List[Dict]:
    """Pick episodes for the audit. Returns key rows with the stratum and its population size."""
    rows = [r for r in rows if str(r["ref_task"]) != ""]
    pools: Dict[str, List[Dict]] = {}
    for r in rows:
        pools.setdefault(_stratum(r, focus_task), []).append(r)
    rng = random.Random("audit|%d" % seed)
    picked = []
    for outcome, total in (("success", n_success), ("failure", n_failure)):
        focus = sorted(pools.get(outcome + "/focus", []), key=lambda r: r["episode_id"])
        other = sorted(pools.get(outcome + "/other", []), key=lambda r: r["episode_id"])
        n_focus = min(len(focus), int(round(total * focus_share)))
        n_other = min(len(other), total - n_focus)
        n_focus = min(len(focus), total - n_other)  # hand unused slots back to the focus stratum
        for name, pool, n in ((outcome + "/focus", focus, n_focus), (outcome + "/other", other, n_other)):
            for r in rng.sample(pool, n):
                picked.append(
                    {
                        "episode_id": r["episode_id"],
                        "stratum": name,
                        "checker_success": int(r["success"]),
                        "population": len(pool),
                        "instruction": r.get("instruction", ""),
                    }
                )
    rng.shuffle(picked)
    for i, item in enumerate(picked):
        item["clip_id"] = "clip_%04d" % i
    return picked


def write_audit_files(sample: Sequence[Dict], sheet_path: str, key_path: str) -> None:
    """Write the blind sheet (clip id, instruction, empty label) and the key (which episode each clip is)."""
    for path in (sheet_path, key_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(sheet_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "instruction", "human_label", "notes"])
        for item in sample:
            writer.writerow([item["clip_id"], item["instruction"], "", ""])
    with open(key_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "episode_id", "stratum", "checker_success", "population"])
        writer.writeheader()
        for item in sample:
            writer.writerow({k: item[k] for k in writer.fieldnames})


def read_csv(path: str) -> List[Dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def score_audit(key_rows: Sequence[Dict], sheet_rows: Sequence[Dict], n_boot: int = 5000, seed: int = 0) -> Dict:
    """Error rate per stratum, and precision and recall of the checker reweighted to the full set of episodes.

    Clips labeled "unsure" are counted and left out of the rates. Precision is the share of checker successes that the
    human accepts. Recall is the share of human-accepted episodes that the checker also accepts.
    """
    human = {r["clip_id"]: r["human_label"].strip().lower() for r in sheet_rows}
    strata: Dict[str, Dict] = {}
    for k in key_rows:
        label = human.get(k["clip_id"], "")
        if label not in HUMAN_LABELS:
            raise ValueError("clip %s has label %r (use yes, no or unsure)" % (k["clip_id"], label))
        s = strata.setdefault(k["stratum"], {"population": int(k["population"]), "yes": [], "unsure": 0})
        if label == "unsure":
            s["unsure"] += 1
        else:
            s["yes"].append(1 if label == "yes" else 0)

    report = {"strata": {}, "question": QUESTION}
    for name, s in sorted(strata.items()):
        n, k = len(s["yes"]), int(sum(s["yes"]))
        errors = (n - k) if name.startswith("success") else k
        lo, hi = wilson(errors, n)
        report["strata"][name] = {
            "population": s["population"], "labeled": n, "unsure": s["unsure"], "human_yes": k,
            "checker_errors": errors, "error_rate": (errors / n) if n else None, "lo": lo, "hi": hi,
        }  # fmt: skip

    def precision_recall(samples: Dict[str, np.ndarray]):
        tp = sum(strata[h]["population"] * samples[h].mean() for h in samples if h.startswith("success") and len(samples[h]))
        fp = sum(strata[h]["population"] * (1 - samples[h].mean()) for h in samples if h.startswith("success") and len(samples[h]))
        fn = sum(strata[h]["population"] * samples[h].mean() for h in samples if h.startswith("failure") and len(samples[h]))
        precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        return precision, recall

    base = {h: np.asarray(s["yes"], dtype=float) for h, s in strata.items()}
    precision, recall = precision_recall(base)
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        resampled = {h: (v[rng.randint(0, len(v), size=len(v))] if len(v) else v) for h, v in base.items()}
        boots.append(precision_recall(resampled))
    boots = np.asarray(boots, dtype=float)
    report["precision"] = precision
    report["recall"] = recall
    report["precision_ci"] = [float(np.nanquantile(boots[:, 0], 0.025)), float(np.nanquantile(boots[:, 0], 0.975))]
    report["recall_ci"] = [float(np.nanquantile(boots[:, 1], 0.025)), float(np.nanquantile(boots[:, 1], 0.975))]
    return report


def agreement(labels_a: Sequence[str], labels_b: Sequence[str]) -> Dict:
    """Raw agreement and Cohen's kappa between two labelings of the same clips (for example a week apart)."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("need two non-empty labelings of equal length")
    a = [x.strip().lower() for x in labels_a]
    b = [x.strip().lower() for x in labels_b]
    n = len(a)
    observed = sum(1 for x, y in zip(a, b) if x == y) / n
    expected = sum((a.count(c) / n) * (b.count(c) / n) for c in set(a) | set(b))
    kappa = (observed - expected) / (1 - expected) if expected < 1 else 1.0
    return {"n": n, "agreement": observed, "kappa": kappa}
