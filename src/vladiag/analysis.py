"""From episode records to tables: one labeled row per episode, then success rates, label shares and paired tests."""

from __future__ import annotations

import csv
import os
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .bddl import parse_paraphrase_id
from .stats import bootstrap_ci, paired_table, share_table, wilson
from .taxonomy import FAILURE_ORDER, NULL_ORDER, label_episode

ROW_FIELDS = (
    "episode_id", "condition", "policy", "init_task", "init_idx", "init_key", "ref_task", "source_pid", "weight",
    "success", "steps", "code", "first_contact", "first_contact_step", "first_contact_role", "other_goals",
    "other_goal_shares_object", "ref_goal_step", "aux_reached", "moved", "flags", "env_done_mismatch",
    "axis", "obj_type", "act_category", "act_type", "cell", "instruction",
)  # fmt: skip


def label_record(record: Dict) -> Dict:
    """One flat row for an episode record (as returned by records.load_record)."""
    spec, meta = record["spec"], record["meta"]
    label = label_episode(
        record["goals"], record["aux"], record["contacts"], record["obj_pos"], spec.ref_task, eef_pos=record.get("eef_pos")
    )
    row = label.to_row()
    flags = [f for f in row["flags"].split("|") if f]
    if spec.ref_task is not None and bool(meta.get("success")) != (label.code == "S"):
        flags.append("success_label_mismatch")
    if meta.get("env_done_mismatch"):
        flags.append("env_done_mismatch")
    row.update(
        episode_id=spec.episode_id,
        condition=spec.condition,
        policy=meta.get("policy", ""),
        init_task=spec.init_task,
        init_idx=spec.init_idx,
        init_key=spec.init_key,
        ref_task="" if spec.ref_task is None else spec.ref_task,
        source_pid=spec.source_pid or "",
        weight=spec.weight,
        success=int(bool(meta.get("success"))),
        steps=meta.get("steps", ""),
        env_done_mismatch=meta.get("env_done_mismatch", ""),
        instruction=spec.instruction,
        flags="|".join(flags),
        axis="",
        obj_type="",
        act_category="",
        act_type="",
        cell="",
    )
    if spec.source_pid:
        key = parse_paraphrase_id(spec.source_pid)
        row.update(axis=key.axis, obj_type=key.obj_type, act_category=key.act_category, act_type=key.act_type, cell=key.cell)
    return {k: ("" if row.get(k) is None else row.get(k)) for k in ROW_FIELDS}


def write_rows(path: str, rows: Iterable[Dict], fields: Sequence[str] = ROW_FIELDS) -> int:
    rows = list(rows)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return len(rows)


def split_condition(rows: Sequence[Dict], specs: Sequence, name: str) -> int:
    """Report the episodes of one plan as their own condition `name`. Returns the number of rows renamed.

    `paraphrase_ext` stores the condition name `paraphrase`, like `paraphrase_main`. In a run folder that holds both,
    its episodes would join the main condition, and no plan would then match the condition (see plan_weights). The
    extension is reported on its own, so the main paraphrase condition stays exactly the episodes of its plan.
    """
    ids = {s.episode_id for s in specs}
    renamed = 0
    for r in rows:
        if r["episode_id"] in ids:
            r["condition"] = name
            renamed += 1
    return renamed


def plan_weights(rows: Sequence[Dict], plans: Dict[str, Sequence]) -> Dict[str, Optional[str]]:
    """Set the weight of every row from the plan that its condition consists of. Returns {condition: plan name}.

    A record keeps the weight of the plan it was run under. Plans can be nested: the pilot episodes are part of
    `paraphrase_main` and are not run twice, so in a folder that holds both plans the reused records carry the pilot
    weight (one draw per stratum), not the main weight (three draws). The design weight depends on all draws of a
    stratum, so it is taken from the plan whose episode ids are exactly those of the condition. A condition that
    matches no plan keeps the weights of its records (name None).
    """
    weights = {name: {s.episode_id: float(s.weight) for s in specs} for name, specs in plans.items()}
    episodes: Dict[str, set] = {}
    for r in rows:
        episodes.setdefault(r["condition"], set()).add(r["episode_id"])
    source: Dict[str, Optional[str]] = {}
    for condition, ids in episodes.items():
        matches = sorted(name for name, w in weights.items() if set(w) == ids)
        if len({tuple(sorted(weights[m].items())) for m in matches}) > 1:
            raise ValueError("plans %s hold the same episodes with different weights" % ", ".join(matches))
        source[condition] = matches[0] if matches else None
    for r in rows:
        name = source[r["condition"]]
        if name is not None:
            r["weight"] = weights[name][r["episode_id"]]
    return source


def read_rows(path: str) -> List[Dict]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row["success"] = int(row["success"])
        row["weight"] = float(row["weight"])
        row["init_task"] = int(row["init_task"])
        row["init_idx"] = int(row["init_idx"])
    return rows


def success_table(rows: Sequence[Dict], n_boot: int = 2000, seed: int = 0) -> List[Dict]:
    """Success rate per condition.

    `rate` is the plain share with a Wilson interval. `weighted_rate` uses the episode weights (a stratified paraphrase
    sample then estimates the rate over the full benchmark) with a bootstrap over episodes within tasks.
    """
    out = []
    for condition in sorted(set(r["condition"] for r in rows)):
        sub = [r for r in rows if r["condition"] == condition and r["ref_task"] != ""]
        if not sub:
            continue
        s = np.array([r["success"] for r in sub], dtype=float)
        w = np.array([r["weight"] for r in sub], dtype=float)
        k, n = int(s.sum()), len(sub)
        lo, hi = wilson(k, n)

        def weighted(idx, s=s, w=w):
            return float((s[idx] * w[idx]).sum() / w[idx].sum())

        wlo, whi = bootstrap_ci(n, weighted, n_boot=n_boot, seed=seed, strata=[r["init_task"] for r in sub])
        out.append(
            {
                "condition": condition, "n": n, "successes": k, "rate": k / n, "lo": lo, "hi": hi,
                "weighted_rate": weighted(np.arange(n)), "weighted_lo": wlo, "weighted_hi": whi,
            }  # fmt: skip
        )
    return out


def label_shares(rows: Sequence[Dict], condition: str, failures_only: bool = True) -> List[Dict]:
    """Share of each behavior label within one condition, among failures by default."""
    sub = [r for r in rows if r["condition"] == condition]
    if any(r["ref_task"] == "" for r in sub):
        return share_table([r["code"] for r in sub], NULL_ORDER)
    if failures_only:
        return share_table([r["code"] for r in sub if r["code"] != "S"], FAILURE_ORDER)
    return share_table([r["code"] for r in sub], ("S",) + FAILURE_ORDER)


def paired_success(
    rows: Sequence[Dict], cond_a: str, cond_b: str, with_pid: bool = False, n_boot: int = 2000, seed: int = 0
) -> Dict:
    """Exact paired comparison of two conditions, with a bootstrap over initial-state keys.

    Episodes pair on the initial-state key, plus the paraphrase id when `with_pid` is set (paraphrase against its
    canonicalized version). When condition a has one episode per key and b has several, each b episode is compared
    with that one a episode, so the pairs share a episodes and the McNemar p-value is a first look, not a final test.
    PROTOCOL.md section 9 therefore also asks for a bootstrap over keys: `keys` counts the keys of the pairs, and
    `diff_lo` to `diff_hi` is a 95% interval of `diff_a_minus_b` from resampling keys, with all their pairs, within
    each task. It is None when every task has a single key (the replication pilot pairs 430 episodes with ten).
    """
    pairs = []  # (init key, init task, success in a, success in b)
    if with_pid:
        a = {(r["init_key"], r["source_pid"]): bool(r["success"]) for r in rows if r["condition"] == cond_a}
        for r in rows:
            if r["condition"] == cond_b and (r["init_key"], r["source_pid"]) in a:
                pairs.append((r["init_key"], r["init_task"], a[(r["init_key"], r["source_pid"])], bool(r["success"])))
    else:
        a = {r["init_key"]: bool(r["success"]) for r in rows if r["condition"] == cond_a}
        for r in rows:
            if r["condition"] == cond_b and r["init_key"] in a:
                pairs.append((r["init_key"], r["init_task"], a[r["init_key"]], bool(r["success"])))
    table = paired_table({i: p[2] for i, p in enumerate(pairs)}, {i: p[3] for i, p in enumerate(pairs)})

    keys = sorted({p[0] for p in pairs})
    pos = {k: i for i, k in enumerate(keys)}
    diff, count, task = np.zeros(len(keys)), np.zeros(len(keys)), [None] * len(keys)
    for k, t, in_a, in_b in pairs:
        diff[pos[k]] += int(in_a) - int(in_b)
        count[pos[k]] += 1
        task[pos[k]] = t
    lo = hi = None
    if keys and len(set(task)) < len(keys):

        def key_diff(idx):
            return float(diff[idx].sum() / count[idx].sum())

        lo, hi = bootstrap_ci(len(keys), key_diff, n_boot=n_boot, seed=seed, strata=task)
    table.update(keys=len(keys), diff_lo=lo, diff_hi=hi)
    return table


def cross_tab(rows: Sequence[Dict], row_field: str, col_field: str = "code", condition: Optional[str] = None) -> Dict:
    """Counts of col_field values within each row_field value, for tables such as label by paraphrase type."""
    table: Dict[str, Dict[str, int]] = {}
    for r in rows:
        if condition is not None and r["condition"] != condition:
            continue
        table.setdefault(str(r[row_field]), {}).setdefault(str(r[col_field]), 0)
        table[str(r[row_field])][str(r[col_field])] += 1
    return table
