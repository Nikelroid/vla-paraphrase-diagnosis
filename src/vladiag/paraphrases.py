"""LIBERO-Para paraphrases: loading, stratified sampling and assignment to initial states.

Two sources hold the same 4,092 paraphrases. metrics/libero_para_metadata.csv has the text plus the keyword and
structural similarity scores. The BDDL files under libero/libero/bddl_files/libero_para hold the string that
LIBERO-Para's evaluation scripts send to a model. Rows and files match one to one through the id
"<high>_<mid>_<low>_eval<eval>_ver<batch_idx>".
"""

from __future__ import annotations

import csv
import glob
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from .bddl import ParaphraseKey, parse_paraphrase_id, read_language_file
from .tasks import N_TASKS, task


@dataclass(frozen=True)
class Paraphrase:
    key: ParaphraseKey
    text: str
    original: str
    keyword_similarity: Optional[float] = None
    structural_similarity: Optional[float] = None

    @property
    def pid(self) -> str:
        return self.key.pid

    @property
    def eval_id(self) -> int:
        return self.key.eval_id


def load_metadata_csv(path: str) -> List[Paraphrase]:
    """Read LIBERO-Para's metadata CSV. Rows come back sorted by id."""
    out = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            pid = "%s_%s_%s_eval%s_ver%s" % (row["high"], row["mid"], row["low"], row["eval"], row["batch_idx"])
            out.append(
                Paraphrase(
                    key=parse_paraphrase_id(pid),
                    text=row["new_instruction"].strip(),
                    original=row["original_instruction"].strip(),
                    keyword_similarity=float(row["keyword_similarity"]),
                    structural_similarity=float(row["structural_similarity"]),
                )
            )
    _check(out)
    return sorted(out, key=lambda p: p.pid)


def load_bddl_dir(path: str) -> List[Paraphrase]:
    """Read the paraphrase BDDL files. The text keeps the capitalization of the BDDL file."""
    out = []
    for fname in sorted(glob.glob(os.path.join(path, "*.bddl"))):
        key = parse_paraphrase_id(fname)
        out.append(Paraphrase(key=key, text=read_language_file(fname), original=task(key.eval_id).instruction))
    _check(out)
    return out


def _check(items: List[Paraphrase]) -> None:
    seen = set()
    for p in items:
        if p.pid in seen:
            raise ValueError("duplicate paraphrase id %s" % p.pid)
        seen.add(p.pid)
        if not 0 <= p.eval_id < N_TASKS:
            raise ValueError("eval id out of range in %s" % p.pid)
        if not p.text:
            raise ValueError("empty paraphrase text in %s" % p.pid)
        if p.original.lower() != task(p.eval_id).instruction:
            raise ValueError("original instruction of %s does not match task %d" % (p.pid, p.eval_id))


def by_stratum(items: Iterable[Paraphrase]) -> Dict[Tuple[int, str], List[Paraphrase]]:
    """Group by (eval id, cell). LIBERO-Para has 430 such strata with 1 to 10 paraphrases each."""
    groups: Dict[Tuple[int, str], List[Paraphrase]] = {}
    for p in items:
        groups.setdefault(p.key.stratum, []).append(p)
    for group in groups.values():
        group.sort(key=lambda p: p.pid)
    return groups


def stratified_order(items: Iterable[Paraphrase], seed: int) -> Dict[Tuple[int, str], List[Paraphrase]]:
    """Shuffle every stratum with its own seeded generator.

    Taking the first k of each stratum gives a stratified sample, and samples with different k are nested. The plan
    files in plans/ were written once from this function and are the reference, so results do not depend on the
    Python version that runs later.
    """
    ordered = {}
    for stratum, group in sorted(by_stratum(items).items()):
        rng = random.Random("%d|%d|%s" % (seed, stratum[0], stratum[1]))
        shuffled = list(group)
        rng.shuffle(shuffled)
        ordered[stratum] = shuffled
    return ordered


def stratified_sample(items: Iterable[Paraphrase], per_stratum: int, seed: int) -> List[Paraphrase]:
    """Up to `per_stratum` paraphrases from each (task, cell) stratum."""
    picked = []
    for group in stratified_order(items, seed).values():
        picked.extend(group[:per_stratum])
    return sorted(picked, key=lambda p: p.pid)


def assign_init_states(
    sample: Iterable[Paraphrase], n_init: int, seed: int, rounds: int = 1
) -> Dict[str, List[int]]:
    """Give each sampled paraphrase `rounds` initial-state indices, balanced within its task.

    Within a task the paraphrases are shuffled and walk through a shuffled list of the n_init indices, so every initial
    state is used about equally often. The returned dict maps paraphrase id to its list of indices.
    """
    per_task: Dict[int, List[Paraphrase]] = {}
    for p in sample:
        per_task.setdefault(p.eval_id, []).append(p)
    out: Dict[str, List[int]] = {}
    for eval_id, group in sorted(per_task.items()):
        rng = random.Random("%d|init|%d" % (seed, eval_id))
        group = sorted(group, key=lambda p: p.pid)
        rng.shuffle(group)
        order = list(range(n_init))
        rng.shuffle(order)
        pos = 0
        for p in group:
            idxs = []
            for _ in range(rounds):
                idxs.append(order[pos % n_init])
                pos += 1
            out[p.pid] = idxs
    return out
