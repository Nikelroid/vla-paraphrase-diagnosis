"""Training-free canonicalization: map an instruction to the nearest training instruction by text embedding.

The encoder is frozen and is never tuned on LIBERO-Para. The default is all-mpnet-base-v2 from Sentence-Transformers,
as fixed in the proposal. The lookup recovers success whether a model fails because it misreads the task or because
the reworded text shifts its action pathway, so it is a baseline and not a test between those two explanations.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .paraphrases import Paraphrase
from .tasks import N_TASKS, canonical_instructions

DEFAULT_ENCODER = "sentence-transformers/all-mpnet-base-v2"


class HashingEncoder:
    """Bag-of-words hashing encoder. Deterministic and dependency-free.

    It is the test double for the real encoder and also a lexical-overlap baseline: a paraphrase that shares no word
    with its canonical instruction cannot be retrieved by it.
    """

    name = "hashing-bow"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float64)
        for i, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        return _normalize(out)


class SentenceTransformerEncoder:
    """Frozen Sentence-Transformers encoder. Imported lazily so the core package needs only NumPy."""

    def __init__(self, name: str = DEFAULT_ENCODER, device: Optional[str] = None, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self.name = name
        self.batch_size = batch_size
        self.model = SentenceTransformer(name, device=device)
        self.model.eval()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        emb = self.model.encode(
            list(texts), batch_size=self.batch_size, convert_to_numpy=True, normalize_embeddings=True
        )
        return np.asarray(emb, dtype=np.float64)


def _normalize(x: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0.0] = 1.0
    return x / norm


@dataclass
class Lookup:
    index: np.ndarray  # [n] index of the nearest candidate
    score: np.ndarray  # [n] cosine similarity to it
    margin: np.ndarray  # [n] top-1 minus top-2 similarity
    scores: np.ndarray  # [n, n_candidates]


class NearestInstruction:
    """Cosine nearest neighbor over a fixed list of candidate instructions."""

    def __init__(self, encoder, candidates: Optional[Sequence[str]] = None):
        self.encoder = encoder
        self.candidates = list(candidates) if candidates is not None else canonical_instructions()
        if len(self.candidates) < 2:
            raise ValueError("need at least two candidate instructions")
        self.candidate_emb = _normalize(np.asarray(encoder.encode(self.candidates), dtype=np.float64))

    def lookup(self, texts: Sequence[str]) -> Lookup:
        emb = _normalize(np.asarray(self.encoder.encode(list(texts)), dtype=np.float64))
        scores = emb @ self.candidate_emb.T
        order = np.argsort(-scores, axis=1, kind="stable")
        rows = np.arange(len(texts))
        top1, top2 = scores[rows, order[:, 0]], scores[rows, order[:, 1]]
        return Lookup(index=order[:, 0], score=top1, margin=top1 - top2, scores=scores)

    def canonicalize(self, texts: Sequence[str]) -> List[str]:
        return [self.candidates[i] for i in self.lookup(texts).index]


def retrieval_report(paraphrases: Sequence[Paraphrase], lookup: Lookup, n_candidates: int = N_TASKS) -> Dict:
    """Accuracy of the lookup against the task each paraphrase was written for.

    The candidate list must start with the ten LIBERO-Goal instructions in eval-id order. Extra candidates (for example
    the instructions of the other LIBERO suites) may follow and count as errors when retrieved.
    """
    truth = np.array([p.eval_id for p in paraphrases])
    pred = np.asarray(lookup.index)
    correct = pred == truth

    def rate(mask) -> Dict:
        n = int(mask.sum())
        k = int((correct & mask).sum())
        return {"n": n, "correct": k, "accuracy": (k / n) if n else None}

    report = {
        "n": int(len(truth)),
        "correct": int(correct.sum()),
        "accuracy": float(correct.mean()) if len(truth) else None,
        "per_task": {},
        "per_axis": {},
        "per_obj_type": {},
        "per_act_type": {},
        "per_cell": {},
        "confusion": np.zeros((N_TASKS, n_candidates), dtype=int).tolist(),
        "margin_mean_correct": float(lookup.margin[correct].mean()) if correct.any() else None,
        "margin_mean_wrong": float(lookup.margin[~correct].mean()) if (~correct).any() else None,
    }
    confusion = np.zeros((N_TASKS, n_candidates), dtype=int)
    for t, p in zip(truth, pred):
        confusion[t, p] += 1
    report["confusion"] = confusion.tolist()

    for t in range(N_TASKS):
        report["per_task"][str(t)] = rate(truth == t)
    for field, target in (("axis", "per_axis"), ("obj_type", "per_obj_type"), ("act_type", "per_act_type")):
        values = np.array([getattr(p.key, field) for p in paraphrases])
        for v in sorted(set(values.tolist())):
            report[target][v] = rate(values == v)
    cells = np.array([p.key.cell for p in paraphrases])
    for c in sorted(set(cells.tolist())):
        report["per_cell"][c] = rate(cells == c)
    return report


def retrieval_rows(paraphrases: Sequence[Paraphrase], lookup: Lookup, candidates: Sequence[str]) -> List[Dict]:
    """One row per paraphrase, for the CSV that the canonicalized condition is built from."""
    rows = []
    for i, p in enumerate(paraphrases):
        j = int(lookup.index[i])
        rows.append(
            {
                "pid": p.pid,
                "eval_id": p.eval_id,
                "retrieved": j,
                "correct": int(j == p.eval_id),
                "score": "%.6f" % float(lookup.score[i]),
                "margin": "%.6f" % float(lookup.margin[i]),
                "text": p.text,
                "retrieved_instruction": candidates[j],
            }
        )
    return rows
