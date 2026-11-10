import math

import numpy as np
import pytest

from vladiag import stats
from vladiag.canonicalize import HashingEncoder, NearestInstruction, retrieval_report, retrieval_rows
from vladiag.paraphrases import load_metadata_csv
from vladiag.tasks import canonical_instructions


def test_norm_ppf():
    assert abs(stats.norm_ppf(0.975) - 1.959963984540054) < 1e-9
    assert abs(stats.norm_ppf(0.5)) < 1e-12
    assert abs(stats.norm_ppf(0.001) + 3.090232306167813) < 1e-9
    with pytest.raises(ValueError):
        stats.norm_ppf(1.0)


def test_wilson():
    lo, hi = stats.wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 5e-4
    lo, hi = stats.wilson(50, 100)
    assert abs(lo - 0.4038) < 5e-4 and abs(hi - 0.5962) < 5e-4
    assert stats.wilson(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        stats.wilson(5, 3)


def test_exact_tests():
    assert stats.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert stats.mcnemar_exact(5, 0) == pytest.approx(0.0625)
    assert stats.mcnemar_exact(3, 3) == 1.0
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.binom_two_sided_half(1, 10) == pytest.approx(2 * 11 / 1024)


def test_paired_table():
    a = {"k1": True, "k2": True, "k3": False, "k4": True, "x": True}
    b = {"k1": True, "k2": False, "k3": False, "k4": False, "y": True}
    table = stats.paired_table(a, b)
    assert (table["n"], table["both"], table["only_a"], table["only_b"], table["neither"]) == (4, 1, 2, 0, 1)
    assert table["rate_a"] == 0.75 and table["rate_b"] == 0.25 and table["diff_a_minus_b"] == 0.5
    assert table["p_mcnemar_exact"] == pytest.approx(0.5)


def test_bootstrap_and_shares():
    values = np.array([1.0] * 70 + [0.0] * 30)
    lo, hi = stats.bootstrap_ci(len(values), lambda idx: float(values[idx].mean()), n_boot=500, seed=1)
    assert lo < 0.7 < hi and hi - lo < 0.25
    strata = ["a"] * 70 + ["b"] * 30
    lo, hi = stats.bootstrap_ci(len(values), lambda idx: float(values[idx].mean()), n_boot=50, seed=1, strata=strata)
    assert lo == hi == pytest.approx(0.7), "resampling within constant strata cannot change the mean"
    rows = stats.share_table(["A", "A", "C", "Z"], ("A", "B", "C"))
    assert [(r["code"], r["count"]) for r in rows] == [("A", 2), ("B", 0), ("C", 1), ("other", 1)]
    assert rows[0]["share"] == 0.5 and rows[0]["lo"] < 0.5 < rows[0]["hi"]


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert stats.holm([]) == []


def test_hashing_encoder_and_lookup():
    encoder = HashingEncoder()
    emb = encoder.encode(["put the bowl on the plate", "", "Put the BOWL on the plate!"])
    assert emb.shape == (3, 512) and math.isclose(float(np.linalg.norm(emb[0])), 1.0)
    assert float(np.linalg.norm(emb[1])) == 0.0 and np.allclose(emb[0], emb[2])

    index = NearestInstruction(encoder)
    canon = canonical_instructions()
    lookup = index.lookup(canon)
    assert lookup.index.tolist() == list(range(10)) and np.allclose(lookup.score, 1.0) and (lookup.margin > 0).all()
    assert index.canonicalize(["please put the bowl on the plate now", "kindly turn on the stove"]) == [canon[3], canon[9]]
    with pytest.raises(ValueError):
        NearestInstruction(encoder, ["only one"])


def test_retrieval_report(metadata_csv):
    paraphrases = load_metadata_csv(metadata_csv)
    index = NearestInstruction(HashingEncoder())
    lookup = index.lookup([p.text for p in paraphrases])
    report = retrieval_report(paraphrases, lookup)
    assert report["n"] == 130 and 0.5 < report["accuracy"] <= 1.0
    assert sum(sum(row) for row in report["confusion"]) == 130
    assert set(report["per_axis"]) == {"act", "obj", "comp"}
    assert sum(v["n"] for v in report["per_task"].values()) == 130
    assert sum(v["n"] for v in report["per_cell"].values()) == 130 and len(report["per_cell"]) == 4
    rows = retrieval_rows(paraphrases, lookup, index.candidates)
    assert len(rows) == 130 and sum(r["correct"] for r in rows) == report["correct"]
    assert rows[0]["retrieved_instruction"] in canonical_instructions()
