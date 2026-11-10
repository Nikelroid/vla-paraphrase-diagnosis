"""Trajectory-based failure classes, as a baseline to compare with the state-based labels of taxonomy.py.

This reimplements the rule of LIBERO-Para (Near-GT and Far-GT) and of its CALVIN-Para extension (Cross-NearGT), read
from calvin-para/paraphrase_eval/analysis/compute_neargt_fargt_v2.py in the LIBERO-Para repository:

    1. Resample each end-effector path to 50 points.
    2. Per task, average the successful baseline paths into a reference path, and set tau to the largest DTW
       distance from a successful path to that reference.
    3. A failed episode is Near-GT if its DTW distance to the reference of its own task is at most tau,
       Cross-NearGT if it is inside the envelope of another task, and Far-GT (unmatched) otherwise.

Their code uses the approximate fastdtw. This module uses exact DTW with the same cost and the same normalization
(path cost divided by the 50 points), so small differences near the threshold are possible. LIBERO-Goal has one
placement mode per task, so one envelope per task is used (CALVIN-Para needs two for its block tasks).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

N_RESAMPLE = 50


def resample(path: np.ndarray, n: int = N_RESAMPLE) -> np.ndarray:
    """Linear resampling of a [T, 3] path to n points over normalized time."""
    path = np.asarray(path, dtype=float)
    if len(path) == 0:
        return np.zeros((n, 3))
    if len(path) == 1:
        return np.tile(path[0], (n, 1))
    old_t, new_t = np.linspace(0, 1, len(path)), np.linspace(0, 1, n)
    return np.stack([np.interp(new_t, old_t, path[:, d]) for d in range(path.shape[1])], axis=1)


def dtw(a: np.ndarray, b: np.ndarray) -> float:
    """Exact DTW with Euclidean cost, divided by len(a)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / n)


def build_envelopes(success_paths: Dict[int, Sequence[np.ndarray]]) -> Dict[int, Dict]:
    """Reference path and tau per task from successful baseline episodes ({task: [paths]})."""
    envelopes = {}
    for task_id, paths in sorted(success_paths.items()):
        if not len(paths):
            continue
        resampled = [resample(p) for p in paths]
        reference = np.mean(resampled, axis=0)
        distances = [dtw(p, reference) for p in resampled]
        envelopes[task_id] = {"reference": reference, "tau": float(max(distances)), "n": len(resampled)}
    return envelopes


def classify(path: np.ndarray, ref_task: int, envelopes: Dict[int, Dict]) -> Tuple[str, Optional[int], Dict[int, float]]:
    """Class of one failed episode: ("near", None), ("cross", other task) or ("far", None), plus all distances."""
    if ref_task not in envelopes:
        raise KeyError("no envelope for task %d (no successful baseline episode)" % ref_task)
    resampled = resample(path)
    distances = {t: dtw(resampled, env["reference"]) for t, env in envelopes.items()}
    if distances[ref_task] <= envelopes[ref_task]["tau"]:
        return "near", None, distances
    inside: List[Tuple[float, int]] = []
    for t, env in envelopes.items():
        if t != ref_task and distances[t] <= env["tau"]:
            inside.append((distances[t] / env["tau"] if env["tau"] > 0 else 0.0, t))
    if inside:
        return "cross", min(inside)[1], distances
    return "far", None, distances
