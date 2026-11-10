#!/usr/bin/env python
"""Compare the saved initial states of the ten LIBERO-Goal tasks. CPU only, no simulator, no torch.

    python scripts/check_init_states.py --init-root third_party/LIBERO-Para/libero/libero/init_files

Checks that every task has 50 states of dimension 79, reports which dimensions vary, tests whether tasks share states
(they do not, so a counterfactual instruction needs its own rollouts), and checks that LIBERO-Para's eval<i> files equal
the LIBERO-Goal files in alphabetical order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np

from vladiag.initstates import goal_init_path, load_init_states
from vladiag.protocol import N_INIT_STATES, STATE_DIM
from vladiag.tasks import N_TASKS, TASKS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init-root", required=True, help="LIBERO init_files directory")
    parser.add_argument("--out", default=None, help="optional JSON report path")
    args = parser.parse_args()

    states = [load_init_states(goal_init_path(args.init_root, t)) for t in range(N_TASKS)]
    for t, s in zip(TASKS, states):
        assert s.shape == (N_INIT_STATES, STATE_DIM), "%s has shape %s" % (t.name, s.shape)
        print("%d  %-45s %s  md5 %s" % (t.eval_id, t.name, s.shape, hashlib.md5(s.tobytes()).hexdigest()[:8]))

    varying = sorted(set(np.where(np.concatenate(states).std(axis=0) > 1e-9)[0].tolist()))
    rows = [set(hashlib.md5(r.tobytes()).hexdigest() for r in s) for s in states]
    shared = sum(len(rows[a] & rows[b]) for a in range(N_TASKS) for b in range(a + 1, N_TASKS))
    within = float(np.mean([s[:, varying].std(axis=0).mean() for s in states]))
    across = float(np.mean([np.abs(states[a][:, varying] - states[b][:, varying]).mean() for a in range(N_TASKS) for b in range(a + 1, N_TASKS)]))

    para_equal = None
    para_dir = os.path.join(args.init_root, "libero_para")
    if os.path.isdir(para_dir):
        para_equal = all(
            np.array_equal(load_init_states(os.path.join(para_dir, "eval%d.pruned_init" % t)), states[t]) for t in range(N_TASKS)
        )

    report = {
        "n_tasks": N_TASKS,
        "states_per_task": N_INIT_STATES,
        "state_dim": STATE_DIM,
        "varying_dims": varying,
        "states_shared_between_tasks": shared,
        "mean_within_task_std_on_varying_dims": within,
        "mean_abs_diff_between_tasks_same_index": across,
        "libero_para_files_equal_libero_goal": para_equal,
    }
    print(json.dumps(report, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(report, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
