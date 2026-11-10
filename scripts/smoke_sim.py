#!/usr/bin/env python
"""Simulator smoke test. Run it on a GPU node before anything else. No model is loaded.

    python scripts/smoke_sim.py --out $VLADIAG_STORE/smoke/sim

It checks, for every LIBERO-Goal task: the environment builds and renders off-screen, the probe maps are complete, our
goal check agrees with LIBERO's, all ten goals are false at the saved initial state, and the fixture seed controls the
fixture positions. Then it runs the zero policy (nothing may change) and the random policy (the noise floor of the
labels) and writes their records. The last line is "SMOKE SIM OK" if everything passed.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np

from vladiag.analysis import label_record
from vladiag.envs import make_env, task_init_states
from vladiag.policies import make_policy
from vladiag.probes import SceneProbe
from vladiag.protocol import ENV_RESOLUTION, fixture_seed
from vladiag.records import EpisodeSpec, load_record, save_record
from vladiag.rollout import run_episode
from vladiag.tasks import N_TASKS, TASKS


def save_png(path: str, image: np.ndarray) -> None:
    try:
        import imageio

        imageio.imwrite(path, image)
    except Exception as error:  # the image is a convenience, not part of the test
        print("  (could not write %s: %s)" % (path, error))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", default="all", help='"all" or comma-separated eval ids')
    parser.add_argument("--random-episodes", type=int, default=2, help="random-policy episodes per task")
    parser.add_argument("--steps", type=int, default=120, help="steps per smoke episode")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    task_ids = list(range(N_TASKS)) if args.tasks == "all" else [int(x) for x in args.tasks.split(",")]

    import mujoco
    import robosuite

    print("python %s, numpy %s, mujoco %s, robosuite %s, MUJOCO_GL=%s" % (platform.python_version(), np.__version__, mujoco.__version__, robosuite.__version__, os.environ.get("MUJOCO_GL")))
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip())
    except Exception:
        print("nvidia-smi not available")

    problems = []
    rows = []
    for t in task_ids:
        started = time.time()
        env = make_env(t)
        states = task_init_states(t)
        env.seed(fixture_seed(t, 0))
        env.reset()
        obs = env.set_init_state(states[0])
        probe = SceneProbe(env)
        report = probe.self_check()
        image = obs["agentview_image"][::-1, ::-1]
        ok_render = image.shape == (ENV_RESOLUTION, ENV_RESOLUTION, 3) and float(image.std()) > 1.0
        save_png(os.path.join(args.out, "task%d_init0.png" % t), image)
        goals = probe.goals()
        print("task %d %-45s build+reset %.1fs  render %s  geoms %s  goals true at start: %s" % (t, TASKS[t].name, time.time() - started, "ok" if ok_render else "BAD", report["geoms_per_object"], np.where(goals)[0].tolist()), flush=True)
        if not ok_render:
            problems.append("task %d: off-screen image looks wrong (shape %s, std %.2f)" % (t, image.shape, float(image.std())))
        if goals.any():
            problems.append("task %d: goals %s already hold at initial state 0" % (t, np.where(goals)[0].tolist()))

        # The fixture seed must fix the fixture positions, and a different seed should move them (by up to 2 cm).
        positions = []
        for seed in (fixture_seed(t, 0), fixture_seed(t, 0), fixture_seed(t, 1)):
            env.seed(seed)
            env.reset()
            env.set_init_state(states[0])
            probe.refresh()
            positions.append(probe.fixture_positions())
        same = np.abs(positions[0] - positions[1]).max()
        moved = np.abs(positions[0] - positions[2]).max()
        print("  fixtures: same seed max diff %.2e m, other seed max diff %.4f m" % (same, moved))
        if same > 1e-12:
            problems.append("task %d: fixtures differ under the same seed (%.3e)" % (t, same))
        if moved == 0.0:
            print("  note: fixtures did not move under another seed. Check whether this LIBERO version samples them at reset.")

        for kind, n in (("zero", 1), ("random", args.random_episodes)):
            for k in range(n):
                spec = EpisodeSpec("smoke_%s/t%d_i%02d" % (kind, t, k), "smoke_" + kind, t, k, t, TASKS[t].instruction)
                policy = make_policy(kind) if kind == "zero" else make_policy("random", seed=k)
                arrays, meta = run_episode(env, policy, spec, states[k], probe=probe, max_steps=args.steps)
                save_record(args.out, spec, arrays, meta)
                row = label_record(load_record(os.path.join(args.out, spec.episode_id + ".npz")))
                rows.append(row)
                print("  %-6s episode %d: label %s, first contact %s, moved %s, %d steps in %.1fs (%.0f steps/s), env_done_mismatch %s" % (kind, k, row["code"], row["first_contact"] or "-", row["moved"] or "-", meta["steps"], meta["seconds"], meta["steps"] / max(meta["seconds"], 1e-9), meta["env_done_mismatch"]), flush=True)
                if meta["env_done_mismatch"]:
                    problems.append("task %d %s: goal probe and env done disagree on %d steps" % (t, kind, meta["env_done_mismatch"]))
                if kind == "zero" and (row["code"] != "D" or row["moved"]):
                    problems.append("task %d: the zero policy changed the scene (label %s, moved %s)" % (t, row["code"], row["moved"]))
        env.close()

    counts = {}
    for row in rows:
        if row["condition"] == "smoke_random":
            counts[row["code"]] = counts.get(row["code"], 0) + 1
    print("random-policy labels: %s" % json.dumps(counts, sort_keys=True))
    with open(os.path.join(args.out, "smoke_sim.json"), "w") as f:
        json.dump({"problems": problems, "random_labels": counts, "tasks": task_ids}, f, indent=2)
    if problems:
        print("SMOKE SIM FAILED:\n  " + "\n  ".join(problems))
        raise SystemExit(1)
    print("SMOKE SIM OK")


if __name__ == "__main__":
    main()
