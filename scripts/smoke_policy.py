#!/usr/bin/env python
"""Model smoke test: load a policy, run a few canonical episodes, and repeat one of them to test determinism.

    python scripts/smoke_policy.py --policy openvla_oft --out $VLADIAG_STORE/smoke/oft
    python scripts/smoke_policy.py --policy openpi --policy-arg port=8000 --out $VLADIAG_STORE/smoke/pi05

Prints success, steps and time per policy call for each episode, saves the records and a video of each episode, and
reports whether the repeated episode produced the same actions. A canonical episode of these checkpoints should succeed
almost always (published LIBERO-Goal success is about 98 percent for both models).
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from vladiag.envs import make_env, task_init_states
from vladiag.policies import POLICY_NAMES, make_policy
from vladiag.probes import SceneProbe
from vladiag.records import EpisodeSpec, save_record
from vladiag.rollout import run_episode
from vladiag.tasks import TASKS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", required=True, choices=POLICY_NAMES)
    parser.add_argument("--policy-arg", action="append", default=[])
    parser.add_argument("--out", required=True)
    parser.add_argument("--tasks", default="3,9,1", help="comma-separated eval ids")
    parser.add_argument("--init", type=int, default=0)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    kwargs = {}
    for pair in args.policy_arg:
        key, _, value = pair.partition("=")
        try:
            kwargs[key] = json.loads(value)
        except ValueError:
            kwargs[key] = value
    policy = make_policy(args.policy, **kwargs)
    print("policy: %s %s" % (policy.name, json.dumps(policy.info, default=str)), flush=True)

    task_ids = [int(x) for x in args.tasks.split(",")]
    first_actions = None
    for n, t in enumerate(task_ids + task_ids[:1]):  # the first task runs twice
        env = make_env(t)
        states = task_init_states(t)
        env.seed(0)
        env.reset()
        probe = SceneProbe(env)
        frames = []
        repeat = n == len(task_ids)
        spec = EpisodeSpec("smoke_%s/t%d_i%02d%s" % (policy.name, t, args.init, "_repeat" if repeat else ""), "smoke", t, args.init, t, TASKS[t].instruction)
        hook = None if args.no_video else (lambda obs, frames=frames: frames.append(obs["agentview_image"][::-1, ::-1].copy()))
        arrays, meta = run_episode(env, policy, spec, states[args.init], probe=probe, frame_hook=hook, post_success_steps=20)
        save_record(args.out, spec, arrays, meta)
        calls = max(len(arrays["chunk_starts"]), 1)
        print("task %d %r: success=%s steps=%s goal_held=%s  %.1fs total, %.3fs per policy call, env_done_mismatch=%s" % (t, spec.instruction, meta["success"], meta["success_step"], meta["goal_held"], meta["seconds"], meta["infer_seconds"] / calls, meta["env_done_mismatch"]), flush=True)
        if frames:
            try:
                import imageio

                imageio.mimwrite(os.path.join(args.out, spec.episode_id.replace("/", "__") + ".mp4"), frames, fps=20)
            except Exception as error:
                print("  (no video: %s)" % error)
        if n == 0:
            first_actions = arrays["actions"]
        if repeat:
            m = min(len(first_actions), len(arrays["actions"]))
            same = len(first_actions) == len(arrays["actions"]) and np.array_equal(first_actions, arrays["actions"])
            diff = float(np.abs(first_actions[:m] - arrays["actions"][:m]).max()) if m else 0.0
            print("repeat of task %d: identical actions=%s, max abs difference over the common steps=%.3e" % (t, same, diff))
        env.close()
    print("SMOKE POLICY DONE")


if __name__ == "__main__":
    main()
