#!/usr/bin/env python
"""Run the episodes of a plan with one policy and write one record per episode.

    python scripts/run_eval.py --plan plans/canonical.jsonl --policy openvla_oft --out $VLADIAG_STORE/runs/oft_goal
    python scripts/run_eval.py --plan plans/paraphrase_pilot.jsonl --policy openvla_oft --out ... --shard 3/8

Episodes that already have a record are skipped, so a job that was killed or split into an array can be started again
with the same command. Records of all conditions of one model go under one --out folder, in a subfolder per condition.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import socket
import subprocess
import time

import numpy as np

from vladiag import __version__
from vladiag.policies import POLICY_NAMES, make_policy
from vladiag.protocol import MAX_STEPS, NUM_STEPS_WAIT
from vladiag.records import done_ids, read_plan, save_record, shard


def _git_commit() -> str:
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        dirty = subprocess.run(["git", "-C", root, "status", "--porcelain"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except Exception:
        return "unknown"


def _versions() -> dict:
    found = {"python": platform.python_version(), "numpy": np.__version__, "vladiag": __version__}
    for name in ("mujoco", "robosuite", "torch", "transformers", "tensorflow", "openpi-client"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return found


def _policy_kwargs(pairs) -> dict:
    kwargs = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        try:
            kwargs[key] = json.loads(value)
        except ValueError:
            kwargs[key] = value
    return kwargs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--policy", required=True, choices=POLICY_NAMES)
    parser.add_argument("--policy-arg", action="append", default=[], help="key=value passed to the policy, repeatable")
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", default="0/1", help="index/count, for array jobs")
    parser.add_argument("--limit", type=int, default=0, help="stop after this many new episodes (0 = no limit)")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--post-success-steps", type=int, default=20, help="extra policy steps after success (see PROTOCOL.md)")
    args = parser.parse_args()

    index, count = (int(x) for x in args.shard.split("/"))
    specs = shard(read_plan(args.plan), index, count)
    finished = done_ids(args.out)
    todo = sorted((s for s in specs if s.episode_id not in finished), key=lambda s: (s.init_task, s.episode_id))
    if args.limit:
        todo = todo[: args.limit]
    print("plan %s: %d episodes in shard %s, %d already done, %d to run" % (args.plan, len(specs), args.shard, len(specs) - len(todo), len(todo)), flush=True)
    if not todo:
        return

    # Import the simulator only now, so --help and an empty shard work anywhere.
    from vladiag.envs import make_env, task_init_states
    from vladiag.probes import SceneProbe
    from vladiag.rollout import run_episode

    policy = make_policy(args.policy, **_policy_kwargs(args.policy_arg))
    run_meta = {
        "plan": os.path.basename(args.plan),
        "policy": args.policy,
        "policy_info": getattr(policy, "info", {}),
        "shard": args.shard,
        "git_commit": _git_commit(),
        "host": socket.gethostname(),
        "versions": _versions(),
        "max_steps": args.max_steps,
        "num_steps_wait": NUM_STEPS_WAIT,
        "post_success_steps": args.post_success_steps,
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    os.makedirs(args.out, exist_ok=True)
    tag = "%s__shard%dof%d__%s" % (os.path.splitext(os.path.basename(args.plan))[0], index, count, time.strftime("%Y%m%d-%H%M%S"))
    with open(os.path.join(args.out, "run_meta__%s.json" % tag), "w") as f:
        json.dump(run_meta, f, indent=2, default=str)

    env, env_task, init_states, probe = None, None, None, None
    n_done, n_success, started = 0, 0, time.time()
    for spec in todo:
        if spec.init_task != env_task:
            if env is not None:
                env.close()
            env, env_task = make_env(spec.init_task), spec.init_task
            init_states = task_init_states(env_task)
            env.seed(0)
            env.reset()
            probe = SceneProbe(env)
            print("environment for task %d: %s" % (env_task, json.dumps(probe.self_check())), flush=True)
        if hasattr(policy, "seed_episode"):
            policy.seed_episode(spec.init_task * 100 + spec.init_idx)
        arrays, meta = run_episode(
            env, policy, spec, init_states[spec.init_idx], probe=probe,
            max_steps=args.max_steps, post_success_steps=args.post_success_steps,
        )  # fmt: skip
        meta.update(git_commit=run_meta["git_commit"], host=run_meta["host"], versions=_versions())
        if hasattr(policy, "prompt_as_sent"):
            meta["prompt_as_sent"] = policy.prompt_as_sent(spec.instruction)
        save_record(args.out, spec, arrays, meta)
        n_done += 1
        n_success += int(meta["success"])
        rate = (time.time() - started) / n_done
        print(
            "[%d/%d] %s  success=%d  steps=%d  %.1fs  (%.1fs/episode, about %.1f h left)  %r"
            % (n_done, len(todo), spec.episode_id, meta["success"], meta["steps"], meta["seconds"], rate, rate * (len(todo) - n_done) / 3600, spec.instruction[:60]),
            flush=True,
        )
    if env is not None:
        env.close()
    print("finished %d episodes, %d successes, %.2f h" % (n_done, n_success, (time.time() - started) / 3600), flush=True)


if __name__ == "__main__":
    main()
