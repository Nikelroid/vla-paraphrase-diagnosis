"""One evaluation episode with per-step probes.

The loop follows the public LIBERO evaluation of OpenVLA-OFT, openpi and LIBERO-Para (reset, load the saved initial
state, ten settling steps, at most 300 policy steps). Two things differ on purpose. The fixture seed is set before
every reset, so all conditions that share an initial-state key see the same scene. And the episode ends when the goal
of the reference task holds, which is the task the instruction asks for and not always the environment's own task.
"""

from __future__ import annotations

import collections
import time
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from .probes import SceneProbe, stack_rows
from .protocol import DUMMY_ACTION, MAX_STEPS, NUM_STEPS_WAIT, fixture_seed
from .records import EpisodeSpec


def run_episode(
    env,
    policy,
    spec: EpisodeSpec,
    init_state: np.ndarray,
    probe: Optional[SceneProbe] = None,
    max_steps: int = MAX_STEPS,
    num_steps_wait: int = NUM_STEPS_WAIT,
    frame_hook: Optional[Callable[[Dict], None]] = None,
    post_success_steps: int = 0,
) -> Tuple[Dict[str, np.ndarray], Dict]:
    """Run one episode and return (arrays, meta). `policy.act(obs, instruction)` returns a chunk of 7-D actions.

    Success follows LIBERO's rule: the first step at which the reference goal holds. With `post_success_steps` the
    policy keeps acting for that many extra steps after success. Success and its step do not change, but the log then
    shows whether the goal still holds a moment later (meta["goal_held"]).
    """
    probe = probe or SceneProbe(env)
    seed = fixture_seed(spec.init_task, spec.init_idx)
    started = time.time()

    env.seed(seed)
    env.reset()
    obs = env.set_init_state(init_state)
    probe.refresh()  # reset rebuilds the simulator, so the geom and joint maps are read again
    policy.reset()
    for _ in range(num_steps_wait):
        obs, _, _, _ = env.step(list(DUMMY_ACTION))
    if frame_hook is not None:
        frame_hook(obs)

    rows = [probe.snapshot(obs)]
    actions, env_done, chunk_starts = [], [], []
    queue = collections.deque()
    success, success_step, extra_left = False, None, int(post_success_steps)
    infer_seconds = 0.0

    # A goal that already holds before the first action ends the episode at once, as LIBERO's own loop would.
    if spec.ref_task is not None and rows[0]["goals"][spec.ref_task]:
        success, success_step = True, 0

    for step in range(max_steps + int(post_success_steps)):
        if success:
            if extra_left <= 0:
                break
            extra_left -= 1
        elif step >= max_steps:
            break
        if not queue:
            chunk_starts.append(step)
            t0 = time.time()
            chunk = policy.act(obs, spec.instruction)
            infer_seconds += time.time() - t0
            if len(chunk) == 0:
                raise RuntimeError("policy %s returned an empty action chunk" % getattr(policy, "name", "?"))
            queue.extend(chunk)
        action = np.asarray(queue.popleft(), dtype=np.float64)
        obs, _, done, _ = env.step(action.tolist())
        actions.append(action.astype(np.float32))
        env_done.append(bool(done))
        rows.append(probe.snapshot(obs))
        if frame_hook is not None:
            frame_hook(obs)
        if not success and spec.ref_task is not None and rows[-1]["goals"][spec.ref_task]:
            success, success_step = True, len(actions)

    arrays = stack_rows(rows)
    arrays["actions"] = np.stack(actions, axis=0) if actions else np.zeros((0, 7), dtype=np.float32)
    arrays["env_done"] = np.asarray(env_done, dtype=bool)
    arrays["chunk_starts"] = np.asarray(chunk_starts, dtype=np.int64)
    arrays["fixture_pos"] = probe.fixture_positions()

    # LIBERO's own flag must agree with our probe for the environment's task at every step.
    env_task = probe.env_task()
    mismatch = None
    if env_task is not None and len(env_done):
        mismatch = int((arrays["goals"][1:, env_task] != arrays["env_done"]).sum())

    goal_held = None
    if success and post_success_steps > 0:
        goal_held = bool(arrays["goals"][-1, spec.ref_task])
    meta = {
        "success": bool(success),
        "success_step": success_step,
        "goal_held": goal_held,
        "post_success_steps": int(post_success_steps),
        "steps": int(len(actions)),
        "max_steps": int(max_steps),
        "num_steps_wait": int(num_steps_wait),
        "fixture_seed": int(seed),
        "policy": getattr(policy, "name", type(policy).__name__),
        "policy_info": getattr(policy, "info", {}),
        "env_task": env_task,
        "env_done_mismatch": mismatch,
        "joint_names": list(probe.joint_names),
        "seconds": round(time.time() - started, 3),
        "infer_seconds": round(infer_seconds, 3),
    }
    return arrays, meta
