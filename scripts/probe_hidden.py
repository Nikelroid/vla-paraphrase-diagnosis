#!/usr/bin/env python
"""Hidden states of OpenVLA-OFT at the first step of each episode, to test where a reworded task is lost. GPU job.

    python scripts/probe_hidden.py --plan plans/canonical.jsonl --plan plans/paraphrase_main.jsonl \\
        --plan plans/empty.jsonl --out $VLADIAG_STORE/probe/oft_goal/hidden.npz

Added on 2026-12-02, after the main results (exploratory). The scene of every episode is set up exactly as in
vladiag.rollout.run_episode: fixture seed, reset, saved initial state and ten settling steps. The scene does not depend
on the instruction, so it is built once per initial-state key and the policy is then called once per episode of that
key, with the episode's instruction. A forward hook on the language model keeps the hidden states after every fourth
layer in two spans, each averaged over its tokens: the prompt tokens, and the action positions that the action head
reads (the slice of _regression_or_discrete_prediction in modeling_prismatic.py). The first action chunk is stored too,
so it can be compared with the first chunk of the recorded episode. scripts/probe_analysis.py reads the output.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import socket
import time

import numpy as np

from vladiag.policies import make_policy
from vladiag.protocol import DUMMY_ACTION, NUM_STEPS_WAIT, fixture_seed
from vladiag.records import read_plan

LAYERS = (0, 4, 8, 12, 16, 20, 24, 28, 32)  # index into hidden_states: 0 = embeddings, k = after decoder layer k
ACTION_TOKENS = 56  # ACTION_DIM * NUM_ACTIONS_CHUNK for LIBERO (7 x 8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="append", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--checkpoint", default=None, help="policy checkpoint (default: the released LIBERO-Goal one)")
    parser.add_argument("--limit-keys", type=int, default=0, help="only the first N initial-state keys (smoke test)")
    args = parser.parse_args()

    specs = [s for path in args.plan for s in read_plan(path)]
    by_key = collections.OrderedDict()
    for s in sorted(specs, key=lambda s: (s.init_task, s.init_idx, s.episode_id)):
        by_key.setdefault((s.init_task, s.init_idx), []).append(s)
    keys = list(by_key)[: args.limit_keys] if args.limit_keys else list(by_key)
    print("%d episodes in %d initial-state keys from %s" % (sum(len(by_key[k]) for k in keys), len(keys), args.plan), flush=True)

    from vladiag.envs import make_env, task_init_states

    policy = make_policy("openvla_oft", **({"checkpoint": args.checkpoint} if args.checkpoint else {}))
    model = policy.model
    vb = model.vision_backbone
    num_patches = vb.get_num_patches() * vb.get_num_images_in_input() + 1  # + proprio token, as in predict_action
    seen = {}

    original_predict = model.predict_action

    def predict(*a, **kw):
        seen["prompt_tokens"] = int(kw["input_ids"].shape[-1]) - 1  # NUM_PROMPT_TOKENS of predict_action
        return original_predict(*a, **kw)

    model.predict_action = predict

    def hook(module, inputs, output):
        hs = output.hidden_states
        p = seen["prompt_tokens"]
        a0 = num_patches + p  # first action position read by the action head
        seen["prompt"] = np.stack([hs[k][0, num_patches + 1 : a0].float().mean(0).cpu().numpy() for k in LAYERS])
        seen["action"] = np.stack([hs[k][0, a0 : a0 + ACTION_TOKENS].float().mean(0).cpu().numpy() for k in LAYERS])
        seen["seq_len"] = int(hs[-1].shape[1])

    handle = model.language_model.register_forward_hook(hook)

    rows = collections.defaultdict(list)
    env, env_task, init_states, started = None, None, None, time.time()
    for n, key in enumerate(keys):
        task, idx = key
        if task != env_task:
            if env is not None:
                env.close()
            env, env_task = make_env(task), task
            init_states = task_init_states(task)
            env.seed(0)
            env.reset()
        env.seed(fixture_seed(task, idx))
        env.reset()
        obs = env.set_init_state(init_states[idx])
        for _ in range(NUM_STEPS_WAIT):
            obs, _, _, _ = env.step(list(DUMMY_ACTION))
        for spec in by_key[key]:
            policy.reset()
            seen.clear()
            chunk = policy.act(obs, spec.instruction)
            rows["episode_id"].append(spec.episode_id)
            rows["condition"].append(spec.condition)
            rows["instruction"].append(spec.instruction)
            rows["init_task"].append(task)
            rows["init_idx"].append(idx)
            rows["ref_task"].append(-1 if spec.ref_task is None else spec.ref_task)
            rows["prompt_tokens"].append(seen["prompt_tokens"])
            rows["seq_len"].append(seen["seq_len"])
            rows["prompt"].append(seen["prompt"].astype(np.float16))
            rows["action"].append(seen["action"].astype(np.float16))
            rows["first_chunk"].append(np.stack(chunk).astype(np.float32))
        if n % 25 == 0 or n + 1 == len(keys):
            done = len(rows["episode_id"])
            print("[%d/%d keys] %d episodes, %.0f s" % (n + 1, len(keys), done, time.time() - started), flush=True)
    handle.remove()
    env.close()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    out = {k: np.asarray(v) for k, v in rows.items()}
    out["layers"] = np.asarray(LAYERS)
    out["meta_json"] = np.asarray(json.dumps({
        "plans": args.plan, "checkpoint": policy.info.get("checkpoint"), "policy_info": policy.info, "num_patches": num_patches,
        "action_tokens": ACTION_TOKENS, "host": socket.gethostname(), "seconds": round(time.time() - started, 1),
        "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, default=str))  # fmt: skip
    np.savez(args.out, **out)
    print("wrote %s: %d episodes, prompt %s, action %s" % (args.out, len(out["episode_id"]), out["prompt"].shape, out["action"].shape), flush=True)


if __name__ == "__main__":
    main()
