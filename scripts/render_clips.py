#!/usr/bin/env python
"""Re-render clips of recorded episodes from their saved simulator states (needs the simulator, no model).

    python scripts/render_clips.py --run $VLADIAG_STORE/runs/oft_goal --key audit/key.csv --out audit/clips
    python scripts/render_clips.py --run ... --episodes paraphrase/t3_i17__obj_lexical_addition_deletion_eval3_ver2 --out clips

Every clip shows the last --last-steps recorded steps and then holds the final frame, so all clips have the same
length and a clip does not reveal by its length whether the success check ended the episode early. With --key the
files are named by clip id, so the person who labels them cannot see the episode or the checker outcome.
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

from vladiag.envs import make_env
from vladiag.probes import SceneProbe
from vladiag.records import load_record, record_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--key", default=None, help="audit key CSV with clip_id and episode_id columns")
    parser.add_argument("--episodes", default=None, help="comma-separated episode ids")
    parser.add_argument("--last-steps", type=int, default=120)
    parser.add_argument("--hold", type=int, default=20, help="frames that repeat the final frame")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--camera", default="agentview_image")
    args = parser.parse_args()

    import imageio

    if args.key:
        with open(args.key, newline="") as f:
            jobs = [(row["clip_id"], row["episode_id"]) for row in csv.DictReader(f)]
    elif args.episodes:
        jobs = [(e.replace("/", "__"), e) for e in args.episodes.split(",")]
    else:
        raise SystemExit("give --key or --episodes")
    os.makedirs(args.out, exist_ok=True)

    records = [(name, load_record(record_path(args.run, episode))) for name, episode in jobs]
    records.sort(key=lambda item: item[1]["spec"].init_task)
    env, env_task = None, None
    for name, record in records:
        spec, meta = record["spec"], record["meta"]
        if spec.init_task != env_task:
            if env is not None:
                env.close()
            env, env_task = make_env(spec.init_task), spec.init_task
        env.seed(meta["fixture_seed"])
        env.reset()
        states = record["sim_states"][-args.last_steps :]
        frames = []
        for i, state in enumerate(states):
            obs = env.set_init_state(state)
            if i == 0:
                drift = np.abs(SceneProbe(env).fixture_positions() - record["fixture_pos"]).max()
                if drift > 1e-9:
                    print("warning: %s fixtures differ from the recording by %.2e m" % (spec.episode_id, drift))
            frames.append(obs[args.camera][::-1, ::-1].copy())
        frames += [frames[-1]] * (args.hold + args.last_steps - len(states))
        imageio.mimwrite(os.path.join(args.out, name + ".mp4"), frames, fps=args.fps)
        print("%s  %d frames" % (name, len(frames)), flush=True)
    if env is not None:
        env.close()


if __name__ == "__main__":
    main()
