#!/usr/bin/env python
"""Stage 1 of the pi0.5 training data for step 6: dump the LIBERO-Goal demonstrations from RLDS into one npz per episode.

    python scripts/step6_dump_rlds.py --data-dir $VLADIAG_STORE/datasets/modified_libero_rlds --out $VLADIAG_STORE/datasets/libero_goal_npz

Run with the simulator env (it has tensorflow_datasets). Added 2026-12-02. These are the same 428 demonstrations that the
OpenVLA-OFT runs of step 6 trained on (libero_goal_no_noops). openpi's examples/libero/convert_libero_data_to_lerobot.py
reads the same fields; its LeRobot writer needs the openpi env, so scripts/step6_lerobot_goal.py does stage 2 there.
"""

import argparse
import os

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--name", default="libero_goal_no_noops")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    import tensorflow as tf
    import tensorflow_datasets as tfds

    tf.config.set_visible_devices([], "GPU")
    os.makedirs(args.out, exist_ok=True)
    ds = tfds.load(args.name, data_dir=args.data_dir, split="train")
    n_steps = 0
    for i, episode in enumerate(ds):
        cols = {"image": [], "wrist_image": [], "state": [], "actions": [], "task": []}
        for step in episode["steps"].as_numpy_iterator():
            cols["image"].append(step["observation"]["image"])
            cols["wrist_image"].append(step["observation"]["wrist_image"])
            cols["state"].append(step["observation"]["state"])
            cols["actions"].append(step["action"])
            cols["task"].append(step["language_instruction"].decode())
        tasks = set(cols["task"])
        assert len(tasks) == 1, tasks
        np.savez_compressed(os.path.join(args.out, "ep_%04d.npz" % i), image=np.stack(cols["image"]).astype(np.uint8),
                            wrist_image=np.stack(cols["wrist_image"]).astype(np.uint8), state=np.stack(cols["state"]).astype(np.float32),
                            actions=np.stack(cols["actions"]).astype(np.float32), task=np.asarray(cols["task"][0]))  # fmt: skip
        n_steps += len(cols["task"])
        if i % 50 == 0:
            print("episode %d, %d steps so far" % (i, n_steps), flush=True)
    print("wrote %d episodes, %d steps to %s" % (i + 1, n_steps, args.out), flush=True)


if __name__ == "__main__":
    main()
