#!/usr/bin/env python
"""Step 6 for pi0.5: the training data, LoRA training with paraphrased instructions, and serving the trained checkpoint.

Run from the openpi checkout with the openpi env, as scripts/carc/openpi_step6.sbatch does:

    uv run --frozen --no-sync python <repo>/scripts/openpi_step6.py lerobot --npz-dir $VLADIAG_STORE/datasets/libero_goal_npz
    uv run --frozen --no-sync python <repo>/scripts/openpi_step6.py train --arm aug --p 1.0 --steps 2000 --batch 16
    uv run --frozen --no-sync python <repo>/scripts/openpi_step6.py serve --arm aug --dir <checkpoint step dir> --port 8000

Added on 2026-12-02, after the OpenVLA-OFT results of step 6, to test the same fix on a second model (exploratory). The
design copies the OpenVLA-OFT runs as closely as openpi allows. Both arms continue from the released pi05_libero
checkpoint with LoRA on the 428 LIBERO-Goal demonstrations (libero_goal_no_noops, the data the OpenVLA-OFT arms used),
with the released normalization statistics. The augmentation arm (p = 1) sees every training instruction replaced by a
LIBERO-Para paraphrase of the same task from results/step6/train_paraphrases.json, the control (p = 0) sees the
training instructions. The swap runs on the prompt that openpi's PromptFromLeRobotTask sets, before the LIBERO repack
transform, so the rest of openpi's pipeline is unchanged. At inference the policy uses openpi's own data transforms,
which do not include the swap. The configs are registered when this file runs, so openpi's source stays unmodified.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import random
import runpy
import sys

STORE = os.environ.get("VLADIAG_STORE", "")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ID = "vladiag/libero_goal_no_noops"
PI05 = os.path.join(STORE, "openpi_data", "openpi-assets", "checkpoints", "pi05_libero")


@dataclasses.dataclass(frozen=True)
class PromptSwap:
    """Replace the prompt of a training sample by a random paraphrase of its task with probability p."""

    pool_path: str
    p: float
    seed: int = 645

    def __call__(self, data):
        state = PromptSwap._state.get(os.getpid())
        if state is None:
            with open(self.pool_path) as f:
                pool = json.load(f)
            state = PromptSwap._state[os.getpid()] = {"pool": pool, "rng": random.Random(self.seed + os.getpid()), "shown": 0}
        prompt = data["prompt"]
        text = prompt.item() if hasattr(prompt, "item") else str(prompt)
        key = " ".join(text.lower().split())
        if key not in state["pool"]:
            raise KeyError("no paraphrases for the training instruction %r" % text)
        if self.p > 0 and state["rng"].random() < self.p:
            new = state["rng"].choice(state["pool"][key])
            if state["shown"] < 3:
                print("instruction swap (pid %d): %r -> %r" % (os.getpid(), text, new), flush=True)
                state["shown"] += 1
            data = dict(data)
            data["prompt"] = new
        return data


PromptSwap._state = {}


def register(arm: str, p: float, pool: str, steps: int, batch: int, lr: float):
    from openpi import transforms as _transforms
    from openpi.models import pi0_config
    from openpi.training import config as _config
    from openpi.training import optimizer as _optimizer
    from openpi.training import weight_loaders

    @dataclasses.dataclass(frozen=True)
    class StepSixLiberoData(_config.LeRobotLiberoDataConfig):
        pool: str = ""
        p: float = 0.0

        def create(self, assets_dirs, model_config):
            dc = super().create(assets_dirs, model_config)
            swap = PromptSwap(self.pool, self.p)
            repack = _transforms.Group(inputs=[swap, *dc.repack_transforms.inputs], outputs=dc.repack_transforms.outputs)
            return dataclasses.replace(dc, repack_transforms=repack)

    model = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False,
                                 paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")  # fmt: skip
    cfg = _config.TrainConfig(
        name="pi05_libero_step6_%s" % arm,
        exp_name=arm,
        model=model,
        data=StepSixLiberoData(repo_id=REPO_ID, base_config=_config.DataConfig(prompt_from_task=True), extra_delta_transform=False,
                               assets=_config.AssetsConfig(assets_dir=os.path.join(PI05, "assets"), asset_id="physical-intelligence/libero"),
                               pool=pool, p=p),  # fmt: skip
        weight_loader=weight_loaders.CheckpointWeightLoader(os.path.join(PI05, "params")),
        freeze_filter=model.get_freeze_filter(),
        ema_decay=None,
        batch_size=batch,
        num_train_steps=steps,
        lr_schedule=_optimizer.CosineDecaySchedule(warmup_steps=min(100, steps // 10), peak_lr=lr, decay_steps=steps, decay_lr=lr / 10),
        save_interval=steps,
        keep_period=None,
        log_interval=25,
        checkpoint_base_dir=os.path.join(STORE, "step6", "openpi_ckpt"),
        assets_base_dir=os.path.join(STORE, "step6", "openpi_assets"),
        wandb_enabled=False,
        num_workers=4,
        overwrite=True,
    )
    _config._CONFIGS_DICT[cfg.name] = cfg
    return cfg


def cmd_lerobot(args):
    import numpy as np
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset

    out = pathlib.Path(HF_LEROBOT_HOME) / REPO_ID
    if out.exists():
        raise SystemExit("%s exists; remove it first" % out)
    ds = LeRobotDataset.create(
        repo_id=REPO_ID, robot_type="panda", fps=10,
        features={"image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
                  "wrist_image": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
                  "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
                  "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]}},
        image_writer_threads=10, image_writer_processes=5,
    )  # fmt: skip
    files = sorted(f for f in os.listdir(args.npz_dir) if f.endswith(".npz"))
    steps = 0
    for i, name in enumerate(files):
        ep = np.load(os.path.join(args.npz_dir, name))
        task = str(ep["task"])
        for t in range(len(ep["actions"])):
            ds.add_frame({"image": ep["image"][t], "wrist_image": ep["wrist_image"][t], "state": ep["state"][t],
                          "actions": ep["actions"][t], "task": task})  # fmt: skip
        ds.save_episode()
        steps += len(ep["actions"])
        if i % 50 == 0:
            print("episode %d of %d, %d steps" % (i, len(files), steps), flush=True)
    print("wrote %s: %d episodes, %d steps" % (out, len(files), steps), flush=True)


def cmd_train(args):
    cfg = register(args.arm, args.p, args.pool, args.steps, args.batch, args.lr)
    print("config %s: p %s, pool %s, %d steps, batch %d, peak lr %g, LoRA from %s" % (cfg.name, args.p, args.pool, args.steps, args.batch, args.lr, PI05), flush=True)
    sys.argv = ["scripts/train.py"]
    train = runpy.run_path("scripts/train.py", run_name="openpi_train")
    train["main"](cfg)


def cmd_serve(args):
    register(args.arm, 0.0, args.pool, args.steps, args.batch, args.lr)
    from openpi.serving import websocket_policy_server

    original = websocket_policy_server.WebsocketPolicyServer.__init__

    def local_init(self, policy, host="0.0.0.0", port=None, metadata=None):
        original(self, policy, host="127.0.0.1", port=port, metadata=metadata)

    websocket_policy_server.WebsocketPolicyServer.__init__ = local_init
    sys.argv = ["scripts/serve_policy.py", "--port", str(args.port), "policy:checkpoint",
                "--policy.config", "pi05_libero_step6_%s" % args.arm, "--policy.dir", args.dir]  # fmt: skip
    runpy.run_path("scripts/serve_policy.py", run_name="__main__")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("lerobot")
    a.add_argument("--npz-dir", required=True)
    for name in ("train", "serve"):
        b = sub.add_parser(name)
        b.add_argument("--arm", required=True, choices=("aug", "ctrl"))
        b.add_argument("--p", type=float, default=0.0)
        b.add_argument("--pool", default=os.path.join(REPO, "results", "step6", "train_paraphrases.json"))
        b.add_argument("--steps", type=int, default=2000)
        b.add_argument("--batch", type=int, default=16)
        b.add_argument("--lr", type=float, default=5e-5)
        if name == "serve":
            b.add_argument("--dir", required=True)
            b.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not STORE:
        raise SystemExit("set VLADIAG_STORE first")
    {"lerobot": cmd_lerobot, "train": cmd_train, "serve": cmd_serve}[args.cmd](args)


if __name__ == "__main__":
    main()
