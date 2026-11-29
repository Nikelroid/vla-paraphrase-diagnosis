"""OpenVLA-OFT adapter for the public LIBERO checkpoints.

The calls and settings copy LIBERO-Para's eval_openvla_oft.py, which wraps the utilities of the openvla-oft
repository: L1-regression action head, two input images, proprioception, center crop and chunks of 8 open-loop actions.
The openvla-oft checkout is found through the OPENVLA_OFT_ROOT environment variable or the `repo_root` argument.

Not tested off the cluster. scripts/smoke_policy.py is the first thing to run after the environment is built.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional

import numpy as np

DEFAULT_CHECKPOINT = "moojink/openvla-7b-oft-finetuned-libero-goal"


class _Config:
    """The fields that the openvla-oft evaluation utilities read."""

    def __init__(self, checkpoint: str, unnorm_key: str, seed: int):
        self.model_family = "openvla"
        self.pretrained_checkpoint = checkpoint
        self.use_l1_regression = True
        self.use_diffusion = False
        self.num_diffusion_steps = 50
        self.use_film = False
        self.num_images_in_input = 2
        self.use_proprio = True
        self.center_crop = True
        self.num_open_loop_steps = 8
        self.unnorm_key = unnorm_key
        self.load_in_8bit = False
        self.load_in_4bit = False
        self.task_suite_name = "libero_goal"
        self.num_steps_wait = 10
        self.num_trials_per_task = 1
        self.initial_states_path = "DEFAULT"
        self.env_img_res = 256
        self.lora_rank = 32
        self.run_id_note = None
        self.local_log_dir = "./experiments/logs"
        self.use_wandb = False
        self.wandb_entity = ""
        self.wandb_project = ""
        self.seed = seed
        self.my_output_attentions = False


class OpenVLAOFTPolicy:
    name = "openvla_oft"

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        repo_root: Optional[str] = None,
        unnorm_key: str = "libero_goal",
        seed: int = 7,
    ):
        repo_root = repo_root or os.environ.get("OPENVLA_OFT_ROOT")
        if not repo_root or not os.path.isdir(repo_root):
            raise RuntimeError("set OPENVLA_OFT_ROOT to the openvla-oft checkout (see scripts/carc/env.sh)")
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        # A repeated episode must give the same actions (docs/PROTOCOL.md, section 3). In the first smoke test on a V100,
        # the second chunk of a repeated episode differed by up to 1.6e-3 although the simulator state was identical.
        # These settings ask cuBLAS and PyTorch for deterministic kernels. The variable must be set before CUDA starts.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch

        cuda_started_before = bool(torch.cuda.is_initialized())
        torch.use_deterministic_algorithms(True, warn_only=True)

        # LIBERO's saved initial states are pickled NumPy arrays, which newer torch.load refuses by default.
        if not getattr(torch.load, "_vladiag_patched", False):
            original = torch.load

            def patched(*args, **kwargs):
                kwargs.setdefault("weights_only", False)
                return original(*args, **kwargs)

            patched._vladiag_patched = True
            torch.load = patched

        # TensorFlow only preprocesses the images here (JPEG round trip, resize, center crop). By default it reserves
        # nearly all free GPU memory at its first operation, next to the PyTorch model. Keep it on the CPU, as the
        # training data pipeline does (prismatic/vla/datasets/rlds/dataset.py). This must run before TensorFlow
        # initializes its devices.
        import tensorflow as tf

        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError:  # devices were already initialized in this process
            pass

        from experiments.robot import openvla_utils, robot_utils
        from experiments.robot.libero import libero_utils

        self._openvla_utils, self._robot_utils, self._libero_utils = openvla_utils, robot_utils, libero_utils

        # A local checkpoint (step 6) is prepared once after training: scripts/carc/finetune_oft.sbatch writes its auto
        # map and model files. OpenVLA-OFT's loader would rewrite config.json in every process, and parallel shards could
        # read a half-written file, so its two rewriting helpers are skipped for local checkpoints.
        if os.path.isdir(checkpoint):
            for name in ("config.json", "modeling_prismatic.py", "configuration_prismatic.py"):
                if not os.path.exists(os.path.join(checkpoint, name)):
                    raise RuntimeError("local checkpoint %s is not prepared, %s is missing" % (checkpoint, name))
            openvla_utils.update_auto_map = lambda path: None
            openvla_utils.check_model_logic_mismatch = lambda path: None

        cfg = _Config(checkpoint, unnorm_key, seed)
        robot_utils.set_seed_everywhere(seed)
        self.model = robot_utils.get_model(cfg)
        self.proprio_projector = openvla_utils.get_proprio_projector(cfg, self.model.llm_dim, proprio_dim=8)
        self.action_head = openvla_utils.get_action_head(cfg, self.model.llm_dim)
        self.processor = openvla_utils.get_processor(cfg)

        key = cfg.unnorm_key
        if key not in self.model.norm_stats and (key + "_no_noops") in self.model.norm_stats:
            key = key + "_no_noops"
        if key not in self.model.norm_stats:
            raise RuntimeError("un-normalization key %r not in the checkpoint" % key)
        cfg.unnorm_key = key
        self.cfg = cfg
        self.resize_size = robot_utils.get_image_resize_size(cfg)
        self.info = {
            "checkpoint": checkpoint,
            "unnorm_key": key,
            "seed": seed,
            "open_loop_steps": cfg.num_open_loop_steps,
            "center_crop": cfg.center_crop,
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "tensorflow_gpus": len(tf.config.get_visible_devices("GPU")),
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "cuda_started_before_adapter": cuda_started_before,
        }

    def reset(self) -> None:
        pass

    def prompt_as_sent(self, instruction: str) -> str:
        """The full prompt, built as in get_vla_action of openvla-oft. The instruction is lowercased there, so letter
        case never reaches the model."""
        return "In: What action should the robot take to %s?\nOut:" % instruction.lower()

    def act(self, obs: Dict, instruction: str) -> List[np.ndarray]:
        lu, ou, ru = self._libero_utils, self._openvla_utils, self._robot_utils
        image = ou.resize_image_for_policy(lu.get_libero_image(obs), self.resize_size)
        wrist = ou.resize_image_for_policy(lu.get_libero_wrist_image(obs), self.resize_size)
        proprio = np.concatenate(
            (obs["robot0_eef_pos"], lu.quat2axisangle(obs["robot0_eef_quat"].copy()), obs["robot0_gripper_qpos"])
        )
        observation = {"full_image": image, "wrist_image": wrist, "state": proprio}
        chunk = ru.get_action(
            self.cfg,
            self.model,
            observation,
            instruction,
            processor=self.processor,
            action_head=self.action_head,
            proprio_projector=self.proprio_projector,
            noisy_action_projector=None,
            use_film=self.cfg.use_film,
        )
        actions = []
        for action in chunk[: self.cfg.num_open_loop_steps]:
            action = ru.normalize_gripper_action(action, binarize=True)
            action = ru.invert_gripper_action(action)
            actions.append(np.asarray(action, dtype=np.float64))
        return actions
