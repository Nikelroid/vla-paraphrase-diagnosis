"""LIBERO environment helpers. Imports LIBERO lazily, so this module loads anywhere but runs only on the cluster.

Importing LIBERO for the first time asks a question on stdin unless its config file exists. scripts/carc/env.sh points
LIBERO_CONFIG_PATH at a project folder and scripts/carc/setup_envs.sh writes the file, so batch jobs never block.
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np

from .initstates import goal_init_path, load_init_states
from .protocol import ENV_RESOLUTION
from .tasks import task


def libero_dirs() -> Tuple[str, str]:
    """(bddl_files, init_files) directories of the installed LIBERO package."""
    from libero.libero import get_libero_path

    return get_libero_path("bddl_files"), get_libero_path("init_states")


def goal_bddl_path(eval_id: int) -> str:
    bddl_root, _ = libero_dirs()
    return os.path.join(bddl_root, "libero_goal", task(eval_id).name + ".bddl")


def make_env(eval_id: int, resolution: int = ENV_RESOLUTION):
    """Off-screen LIBERO environment for one LIBERO-Goal task, with the agent-view and wrist cameras."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    from libero.libero.envs import OffScreenRenderEnv

    return OffScreenRenderEnv(
        bddl_file_name=goal_bddl_path(eval_id), camera_heights=resolution, camera_widths=resolution
    )


def task_init_states(eval_id: int) -> np.ndarray:
    _, init_root = libero_dirs()
    return load_init_states(goal_init_path(init_root, eval_id))
