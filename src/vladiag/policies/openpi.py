"""Client adapter for an openpi policy server (pi0.5 with the pi05_libero checkpoint).

The observation format copies openpi's examples/libero/main.py and LIBERO-Para's eval_pi05.py: both camera images
rotated by 180 degrees and resized with padding to 224, an 8-D state (position, axis-angle, gripper), and the first
five actions of each returned chunk.

openpi's tokenizer keeps letter case and punctuation, unlike OpenVLA's prompt template. The server samples flow noise
from its own random stream, so two runs of one episode can differ. Not tested off the cluster.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List

import numpy as np


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """(x, y, z, w) quaternion to axis-angle, as in robosuite and the openpi LIBERO example."""
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(1.0, max(-1.0, quat[3]))
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


class OpenPIPolicy:
    name = "openpi"

    def __init__(
        self,
        host: str = "localhost",
        port: int = 8000,
        resize_size: int = 224,
        replan_steps: int = 5,
        connect_retries: int = 30,
        retry_seconds: float = 10.0,
    ):
        from openpi_client import image_tools, websocket_client_policy

        self._image_tools = image_tools
        self.resize_size, self.replan_steps = resize_size, replan_steps
        last_error = None
        self.client = None
        for _ in range(connect_retries):
            try:
                self.client = websocket_client_policy.WebsocketClientPolicy(host, port)
                break
            except Exception as error:  # the server may still be loading the checkpoint
                last_error = error
                time.sleep(retry_seconds)
        if self.client is None:
            raise RuntimeError("could not reach the policy server at %s:%d (%s)" % (host, port, last_error))
        self.info = {"host": host, "port": port, "resize_size": resize_size, "replan_steps": replan_steps}

    def reset(self) -> None:
        pass

    def prompt_as_sent(self, instruction: str) -> str:
        return instruction

    def act(self, obs: Dict, instruction: str) -> List[np.ndarray]:
        tools = self._image_tools
        image = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
        image = tools.convert_to_uint8(tools.resize_with_pad(image, self.resize_size, self.resize_size))
        wrist = tools.convert_to_uint8(tools.resize_with_pad(wrist, self.resize_size, self.resize_size))
        state = np.concatenate(
            (obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"])
        )
        element = {
            "observation/image": image,
            "observation/wrist_image": wrist,
            "observation/state": state,
            "prompt": str(instruction),
        }
        chunk = self.client.infer(element)["actions"]
        if len(chunk) < self.replan_steps:
            raise RuntimeError("server returned %d actions, need at least %d" % (len(chunk), self.replan_steps))
        return [np.asarray(a, dtype=np.float64) for a in chunk[: self.replan_steps]]
