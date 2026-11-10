"""Model-free policies for smoke tests and as the random-agent baseline of the probes."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..protocol import DUMMY_ACTION


class ZeroPolicy:
    """Sends the no-op action with the gripper open. The scene should not change."""

    name = "zero"

    def __init__(self, chunk: int = 8):
        self.chunk = chunk
        self.info = {"chunk": chunk}

    def reset(self) -> None:
        pass

    def act(self, obs: Dict, instruction: str) -> List[np.ndarray]:
        return [np.asarray(DUMMY_ACTION, dtype=np.float64) for _ in range(self.chunk)]


class RandomPolicy:
    """Smoothed random end-effector motion. Ignores the instruction and the images.

    Each chunk holds one random direction, which moves the arm far enough to touch things now and then. It gives the
    rate at which goals and contacts fire by chance, which is the noise floor for the behavior labels.
    """

    name = "random"

    def __init__(self, seed: int = 0, chunk: int = 8, scale: float = 0.6):
        self.seed, self.chunk, self.scale = seed, chunk, scale
        self.info = {"seed": seed, "chunk": chunk, "scale": scale}
        self.rng = np.random.RandomState(seed)
        self.episode = 0
        self._next_key = None

    def seed_episode(self, key: int) -> None:
        """Tie the next episode's random stream to a key, so a resumed or re-sharded run repeats the same actions."""
        self._next_key = int(key)

    def reset(self) -> None:
        key = self._next_key if self._next_key is not None else self.episode
        self._next_key = None
        self.rng = np.random.RandomState((self.seed * 1000003 + key) % (2**31 - 1))
        self.episode += 1

    def act(self, obs: Dict, instruction: str) -> List[np.ndarray]:
        direction = self.rng.uniform(-1.0, 1.0, size=6) * self.scale
        direction[3:] *= 0.3
        gripper = 1.0 if self.rng.rand() < 0.5 else -1.0
        return [np.concatenate([direction, [gripper]]) for _ in range(self.chunk)]
