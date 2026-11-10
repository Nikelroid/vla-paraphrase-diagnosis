"""Policy adapters. Each one exposes `name`, `info`, `reset()` and `act(obs, instruction) -> list of 7-D actions`.

Model code is imported only when its adapter is built, so the simulator environment for one model does not need the
packages of another.
"""

from __future__ import annotations

from .simple import RandomPolicy, ZeroPolicy

POLICY_NAMES = ("random", "zero", "openvla_oft", "openpi")


def make_policy(name: str, **kwargs):
    if name == "random":
        return RandomPolicy(**kwargs)
    if name == "zero":
        return ZeroPolicy(**kwargs)
    if name == "openvla_oft":
        from .openvla_oft import OpenVLAOFTPolicy

        return OpenVLAOFTPolicy(**kwargs)
    if name == "openpi":
        from .openpi import OpenPIPolicy

        return OpenPIPolicy(**kwargs)
    raise ValueError("unknown policy %r (choose from %s)" % (name, ", ".join(POLICY_NAMES)))
