"""Per-step probes on a LIBERO-Goal environment: goals of all ten tasks, gripper contacts and object state.

The probe reads the simulator and never changes it. It works on any of the ten LIBERO-Goal environments, because they
share one scene. `env` is LIBERO's OffScreenRenderEnv (its `.env` attribute is the robosuite environment).

Nothing here imports LIBERO, so the logic is unit-tested against a small fake environment. On the cluster,
scripts/smoke_sim.py runs `self_check` on the real simulator before any evaluation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .tasks import AUX_PREDICATES, CONTACT_OBJECTS, FIXTURES, MOVABLE_OBJECTS, N_TASKS, TASKS

GRIPPER_PREFIX = "gripper0_"
ARM_PREFIX = "robot0_"
JOINTED_FIXTURES = ("wooden_cabinet_1", "flat_stove_1")


class SceneProbe:
    def __init__(self, env):
        self.env = env
        self.inner = env.env
        self._build_maps()

    # ------------------------------------------------------------------ setup
    def _build_maps(self) -> None:
        inner, model = self.inner, self.inner.sim.model
        missing = [name for name in CONTACT_OBJECTS if name not in inner.obj_body_id]
        if missing:
            raise KeyError("objects not found in this scene: %s (is this a LIBERO-Goal environment?)" % missing)
        root_to_col = {int(inner.obj_body_id[name]): col for col, name in enumerate(CONTACT_OBJECTS)}

        ngeom = int(model.ngeom)
        self.geom_owner = np.full(ngeom, -1, dtype=np.int64)  # column of CONTACT_OBJECTS, or -1
        self.geom_role = np.zeros(ngeom, dtype=np.int64)  # 1 gripper, 2 other robot link, 0 neither
        for g in range(ngeom):
            body = int(model.geom_bodyid[g])
            name = model.body_id2name(body) or ""
            if name.startswith(GRIPPER_PREFIX):
                self.geom_role[g] = 1
            elif name.startswith(ARM_PREFIX):
                self.geom_role[g] = 2
            # Walk up the kinematic tree until an object root or the world body (id 0).
            b = body
            for _ in range(64):
                if b in root_to_col:
                    self.geom_owner[g] = root_to_col[b]
                    break
                if b == 0:
                    break
                b = int(model.body_parentid[b])

        self.obj_body_ids = [int(inner.obj_body_id[name]) for name in MOVABLE_OBJECTS]
        self.fixture_body_ids = [int(inner.obj_body_id[name]) for name in FIXTURES]

        self.joint_names: List[str] = []
        self.joint_addrs: List[int] = []
        for fixture in JOINTED_FIXTURES:
            for joint in list(getattr(inner.get_object(fixture), "joints", []) or []):
                addr = model.get_joint_qpos_addr(joint)
                if isinstance(addr, (tuple, list)):  # free joints return a range; drawers and knobs do not
                    addr = addr[0]
                self.joint_names.append(str(joint))
                self.joint_addrs.append(int(addr))

    def refresh(self) -> None:
        """Rebuild the maps. Call after env.reset(), which may create a new simulator object."""
        self.inner = self.env.env
        self._build_maps()

    def env_task(self) -> Optional[int]:
        """Eval id of the task this environment was built for, from its parsed BDDL goal."""
        goal = tuple(tuple(str(x).lower() for x in pred) for pred in self.inner.parsed_problem["goal_state"])
        for t in TASKS:
            if t.goal == goal:
                return t.eval_id
        return None

    # ------------------------------------------------------------------ per step
    def _holds(self, predicates: Sequence[Tuple[str, ...]]) -> bool:
        return all(bool(self.inner._eval_predicate(list(pred))) for pred in predicates)

    def goals(self) -> np.ndarray:
        return np.array([self._holds(t.goal) for t in TASKS], dtype=bool)

    def aux(self) -> np.ndarray:
        return np.array([self._holds((pred,)) for pred in AUX_PREDICATES], dtype=bool)

    def contacts(self) -> Tuple[np.ndarray, np.ndarray]:
        """Objects in contact with the gripper, and with any other robot link, as two boolean rows."""
        data = self.inner.sim.data
        grip = np.zeros(len(CONTACT_OBJECTS), dtype=bool)
        arm = np.zeros(len(CONTACT_OBJECTS), dtype=bool)
        for k in range(int(data.ncon)):
            c = data.contact[k]
            g1, g2 = int(c.geom1), int(c.geom2)
            for ga, gb in ((g1, g2), (g2, g1)):
                role, col = self.geom_role[ga], self.geom_owner[gb]
                if col >= 0:
                    if role == 1:
                        grip[col] = True
                    elif role == 2:
                        arm[col] = True
        return grip, arm

    def snapshot(self, obs: Dict) -> Dict[str, np.ndarray]:
        data = self.inner.sim.data
        grip, arm = self.contacts()
        return {
            "goals": self.goals(),
            "aux": self.aux(),
            "contacts": grip,
            "arm_contacts": arm,
            "obj_pos": np.array([data.body_xpos[b] for b in self.obj_body_ids], dtype=np.float32),
            "obj_quat": np.array([data.body_xquat[b] for b in self.obj_body_ids], dtype=np.float32),
            "joint_qpos": np.array([data.qpos[a] for a in self.joint_addrs], dtype=np.float32),
            "eef_pos": np.asarray(obs["robot0_eef_pos"], dtype=np.float32),
            "gripper_qpos": np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32),
            "sim_states": np.asarray(self.env.get_sim_state(), dtype=np.float64),
        }

    def fixture_positions(self) -> np.ndarray:
        """Fixture positions in the model. LIBERO samples them at reset and does not store them in the saved state."""
        model = self.inner.sim.model
        return np.array([model.body_pos[b] for b in self.fixture_body_ids], dtype=np.float64)

    # ------------------------------------------------------------------ checks
    def self_check(self) -> Dict:
        """Sanity checks to run once per environment on the real simulator. Raises if something is off."""
        report = {
            "n_geoms": int(len(self.geom_owner)),
            "gripper_geoms": int((self.geom_role == 1).sum()),
            "arm_geoms": int((self.geom_role == 2).sum()),
            "geoms_per_object": {
                name: int((self.geom_owner == col).sum()) for col, name in enumerate(CONTACT_OBJECTS)
            },
            "joints": list(self.joint_names),
            "env_task": self.env_task(),
        }
        if report["gripper_geoms"] == 0:
            raise AssertionError("no gripper geoms found (expected bodies named %s*)" % GRIPPER_PREFIX)
        empty = [name for name, n in report["geoms_per_object"].items() if n == 0]
        if empty:
            raise AssertionError("no geoms mapped to: %s" % empty)
        if report["env_task"] is None:
            raise AssertionError("environment goal does not match any LIBERO-Goal task")
        ours = bool(self.goals()[report["env_task"]])
        theirs = bool(self.env.check_success())
        if ours != theirs:
            raise AssertionError("goal probe (%s) disagrees with env.check_success (%s)" % (ours, theirs))
        if len(self.goals()) != N_TASKS:
            raise AssertionError("goal vector has the wrong length")
        return report


def stack_rows(rows: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Stack a list of snapshots into arrays with a leading time axis."""
    return {key: np.stack([r[key] for r in rows], axis=0) for key in rows[0]}
