"""Shared test helpers: a tiny stand-in for a LIBERO-Goal environment and a metadata CSV in LIBERO-Para's format."""

import csv

import numpy as np
import pytest

from vladiag.tasks import AUX_PREDICATES, CONTACT_OBJECTS, MOVABLE_OBJECTS, TASKS

# Body layout of the fake scene. Index 0 is the world body.
BODIES = (
    ["world", "robot0_link7", "gripper0_leftfinger"]
    + [name + "_main" for name in MOVABLE_OBJECTS]
    + ["wooden_cabinet_1_main", "wooden_cabinet_1_cabinet_top", "flat_stove_1_main", "wine_rack_1_main", "main_table"]
)
PARENT = {name: 0 for name in BODIES}
PARENT["gripper0_leftfinger"] = BODIES.index("robot0_link7")
PARENT["wooden_cabinet_1_cabinet_top"] = BODIES.index("wooden_cabinet_1_main")


class _Model:
    def __init__(self):
        self.ngeom = len(BODIES)  # one geom per body, geom id == body id
        self.geom_bodyid = np.arange(len(BODIES))
        self.body_parentid = np.array([PARENT[name] for name in BODIES])
        self.body_pos = np.zeros((len(BODIES), 3))

    def body_id2name(self, i):
        return BODIES[i]

    def get_joint_qpos_addr(self, name):
        return {"cabinet_top_joint": 0, "stove_knob_joint": 1}[name]


class _Contact:
    def __init__(self, g1, g2):
        self.geom1, self.geom2 = g1, g2


class _Data:
    def __init__(self):
        self.contact, self.ncon = [], 0
        self.body_xpos = np.zeros((len(BODIES), 3))
        self.body_xquat = np.tile(np.array([1.0, 0, 0, 0]), (len(BODIES), 1))
        self.qpos = np.zeros(2)


class _Sim:
    def __init__(self):
        self.model, self.data = _Model(), _Data()


class _Obj:
    def __init__(self, joints):
        self.joints = joints


class _Inner:
    def __init__(self, env_task):
        self.sim = _Sim()
        self.obj_body_id = {name: BODIES.index(name + "_main") for name in CONTACT_OBJECTS}
        self.parsed_problem = {"goal_state": [list(p) for p in TASKS[env_task].goal]}
        self.truth = {}

    def _eval_predicate(self, state):
        return self.truth.get(tuple(state), False)

    def get_object(self, name):
        joints = {"wooden_cabinet_1": ["cabinet_top_joint"], "flat_stove_1": ["stove_knob_joint"]}
        return _Obj(joints.get(name, []))


class FakeEnv:
    """Minimal LIBERO-like environment driven by a script {step: [event, ...]}.

    Events: ("goal", task_id, bool), ("aux", index, bool), ("touch", object or None), ("arm_touch", object or None),
    ("move", object, [dx, dy, dz]), ("eef", [x, y, z]). Step numbers count policy steps, starting at 1.
    """

    def __init__(self, env_task=3, script=None, wait_steps=10):
        self.env = _Inner(env_task)
        self.env_task, self.script, self.wait_steps = env_task, script or {}, wait_steps
        self.seeds, self.t = [], 0
        self.eef = np.zeros(3)

    def seed(self, s):
        self.seeds.append(s)

    def reset(self):
        self.env = _Inner(self.env_task)  # a reset replaces the simulator, as robosuite's hard reset does
        self.t, self.eef = -self.wait_steps, np.zeros(3)
        self.env.sim.model.body_pos[BODIES.index("wooden_cabinet_1_main")] = [0.01 * (self.seeds[-1] % 7), 0, 0]
        return self._obs()

    def set_init_state(self, state):
        self.state = np.asarray(state, dtype=float)
        return self._obs()

    def _obs(self):
        return {
            "robot0_eef_pos": self.eef.copy(),
            "robot0_gripper_qpos": np.zeros(2),
            "robot0_eef_quat": np.array([0.0, 0, 0, 1]),
        }

    def get_sim_state(self):
        out = self.state.copy()
        out[0] = max(self.t, 0)
        return out

    def check_success(self):
        return all(self.env._eval_predicate(list(p)) for p in TASKS[self.env_task].goal)

    def step(self, action):
        self.t += 1
        data = self.env.sim.data
        for event in self.script.get(self.t, []):
            kind = event[0]
            if kind == "goal":
                for pred in TASKS[event[1]].goal:
                    self.env.truth[pred] = event[2]
            elif kind == "aux":
                self.env.truth[AUX_PREDICATES[event[1]]] = event[2]
            elif kind in ("touch", "arm_touch"):
                robot = BODIES.index("gripper0_leftfinger" if kind == "touch" else "robot0_link7")
                data.contact = [c for c in data.contact if robot not in (c.geom1, c.geom2)]
                if event[1] is not None:
                    target = event[1] if event[1] in BODIES else event[1] + "_main"
                    data.contact.append(_Contact(BODIES.index(target), robot))
                data.ncon = len(data.contact)
            elif kind == "move":
                data.body_xpos[BODIES.index(event[1] + "_main")] += np.asarray(event[2], dtype=float)
            elif kind == "eef":
                self.eef = np.asarray(event[1], dtype=float)
        return self._obs(), 0.0, self.check_success(), {}


@pytest.fixture
def fake_env():
    return FakeEnv


def _row(high, mid, low, ev, idx, new, orig, st=0.8, sk=0.9):
    return dict(high=high, mid=mid, low=low, eval=ev, batch_idx=idx, new_instruction=new,
                original_instruction=orig, structural_similarity=st, keyword_similarity=sk)  # fmt: skip


@pytest.fixture
def metadata_csv(tmp_path):
    """A small file in the format of LIBERO-Para's metrics/libero_para_metadata.csv, with made-up paraphrases."""
    rows = []
    for t in TASKS:
        words = t.instruction.split()
        for v in range(4):
            rows.append(_row("act", "lexical", "addition_deletion", t.eval_id, v, "calmly%d %s" % (v, t.instruction), t.instruction))
            rows.append(_row("obj", "lexical", "same_polarity_habitual", t.eval_id, v, " ".join(words[:-1]) + " thing%d" % v, t.instruction))
            rows.append(_row("comp", "lexical+pragmatical", "addition_deletion+hint", t.eval_id, v, "Could you %s now%d?" % (t.instruction, v), t.instruction))
        rows.append(_row("act", "structural", "subordination", t.eval_id, 0, "when ready, %s" % t.instruction, t.instruction))
    path = tmp_path / "libero_para_metadata.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return str(path)
