"""Episode specs, plan files and episode records.

A plan is a JSON-lines file with one EpisodeSpec per line. Plans are written once (scripts/make_plans.py), committed
under plans/, and read by every run, so all models and conditions see the same episodes. A record is one compressed
.npz file per episode with the per-step logs and a JSON metadata string.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, Iterator, List, Optional

import numpy as np

RECORD_ARRAYS = (
    "actions",  # [T, 7] actions sent to the simulator
    "goals",  # [T+1, 10] goal of every LIBERO-Goal task, row 0 is before the first policy action
    "aux",  # [T+1, 4] extra predicates (drawers open, stove on)
    "contacts",  # [T+1, 7] gripper contact with each object and fixture
    "arm_contacts",  # [T+1, 7] contact of the other robot links with each object and fixture
    "obj_pos",  # [T+1, 4, 3] positions of the movable objects
    "obj_quat",  # [T+1, 4, 4] their orientations (w, x, y, z)
    "joint_qpos",  # [T+1, J] joint positions of the drawers and the stove knob
    "eef_pos",  # [T+1, 3]
    "gripper_qpos",  # [T+1, 2]
    "sim_states",  # [T+1, 79] flattened MuJoCo state, enough to replay and re-render the episode
    "env_done",  # [T] LIBERO's own success flag for the environment's task after each action
    "fixture_pos",  # [3, 3] cabinet, stove and rack positions (set at reset, not part of the saved state)
    "chunk_starts",  # [C] steps at which the policy was queried
)


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    condition: str
    init_task: int  # task whose environment and saved initial states are used
    init_idx: int  # index into that task's 50 saved initial states
    ref_task: Optional[int]  # task the instruction asks for; None for prompts without a task
    instruction: str  # exact string sent to the model
    source_pid: Optional[str] = None  # LIBERO-Para paraphrase id, when the instruction comes from one
    weight: float = 1.0  # paraphrases of the full benchmark that this episode stands for (stratum size / draws)
    note: str = ""

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(line: str) -> EpisodeSpec:
        return EpisodeSpec(**json.loads(line))

    @property
    def init_key(self) -> str:
        return "t%d_i%02d" % (self.init_task, self.init_idx)


def write_plan(path: str, specs: Iterable[EpisodeSpec]) -> int:
    specs = sorted(specs, key=lambda s: s.episode_id)
    ids = [s.episode_id for s in specs]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate episode ids in plan %s" % path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for s in specs:
            f.write(s.to_json() + "\n")
    return len(specs)


def read_plan(path: str) -> List[EpisodeSpec]:
    with open(path) as f:
        return [EpisodeSpec.from_json(line) for line in f if line.strip()]


def shard(specs: List[EpisodeSpec], index: int, count: int) -> List[EpisodeSpec]:
    """Every `count`-th episode starting at `index`, over the id-sorted plan. Used for SLURM array jobs."""
    if not 0 <= index < count:
        raise ValueError("need 0 <= index < count")
    ordered = sorted(specs, key=lambda s: s.episode_id)
    return [s for i, s in enumerate(ordered) if i % count == index]


def record_path(out_dir: str, episode_id: str) -> str:
    return os.path.join(out_dir, episode_id + ".npz")


def save_record(out_dir: str, spec: EpisodeSpec, arrays: Dict[str, np.ndarray], meta: Dict) -> str:
    """Write one episode atomically (temporary file, then rename), so a killed job never leaves a partial record."""
    missing = [k for k in ("actions", "goals", "aux", "contacts", "obj_pos") if k not in arrays]
    if missing:
        raise ValueError("record is missing arrays: %s" % ", ".join(missing))
    path = record_path(out_dir, spec.episode_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = dict(arrays)
    payload["spec_json"] = np.asarray(spec.to_json())
    payload["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True, default=_jsonable))
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **payload)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def load_record(path: str) -> Dict:
    """Read one episode. Returns {"spec": EpisodeSpec, "meta": dict, <array name>: array, ...}."""
    with np.load(path, allow_pickle=False) as data:
        out = {k: data[k] for k in data.files if k not in ("spec_json", "meta_json")}
        out["spec"] = EpisodeSpec.from_json(str(data["spec_json"]))
        out["meta"] = json.loads(str(data["meta_json"]))
    return out


def iter_records(out_dir: str) -> Iterator[Dict]:
    for root, _, files in sorted(os.walk(out_dir)):
        for name in sorted(files):
            if name.endswith(".npz"):
                yield load_record(os.path.join(root, name))


def done_ids(out_dir: str) -> set:
    found = set()
    for root, _, files in os.walk(out_dir):
        for name in files:
            if name.endswith(".npz"):
                rel = os.path.relpath(os.path.join(root, name), out_dir)
                found.add(rel[: -len(".npz")])
    return found


def _jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
