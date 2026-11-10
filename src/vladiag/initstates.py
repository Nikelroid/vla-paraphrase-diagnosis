"""Read LIBERO's saved initial states without torch and without running arbitrary pickle code.

A .pruned_init file is a torch.save archive (a zip) that holds one pickled float64 NumPy array of shape [50, 79].
The reader below unpickles it with an allow-list of NumPy constructors, so nothing else in the file can execute.

Findings from scripts/check_init_states.py on the LIBERO-Goal files (2026-11-10):
the ten tasks do not share initial states (no state of one task appears in another), only 15 of the 79 dimensions vary
(7 arm joints and the x, y of the four movable objects), and LIBERO-Para's eval<i>.pruned_init files are identical to
the LIBERO-Goal files in alphabetical order.
"""

from __future__ import annotations

import io
import os
import pickle
import zipfile

import numpy as np

from .tasks import task

_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("_codecs", "encode"),
}


class _ArrayOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError("blocked %s.%s while reading initial states" % (module, name))
        if name == "_reconstruct":
            try:
                from numpy._core.multiarray import _reconstruct
            except ImportError:  # NumPy 1.x
                from numpy.core.multiarray import _reconstruct
            return _reconstruct
        return super().find_class(module, name)


def load_init_states(path: str) -> np.ndarray:
    """Array [n_states, state_dim] from a LIBERO .pruned_init (or .init) file."""
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith("data.pkl")]
        if len(names) != 1:
            raise ValueError("unexpected archive layout in %s" % path)
        payload = archive.read(names[0])
    states = _ArrayOnlyUnpickler(io.BytesIO(payload)).load()
    states = np.asarray(states)
    if states.ndim != 2:
        raise ValueError("initial states in %s have shape %s" % (path, states.shape))
    return states


def goal_init_path(init_root: str, eval_id: int) -> str:
    """Path of a LIBERO-Goal initial-state file under LIBERO's init_files directory."""
    return os.path.join(init_root, "libero_goal", task(eval_id).name + ".pruned_init")
