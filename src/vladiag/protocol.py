"""Evaluation protocol constants. Change them only together with docs/PROTOCOL.md."""

# Episode loop. These follow the public LIBERO-Goal evaluation settings of OpenVLA-OFT, openpi and LIBERO-Para.
MAX_STEPS = 300
NUM_STEPS_WAIT = 10
ENV_RESOLUTION = 256
DUMMY_ACTION = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0)
CONTROL_HZ = 20

# Initial states. Every LIBERO-Goal task ships 50 saved initial states of dimension 79.
N_INIT_STATES = 50
STATE_DIM = 79

# Labeling. "Sustained" means this many consecutive control steps (0.25 s at 20 Hz).
SUSTAIN_STEPS = 5
MOVE_THRESHOLD_M = 0.02
# An episode without contact counts as a non-start if the end effector stays within this distance of its first
# position. The 5 cm threshold follows Jang et al. (arXiv 2610.41609), so the no-contact split is comparable.
NON_START_DISPLACEMENT_M = 0.05

# Seeds. LIBERO re-samples fixture poses on reset and does not store them in the saved state, so every episode sets
# this seed before reset. The seed depends only on the initial-state key, so all conditions see the same fixtures.
FIXTURE_SEED_BASE = 645000


def fixture_seed(init_task, init_idx):
    """Seed set before env.reset() for the episode that starts from (init_task, init_idx)."""
    return FIXTURE_SEED_BASE + 100 * int(init_task) + int(init_idx)
