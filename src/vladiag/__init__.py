"""Behavior-level diagnosis of paraphrase-induced failures in VLA models on LIBERO-Goal.

The core modules (tasks, bddl, paraphrases, canonicalize, controls, plans, taxonomy, stats, audit, records) need only
NumPy. The whole package runs on Python 3.8 or newer, so it also installs in openpi's own LIBERO client environment
(pinned to Python 3.8) if the shared Python 3.10 simulator environment cannot be used. The modules that touch the
simulator or a model (probes, rollout, policies) import those packages lazily.
"""

__version__ = "0.1.0"
