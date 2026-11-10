"""Instruction controls: empty prompt, nonce prompt and counterfactual instruction.

The empty and nonce prompts carry no task information, so they show what a model does from the scene alone. The
counterfactual prompt is the canonical instruction of another task in the same scene, so it shows whether language can
override the default behavior for a given initial state.
"""

from __future__ import annotations

import random
from typing import Callable, List, Optional

from .tasks import N_TASKS, canonical_instructions

_ONSETS = "b d f g k l m n p r s t v z br dr fl gl kr pl sk tr vl zm".split()
_VOWELS = "a e i o u ae oi ou".split()
_CODAS = ["", ""] + "b g k m n p rd sk th x zz".split()

# Words that could cue a task, plus short common words a random syllable could hit.
_BLOCKED = set(
    " ".join(canonical_instructions()).split()
    + "bowl plate stove drawer drawers cabinet wine bottle rack cream cheese open put push turn top middle front".split()
    + "inside on in of the and to it at an a is be do go no so up pan pot can lid cup mug pen bin box tap red".split()
    + "grab take move lift pick place set get pull shut burn cook hob oven range dish tray pan pot".split()
)


def empty_prompt() -> str:
    return ""


def _nonce_word(length: int, rng: random.Random) -> str:
    length = max(2, length)
    for _ in range(200):
        word = ""
        while len(word) < length:
            word += rng.choice(_ONSETS) + rng.choice(_VOWELS) + rng.choice(_CODAS)
        word = word[:length]
        if word not in _BLOCKED:
            return word
    raise RuntimeError("could not build a nonce word of length %d" % length)


def nonce_prompt(
    reference: str,
    seed: int,
    count_tokens: Optional[Callable[[str], int]] = None,
    max_tries: int = 500,
) -> str:
    """Nonsense words with the word count and word lengths of `reference`.

    If `count_tokens` is given (the tokenizer of the model under test), candidates are drawn until the token count
    equals that of the reference. If no candidate matches within `max_tries`, the closest one is returned, and the
    caller should record the mismatch.
    """
    rng = random.Random("nonce|%d|%s" % (seed, reference))
    lengths = [len(w) for w in reference.split()] or [4]
    target = count_tokens(reference) if count_tokens is not None else None
    best, best_gap = None, None
    for _ in range(max_tries):
        candidate = " ".join(_nonce_word(n, rng) for n in lengths)
        if target is None:
            return candidate
        gap = abs(count_tokens(candidate) - target)
        if gap == 0:
            return candidate
        if best_gap is None or gap < best_gap:
            best, best_gap = candidate, gap
    return best


def counterfactual_task(init_task: int, init_idx: int) -> int:
    """Task whose instruction is given when the episode starts from (init_task, init_idx).

    The other nine tasks rotate with the initial-state index, so every ordered pair of tasks gets five or six of the
    fifty initial states.
    """
    others = [b for b in range(N_TASKS) if b != init_task]
    return others[(init_idx + init_task) % len(others)]


def counterfactual_tasks(init_task: int, n_init: int) -> List[int]:
    return [counterfactual_task(init_task, i) for i in range(n_init)]
