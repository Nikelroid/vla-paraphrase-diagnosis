"""Small BDDL readers: the instruction line, the goal section, and LIBERO-Para paraphrase file names.

These are text parsers only and do not import LIBERO. The instruction reader copies the behavior of LIBERO-Para's
evaluation scripts, so the string we send to a model is the string their scripts send.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Tuple

ACT_CATEGORIES = ("lexical", "structural", "pragmatical")
OBJ_TYPES = ("none", "addition_deletion", "same_polarity_contextual", "same_polarity_habitual")
ACT_TYPES = (
    "none",
    "addition_deletion",
    "same_polarity_contextual",
    "same_polarity_habitual",
    "coordination",
    "subordination",
    "embedded_imperative",
    "hint",
    "need_statement",
    "permission_directive",
    "question_directive",
)

_NAME_RE = re.compile(r"^(?P<prefix>.+)_eval(?P<eval>\d+)_ver(?P<ver>\d+)$")
_PRED_RE = re.compile(r"\(\s*([A-Za-z_]+)((?:\s+[A-Za-z0-9_]+)+)\s*\)")


def read_language(text: str) -> str:
    """Instruction from the (:language ...) line, parsed like LIBERO-Para's parse_bddl_instruction."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("(:language"):
            return line.replace("(:language", "").rstrip(")").strip()
    return ""


def read_language_file(path: str) -> str:
    with open(path) as f:
        return read_language(f.read())


def _section(text: str, name: str) -> str:
    start = text.find("(:" + name)
    if start < 0:
        return ""
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "(":
            depth += 1
        elif text[i] == ")":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return ""


def read_goal(text: str) -> Tuple[Tuple[str, ...], ...]:
    """Goal conjunction as tuples such as ("on", "akita_black_bowl_1", "plate_1"), with lowercase names."""
    body = _section(text, "goal")
    preds = []
    for m in _PRED_RE.finditer(body):
        name = m.group(1).lower()
        if name == "and":
            continue
        preds.append((name,) + tuple(a.lower() for a in m.group(2).split()))
    return tuple(preds)


@dataclass(frozen=True)
class ParaphraseKey:
    pid: str  # file stem, for example "act_pragmatical_hint_eval3_ver2"
    axis: str  # "act", "obj" or "comp"
    obj_type: str  # one of OBJ_TYPES
    act_category: str  # "none" or one of ACT_CATEGORIES
    act_type: str  # one of ACT_TYPES
    eval_id: int
    variant: int

    @property
    def cell(self) -> str:
        """One of the 43 cells of the LIBERO-Para grid (4 object types by 11 action types, minus none/none)."""
        return "obj=%s|act=%s" % (self.obj_type, self.act_type)

    @property
    def stratum(self) -> Tuple[int, str]:
        return (self.eval_id, self.cell)


def parse_paraphrase_id(name: str) -> ParaphraseKey:
    """Parse a LIBERO-Para BDDL file name (with or without directory and extension).

    Three forms exist. act_<category>_<type> changes only the action phrase. obj_lexical_<type> changes only the object
    phrase. comp_lexical+<category>_<objtype>+<acttype> changes both, object part first.
    """
    pid = os.path.basename(name)
    if pid.endswith(".bddl"):
        pid = pid[: -len(".bddl")]
    m = _NAME_RE.match(pid)
    if not m:
        raise ValueError("not a LIBERO-Para paraphrase name: %r" % name)
    prefix, eval_id, variant = m.group("prefix"), int(m.group("eval")), int(m.group("ver"))

    if prefix.startswith("act_"):
        category, act_type = _split_category(prefix[len("act_") :])
        key = ParaphraseKey(pid, "act", "none", category, act_type, eval_id, variant)
    elif prefix.startswith("obj_"):
        category, obj_type = _split_category(prefix[len("obj_") :])
        if category != "lexical":
            raise ValueError("object paraphrases are lexical only: %r" % name)
        key = ParaphraseKey(pid, "obj", obj_type, "none", "none", eval_id, variant)
    elif prefix.startswith("comp_"):
        body = prefix[len("comp_") :]
        cats, _, subs = body.partition("_")
        cat_parts, sub_parts = cats.split("+"), subs.split("+")
        if len(cat_parts) != 2 or len(sub_parts) != 2 or cat_parts[0] != "lexical":
            raise ValueError("unexpected compositional name: %r" % name)
        key = ParaphraseKey(pid, "comp", sub_parts[0], cat_parts[1], sub_parts[1], eval_id, variant)
    else:
        raise ValueError("unknown paraphrase axis: %r" % name)

    if key.obj_type not in OBJ_TYPES or key.act_type not in ACT_TYPES:
        raise ValueError("unknown paraphrase type in %r" % name)
    if key.act_category != "none" and key.act_category not in ACT_CATEGORIES:
        raise ValueError("unknown action category in %r" % name)
    return key


def _split_category(body: str) -> Tuple[str, str]:
    for cat in ACT_CATEGORIES:
        if body.startswith(cat + "_"):
            return cat, body[len(cat) + 1 :]
    raise ValueError("no known category in %r" % body)
