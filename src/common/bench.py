#!/usr/bin/env python3
"""The one place an MCQ is rendered and an answer is parsed.

Training (SFT/GRPO) and evaluation share this so the model is trained on exactly
the string shape it is scored on. Both benchmarks are 4-way Chinese/English MCQ;
the prompt ends with `答案：` (zh) or `Answer:` (en) and the model must emit one
letter.
"""
from __future__ import annotations

import re

LETTERS = ["A", "B", "C", "D"]

ZH_SUFFIX = "答案："
EN_SUFFIX = "Answer:"

_LETTER_RE = re.compile(r"^\s*(?:答案\s*[:：]\s*)?\(?([ABCD])\)?\b", re.IGNORECASE)
_ANY_LETTER_RE = re.compile(r"[ABCD]")


def render_question(question: str, options: list[str], lang: str = "zh") -> str:
    """Exactly the text lm-eval's ceval/cmmlu template produces."""
    opts = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, options))
    suffix = ZH_SUFFIX if lang == "zh" else EN_SUFFIX
    return f"{question.strip()}\n{opts}\n{suffix}"


def parse_letter(text: str) -> str | None:
    """First standalone A-D in a completion, tolerating '答案：B' and '(B)'."""
    if not text:
        return None
    m = _LETTER_RE.match(text)
    if m:
        return m.group(1).upper()
    m = _ANY_LETTER_RE.search(text)
    return m.group(0).upper() if m else None


def is_correct(completion: str, gold: str) -> bool:
    return parse_letter(completion) == gold.strip().upper()