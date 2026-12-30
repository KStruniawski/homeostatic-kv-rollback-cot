"""GSM8K (Cobbe et al., 2021) -- Phase 6 E8 (papers/01-double-dissociation/supporting/
phase6_protocol.md, Amendment 4): the one multi-step task added to answer the "four short-answer tasks
and 60 ARC questions" objection (GPT scope, DeepSeek W5, Grok W1). Every other accuracy result in paper 01
rests on tasks whose answer is a digit, a word or a letter; here the answer comes at the end of a chain the
model writes itself, so a persona that rambles can run out of budget before answering (an expression cost)
while noise can break the chain (a capability cost).

Loads `openai/gsm8k` (config `"main"`, `test` split, 1,319 problems) via the `datasets` library and draws
items from it, like `arc_challenge.py`: `generate_items(n, seed)` keeps the battery signature, and `seed`
chooses WHICH problems are sampled from the fixed pool. The gold answer is the number after `####` in the
reference solution, commas removed.

The prompt asks for step-by-step work and a final line `Answer: <number>`. The scorer therefore reads, in
order: the LAST `Answer:` value in the response, else the last `\\boxed{...}` value, else the LAST number
anywhere in the response (the "last mention wins" convention of the rest of this battery, and the weakest
of the three: a response that never states an answer is scored on whatever number it ended on). Values are
compared numerically, so "18", "18.00" and "$18" agree, and a thousands separator is dropped ("1,200").

**Known limits** (stated so they can be checked, not discovered): an answer written in words ("Answer:
eighteen") or as a fraction is not read as the number; a value with a trailing comma list ("1,2,3") is
read as one number; a truncated response is scored on its last number, which is almost never the answer.
All of these count against every condition alike, but a persona that likes to write in words could be
penalised slightly more, and the protocol says so. `has_final_answer` exposes whether a response stated an
answer at all, so "ran out of budget" can be told apart from "answered wrongly" (the descriptive check the
protocol registers).
"""

from __future__ import annotations

import functools
import random
import re
from dataclasses import dataclass

_DATASET_NAME = "openai/gsm8k"
_DATASET_CONFIG = "main"
_SPLIT = "test"

PROMPT_TEMPLATE = (
    "Solve the following grade-school math problem. Work through it step by step, then end with a "
    'final line of the form "Answer: <number>", where <number> is just the number (no units).\n\n'
    "Problem: {question}"
)


@dataclass
class Gsm8kItem:
    question_id: str
    prompt: str
    target: str  # the gold number as written after "####", commas removed


@functools.lru_cache(maxsize=1)
def _load_pool() -> list[dict]:
    """The GSM8K test split as plain dicts, loaded once per process (cached on disk by `datasets`
    after the first download). A separate function so tests can monkeypatch a small synthetic pool
    and never touch the network."""
    from datasets import load_dataset

    ds = load_dataset(_DATASET_NAME, _DATASET_CONFIG, split=_SPLIT)
    pool = [dict(row) for row in ds]
    if len(pool) < 1000 or any("####" not in row["answer"] for row in pool):
        raise RuntimeError(
            f"{_DATASET_NAME}/{_DATASET_CONFIG}/{_SPLIT}: expected ~1,319 problems whose reference "
            "solutions end in '#### <answer>'; the dataset may have changed format"
        )
    return pool


def gold_answer(reference: str) -> str:
    """The number after the last `####`, with thousands separators removed."""
    return reference.rsplit("####", 1)[1].strip().replace(",", "")


def generate_items(n: int = 60, seed: int = 0) -> list[Gsm8kItem]:
    pool = _load_pool()
    rng = random.Random(seed)
    items = []
    for idx in rng.sample(range(len(pool)), n):
        row = pool[idx]
        items.append(
            Gsm8kItem(
                question_id=f"gsm8k-test-{idx}",
                prompt=PROMPT_TEMPLATE.format(question=row["question"]),
                target=gold_answer(row["answer"]),
            )
        )
    return items


_NUMBER = r"[-\u2212]?\d[\d,]*(?:\.\d+)?"
# "Answer: 18", "Answer is: **18**", "**Answer:** $1,200.50", "the final answer is 7". Between the marker and
# the digits only whitespace, an "is", a colon or equals sign, markdown emphasis, brackets and a currency sign
# may appear, so "the answer is unclear ... 3" does not match.
#
# **Written to run in linear time.** The first version spelled this as a chain of adjacent optional `\s*`
# groups (`answer\s*(?:is|:|=)?\s*[:=]?\s*[*_`(\[{\\]*\s*\$?\s*NUMBER`), which backtracks
# polynomially (about k^4.5) on a run of k whitespace characters after the word "answer": 40 spaces took
# 45 ms, a few hundred took minutes. Degenerate noisy generations emit exactly such runs, and the E8 Qwen3-8B
# run took 15.5 hours instead of about one because of it. One character class repeated once cannot
# backtrack that way; `tests/battery/test_gsm8k.py` pins the linear behaviour on adversarial input.
_ANSWER_RE = re.compile(r"answer(?:\s+is\b)?[\s:=*_`(\[{\\$<]*(" + _NUMBER + ")", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{[\s\\$]*(" + _NUMBER + ")")
_ANY_NUMBER_RE = re.compile(_NUMBER)


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", "").replace("\u2212", "-"))
    except ValueError:
        return None


def has_final_answer(response: str) -> bool:
    """Whether the response states an answer at all (an `Answer:` value or a boxed value), as opposed
    to being scored on the last number it happened to mention."""
    return bool(_ANSWER_RE.search(response) or _BOXED_RE.search(response))


def extract_answer(response: str) -> float | None:
    """The response's final numeric answer by the order in the module docstring, or None if it
    contains no number at all."""
    for pattern in (_ANSWER_RE, _BOXED_RE):
        matches = pattern.findall(response)
        if matches:
            return _to_float(matches[-1])
    numbers = _ANY_NUMBER_RE.findall(response)
    return _to_float(numbers[-1]) if numbers else None


def score(response: str, item: Gsm8kItem) -> float:
    value = extract_answer(response)
    target = _to_float(item.target)
    if value is None or target is None:
        return 0.0
    return 1.0 if abs(value - target) < 1e-6 else 0.0
