"""Final-answer normalization helpers for OWL inference runs."""

from __future__ import annotations

import json
import re
from typing import Any


PROCESS_PATTERNS = [
    r"\bI need to\b",
    r"\bI should\b",
    r"\bLet's search\b",
    r"\bWe need to\b",
    r"\bI will search\b",
    r"\bI cannot determine\b",
    r"\bI don't have enough information\b",
    r"\bneed more information\b",
]

MALFORMED_ANSWER_FRAGMENTS = {
    "{",
    "}",
    "[",
    "]",
    "(",
    ")",
    '"',
    "'",
    "```",
    "i don",
    "i don't",
    "i do not",
    "i cannot",
    "i can't",
}

ANSWER_PREFIXES = [
    "Final answer:",
    "Final Answer:",
    "Answer:",
    "The answer is",
    "Therefore, the answer is",
]


def is_empty_answer(answer: str) -> bool:
    if answer is None:
        return True
    text = str(answer).strip()
    if not text:
        return True
    return text in {"{}", "[]", "null", "None", "N/A"}


def is_process_text(answer: str) -> bool:
    if not answer:
        return False
    return any(re.search(pattern, answer, re.IGNORECASE) for pattern in PROCESS_PATTERNS)


def is_malformed_answer_fragment(answer: str) -> bool:
    if answer is None:
        return False
    text = str(answer).strip()
    if not text:
        return False
    lowered = text.lower()
    if lowered in MALFORMED_ANSWER_FRAGMENTS:
        return True
    if len(text) <= 5 and re.fullmatch(r"[\W_]+", text):
        return True
    if text[0] in "{[(" and text[-1] not in "}])":
        return True
    if text[-1] in "}])" and text[0] not in "{[(":
        return True
    if text.count("{") != text.count("}") or text.count("[") != text.count("]"):
        return True
    return False


def extract_answer_from_json(raw_answer: str) -> str:
    if not raw_answer:
        return ""
    text = str(raw_answer).strip()
    try:
        obj: Any = json.loads(text)
        if isinstance(obj, dict):
            for key in ("final_answer", "answer", "prediction", "result", "content"):
                value = obj.get(key)
                if value not in (None, ""):
                    return str(value).strip()
            return ""
        if isinstance(obj, list) and len(obj) == 1:
            return str(obj[0]).strip()
    except Exception:
        pass

    match = re.search(
        r"""["']?(?:final_answer|answer)["']?\s*:\s*["']([^"']+)["']""",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
    return text


def strip_answer_prefix(answer: str) -> str:
    text = str(answer or "").strip()
    changed = True
    while changed:
        changed = False
        for prefix in ANSWER_PREFIXES:
            if text.lower().startswith(prefix.lower()):
                text = text[len(prefix) :].strip()
                changed = True
    return text


def normalize_numbers(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", str(text or ""))


def normalize_final_answer(raw_answer: str, question: str | None = None) -> str:
    del question
    answer = extract_answer_from_json(raw_answer or "")
    answer = strip_answer_prefix(answer)
    answer = re.sub(r"\s+", " ", answer)
    answer = normalize_numbers(answer)
    answer = answer.strip(" \n\t。.")
    if is_malformed_answer_fragment(answer):
        return ""
    return answer
