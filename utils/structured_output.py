from __future__ import annotations

import json
import re
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError


T = TypeVar("T", bound=BaseModel)

_CODE_BLOCK_RE = re.compile(r"```(?:json|python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _balanced_object_payloads(raw_content: str) -> list[str]:
    payloads: list[str] = []
    start: int | None = None
    depth = 0
    quote: str | None = None
    escaped = False
    for index, char in enumerate(raw_content):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            continue
        if char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                payload = raw_content[start : index + 1].strip()
                if payload:
                    payloads.append(payload)
                start = None
    return payloads


def _candidate_payloads(raw_content: str) -> list[str]:
    candidates: list[str] = []
    stripped = raw_content.strip()
    if stripped:
        candidates.append(stripped)

    for match in _CODE_BLOCK_RE.findall(raw_content):
        candidate = match.strip()
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    for payload in _balanced_object_payloads(raw_content):
        candidate = payload.strip()
        if candidate and candidate not in candidates:
            candidates.append(candidate)

    return candidates


def _default_instance(schema: Type[T], raw_content: str) -> T:
    fields = set(schema.model_fields)
    if fields == {"content", "failed"}:
        return schema.model_validate({"content": raw_content.strip(), "failed": False})
    if fields == {"assignee_name"}:
        return schema.model_validate({"assignee_name": raw_content.strip()})
    if fields == {"assignee_id"}:
        return schema.model_validate({"assignee_id": raw_content.strip()})
    raise ValueError(
        f"Unable to coerce plain-text output into {schema.__name__}: {raw_content!r}"
    )


def parse_structured_output(raw_content: str, schema: Type[T]) -> T:
    raw_content = raw_content or ""

    for candidate in _candidate_payloads(raw_content):
        try:
            return schema.model_validate_json(candidate)
        except (ValidationError, json.JSONDecodeError, ValueError):
            pass

        try:
            return schema.model_validate(json.loads(candidate))
        except (ValidationError, json.JSONDecodeError, TypeError):
            pass

    return _default_instance(schema, raw_content)
