"""Non-training answer verifier for final OWL predictions."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

import requests
from pydantic import BaseModel, Field, field_validator

try:
    from .answer_normalizer import (
        is_empty_answer,
        is_malformed_answer_fragment,
        is_process_text,
    )
except ImportError:  # pragma: no cover - supports direct utils-dir imports.
    from answer_normalizer import (
        is_empty_answer,
        is_malformed_answer_fragment,
        is_process_text,
    )


RepairAction = Literal["none", "reformat", "gather_more_evidence", "reject"]


class VerifierDecision(BaseModel):
    can_emit: bool = Field(description="Whether the final answer may be emitted")
    normalized_answer: str = Field(description="Normalized candidate answer")
    confidence: float = Field(description="Confidence from 0 to 1")
    invalid_reason: str = Field(default="")
    missing_evidence: list[str] = Field(default_factory=list)
    repair_action: RepairAction = Field(default="none")

    @field_validator("confidence")
    @classmethod
    def _clamp_confidence(cls, value: float) -> float:
        return max(0.0, min(float(value), 1.0))


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value or "").strip().lower()
    if text in {
        "true",
        "yes",
        "y",
        "1",
        "accept",
        "accepted",
        "emit",
        "supported",
        "correct",
        "pass",
    }:
        return True
    if text in {
        "false",
        "no",
        "n",
        "0",
        "reject",
        "rejected",
        "unsupported",
        "incorrect",
        "fail",
    }:
        return False
    return False


def _coerce_confidence(value: Any) -> float:
    if isinstance(value, str):
        label = value.strip().lower()
        if label in {"high", "strong"}:
            return 0.9
        if label in {"medium", "moderate"}:
            return 0.55
        if label in {"low", "weak"}:
            return 0.2
    try:
        return float(value)
    except Exception:
        return 0.0


def _coerce_missing_evidence(value: Any) -> list[str]:
    if value in (None, "", []):
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value).strip()]


def _coerce_repair_action(value: Any, can_emit: bool) -> RepairAction:
    text = str(value or "").strip().lower()
    if text in {"none", "reformat", "gather_more_evidence", "reject"}:
        return text  # type: ignore[return-value]
    if text in {"accept", "accepted", "emit", "pass"}:
        return "none"
    if text in {"retry", "redo", "search", "gather", "more_evidence"}:
        return "gather_more_evidence"
    return "none" if can_emit else "gather_more_evidence"


def _normalize_verifier_payload(
    payload: Any,
    normalized_answer: str,
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("LLM verifier response JSON was not an object")

    can_emit_value = payload.get("can_emit")
    for key in (
        "supported",
        "is_supported",
        "answer_supported",
        "acceptable",
        "accept",
    ):
        if can_emit_value is None and key in payload:
            can_emit_value = payload.get(key)

    decision_text = str(
        payload.get("decision")
        or payload.get("verdict")
        or payload.get("status")
        or ""
    ).strip().lower()
    if can_emit_value is None and decision_text:
        can_emit_value = decision_text

    can_emit = _coerce_bool(can_emit_value)
    invalid_reason = str(
        payload.get("invalid_reason")
        or payload.get("reason")
        or payload.get("explanation")
        or ""
    ).strip()
    if can_emit:
        invalid_reason = ""
    elif not invalid_reason:
        invalid_reason = "candidate_answer_not_supported_by_evidence"

    return {
        "can_emit": can_emit,
        "normalized_answer": str(
            payload.get("normalized_answer")
            or payload.get("answer")
            or normalized_answer
        ).strip(),
        "confidence": _coerce_confidence(payload.get("confidence", 0.0)),
        "invalid_reason": invalid_reason,
        "missing_evidence": _coerce_missing_evidence(
            payload.get("missing_evidence")
            or payload.get("missing_facts")
            or payload.get("needed_evidence")
        ),
        "repair_action": _coerce_repair_action(
            payload.get("repair_action"),
            can_emit,
        ),
    }


def _is_empty_json_answer(raw_answer: str, normalized_answer: str) -> bool:
    raw = str(raw_answer or "").strip()
    if raw in {"{}", "[]"}:
        return True
    if raw.startswith("{") and raw.endswith("}") and not normalized_answer:
        return True
    return False


def _is_non_answer(raw_answer: str, normalized_answer: str) -> bool:
    text = " ".join(
        part.strip().lower()
        for part in (str(raw_answer or ""), str(normalized_answer or ""))
        if str(part or "").strip()
    )
    normalized = str(normalized_answer or "").strip().lower()
    if normalized in {
        "unknown",
        "not found",
        "not available",
        "unavailable",
        "undetermined",
        "insufficient evidence",
    }:
        return True
    return any(
        marker in text
        for marker in (
            "insufficient evidence",
            "sample size unknown",
            "cannot be calculated",
            "cannot be computed",
            "could not be located",
            "unable to locate",
            "not enough information",
        )
    )


def rule_based_verify(
    question: str,
    raw_answer: str,
    normalized_answer: str,
    evidence_summary: str | None = None,
) -> VerifierDecision:
    del question
    if _is_empty_json_answer(raw_answer, normalized_answer):
        return VerifierDecision(
            can_emit=False,
            normalized_answer="",
            confidence=0.0,
            invalid_reason="empty_json_answer",
            repair_action="reject",
        )

    if is_empty_answer(normalized_answer):
        return VerifierDecision(
            can_emit=False,
            normalized_answer="",
            confidence=0.0,
            invalid_reason="empty_answer",
            repair_action="reject",
        )

    if is_malformed_answer_fragment(raw_answer) or is_malformed_answer_fragment(normalized_answer):
        return VerifierDecision(
            can_emit=False,
            normalized_answer=normalized_answer,
            confidence=0.0,
            invalid_reason="malformed_answer_fragment",
            repair_action="reject",
        )

    if _is_non_answer(raw_answer, normalized_answer):
        return VerifierDecision(
            can_emit=False,
            normalized_answer=normalized_answer,
            confidence=0.1,
            invalid_reason="non_answer",
            missing_evidence=["The candidate answer states that required evidence is missing."],
            repair_action="gather_more_evidence",
        )

    if is_process_text(raw_answer) or is_process_text(normalized_answer):
        return VerifierDecision(
            can_emit=False,
            normalized_answer=normalized_answer,
            confidence=0.1,
            invalid_reason="process_text_leakage",
            repair_action="gather_more_evidence",
        )

    if len(normalized_answer.split()) > 40:
        return VerifierDecision(
            can_emit=False,
            normalized_answer=normalized_answer,
            confidence=0.4,
            invalid_reason="verbose_reasoning_answer",
            repair_action="reformat",
        )

    if evidence_summary is not None and not str(evidence_summary).strip():
        return VerifierDecision(
            can_emit=False,
            normalized_answer=normalized_answer,
            confidence=0.3,
            invalid_reason="missing_evidence",
            missing_evidence=["No supporting evidence summary was available."],
            repair_action="gather_more_evidence",
        )

    return VerifierDecision(
        can_emit=True,
        normalized_answer=normalized_answer,
        confidence=0.8,
        invalid_reason="",
        repair_action="none",
    )


def llm_verify_answer(
    question: str,
    normalized_answer: str,
    evidence_summary: str,
    *,
    api_base_url: str,
    api_key: str,
    model_name: str,
    timeout: float = 60.0,
    max_tokens: int = 4096,
) -> VerifierDecision:
    """Ask an existing LLM endpoint to verify support, without re-answering."""

    prompt = (
        "You are an answer verifier. Compare the clues in evidence_summary with "
        "candidate_answer and judge whether they are strongly associated. "
        "Accept only when candidate_answer is supported by evidence_summary and "
        "is a direct final answer to the question. "
        "Do not answer the original question again. Reject process text, "
        "missing-evidence statements, malformed fragments, and verbose reasoning.\n"
        f"question: {question}\n"
        f"candidate_answer: {normalized_answer}\n"
        f"evidence_summary: {evidence_summary}\n"
        "Return JSON only with keys can_emit, confidence, invalid_reason, "
        "missing_evidence, repair_action. repair_action must be one of "
        "none, reformat, gather_more_evidence, reject."
    )
    base = api_base_url.rstrip("/")
    url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    response = requests.post(
        url,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": max(1, int(max_tokens)),
        },
        timeout=max(float(timeout), 1.0),
    )
    response.raise_for_status()
    message = response.json().get("choices", [{}])[0].get("message", {})
    content = message.get("content", "") or message.get("reasoning_content", "")
    try:
        text = str(content or "").strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
            text = re.sub(r"\s*```$", "", text).strip()
        if not text.startswith("{"):
            match = re.search(r"(\{[\s\S]*\})", text)
            text = match.group(1).strip() if match else text
        payload: Any = json.loads(text)
        return VerifierDecision(
            **_normalize_verifier_payload(payload, normalized_answer)
        )
    except Exception:
        return VerifierDecision(
            can_emit=False,
            normalized_answer=normalized_answer,
            confidence=0.2,
            invalid_reason="llm_verifier_unparseable",
            repair_action="gather_more_evidence",
        )
