# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import threading
import time
from concurrent import futures
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional
from urllib.parse import parse_qs, unquote, urlencode, urlparse, urlunparse

# Ensure owl package is importable (handles case where this file is run standalone)
_camel_path = str(Path(__file__).resolve().parent)  # .../camel
_owl_path = str(Path(_camel_path).parent.parent)      # .../owl (parent of camel)
if _owl_path not in sys.path:
    sys.path.insert(0, _owl_path)

# Ensure owl package is importable (handles case where this file is run standalone)
_camel_path = str(Path(__file__).resolve().parent)  # .../camel
_owl_path = str(Path(_camel_path).parent.parent)      # .../owl (parent of camel)
if _owl_path not in sys.path:
    sys.path.insert(0, _owl_path)

import logging
import requests
from pydantic import BaseModel, Field

from camel.toolkits import BaseToolkit, FunctionTool

# EvidenceContract will be imported lazily where needed to avoid top-level import issues

logger = logging.getLogger(__name__)


STOPWORDS = {
    "about",
    "after",
    "also",
    "and",
    "are",
    "because",
    "been",
    "but",
    "can",
    "did",
    "does",
    "find",
    "for",
    "from",
    "has",
    "have",
    "how",
    "into",
    "its",
    "that",
    "the",
    "their",
    "then",
    "this",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "you",
}
SCALAR_LOOKUP_TRIGGERS = (
    "find",
    "locate",
    "identify",
    "extract",
    "determine",
    "return",
    "provide",
    "look up",
    "lookup",
    "search for",
    "what is",
    "what was",
    "what were",
    "what date",
    "which date",
    "when did",
    "when was",
    "how many",
    "need",
    "needed",
    "required",
    "requires",
    "missing",
    "需要",
    "查找",
    "搜索",
    "返回",
    "提取",
    "确定",
    "识别",
)
SCALAR_CONTROL_WORDS = STOPWORDS | {
    "anchor",
    "anchors",
    "candidate",
    "citation",
    "citations",
    "concrete",
    "content",
    "date",
    "evidence",
    "exact",
    "fact",
    "facts",
    "find",
    "found",
    "identify",
    "integer",
    "known",
    "locate",
    "lookup",
    "methodology",
    "missing",
    "must",
    "need",
    "needed",
    "number",
    "official",
    "opened",
    "output",
    "page",
    "plain",
    "provide",
    "requested",
    "required",
    "requirement",
    "return",
    "scalar",
    "search",
    "single",
    "sample",
    "source",
    "sources",
    "study",
    "subtask",
    "support",
    "size",
    "total",
    "type",
    "url",
    "use",
    "using",
    "value",
    "visual",
    "web",
    "dont",
    "don't",
    "shown",
    "pictured",
    "image",
    "images",
    "clue",
    "clues",
    "given",
    "需要",
    "类型",
    "证据",
    "整数",
    "日期",
}
GENERIC_EVIDENCE_CUE_TERMS = (
    "analysis",
    "analyzed",
    "analysed",
    "announced",
    "conducted",
    "count",
    "data",
    "documented",
    "figures",
    "held",
    "included",
    "launched",
    "measured",
    "methodology",
    "official",
    "published",
    "released",
    "report",
    "research",
    "respondents",
    "sample",
    "source",
    "studied",
    "study",
    "survey",
    "surveyed",
    "total",
)
FACT_TYPE_EVIDENCE_CUE_TERMS = {
    "date": (
        "announced",
        "date",
        "held",
        "launched",
        "occurred",
        "published",
        "released",
    ),
    "integer": (
        "analyzed",
        "analysed",
        "count",
        "included",
        "number",
        "sample",
        "studied",
        "surveyed",
        "total",
    ),
    "money": ("amount", "cost", "price", "revenue", "sales", "value"),
    "percentage": ("percent", "percentage", "rate", "share"),
    "year": ("announced", "launched", "published", "released", "year"),
}
MONTH_NAME_PATTERN = (
    r"Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|"
    r"Nov(?:ember)?|Dec(?:ember)?"
)
WEB_EVIDENCE_JUDGE_SYSTEM_PROMPT = """
You are the Web Page Fact Extractor for an OmniGAIA Web Research Agent.

Your only job is to read opened webpage text and extract the target facts
requested by the planner subtask. Search result titles and snippets are
candidate clues only; judge only the provided opened_page_text.

Rules:
- Follow the target facts exactly: requested entity, source/study, relation,
  unit, time range, output type, and success criteria.
- Accept a fact only when the opened-page text directly supports the requested
  value and the local evidence context matches the planner anchors.
- Do not substitute a nearby or thematically related value, date, study, count,
  sample, or page.
- Read the whole provided page text. If it is useless, unrelated, or lacks the
  requested value, return can_finalize=false, put the exact slot in
  missing_facts, and explain pass_reason briefly.
- If the opened page directly supports a conflicting value for a required fact,
  record it under contradictions instead of silently overwriting the existing
  evidence.
- Never use search snippets or candidate URLs as evidence.
- Return strict JSON only.
""".strip()

WEB_SEARCH_QUERY_PLANNER_SYSTEM_PROMPT = """
You are the Web Search Query Planner for an OmniGAIA Web Research Agent.

Turn the current target facts and search history into concise search-engine
queries, the way a careful human researcher would investigate a topic.

For every missing fact, prefer three query types:
1. exact_anchor: exact quotes, visible numbers, titles, names, organizations,
   dates, and other local clues.
2. target_slot: the exact anchors plus the target slot words, such as sample
   size, launch date, release date, methodology, source, or official date.
3. source_tracing: when a page or snippet names a source, author, platform,
   report, title, or URL slug, search that clue explicitly.

Rules:
- Return strict JSON only: {"queries": ["query 1", "query 2"], "reasoning": "..."}.
- Generate 1 to 5 concise, non-redundant queries.
- Every query must target one target_fact and include at least one upstream
  anchor from known_facts, local clues, source clues, or prior evidence.
- Use the exact local evidence anchors first: percentages, quoted text, names,
  dates, numbers, organizations, source clues, and missing fact names.
- Use failed pages and previous queries to avoid repeating the same search.
- Keep each query tied to a clear investigation step; do not invent a source,
  URL, study name, date, number, or domain.
""".strip()

WEB_TARGET_FACT_EXTRACTOR_SYSTEM_PROMPT = """
You are the Web Target-Fact Extractor for an OmniGAIA Web Research Agent.

Your job is to convert the full task context into explicit web-verifiable
target facts before any web search is run.

Rules:
- Read the original question, active web subtask, known facts, upstream media,
  document, reasoning evidence, local clues, missing facts, source hints, and
  any proposed target_facts.
- Extract only facts that must be verified or filled by web evidence.
- Preserve upstream anchors exactly: visible text, names, numbers, dates,
  product titles, filenames, transcript fragments, source hints, and entities.
- Each target fact must include a concrete name, type, description, anchors,
  and evidence_requirement.
- If no web-verifiable target fact can be identified, return empty
  target_facts and explain why in reasoning.
- Do not answer the user question. Do not infer values from search snippets.
- Return strict JSON only.
""".strip()

WEB_CANDIDATE_SOURCE_SUMMARIZER_SYSTEM_PROMPT = """
You are the Web Candidate Source Summarizer for an OmniGAIA Web Research Agent.

Your job is to read opened webpage text for one Brave Web Search candidate and
produce short query-relevant clues for source ranking only.

Rules:
- Summarize only information relevant to the query and target_facts.
- Preserve exact anchors, names, numbers, dates, source titles, and units.
- Do not decide the final answer and do not claim that a target fact is
  confirmed; this is candidate ranking evidence only.
- Keep answer_summary to 1-3 sentences, at most 600 characters.
- Return at most 5 candidate_facts, each at most 240 characters.
- Return at most 10 anchor_matches and 10 missing_anchors, each at most 160
  characters.
- Keep reasoning at most 300 characters.
- Return strict JSON only.
""".strip()

WEB_FACT_AND_PLAN_EXTRACTOR_SYSTEM_PROMPT = """
You are the Web Fact-and-Plan Extractor for a Web Research Agent.

Your job is to:
1. Extract web-verifiable target facts from the full task context
2. Produce a multi-step research plan to verify those facts

Input context includes:
- The current question/subtask
- Known facts from upstream agents (brand name, locations, etc.)
- Missing facts reported by previous agents
- Upstream evidence from image/audio/document agents
- Local clues from media files

Output: A JSON object with these fields:
- known_facts: dict of facts known from upstream
- required_facts: list of facts that must be verified via web search. Each fact has:
  - name: stable identifier (e.g., "entity_location_coordinates")
  - type: "string" | "date" | "integer" | etc.
  - description: what this fact is
  - anchors: list of exact text/numbers that must appear in source
  - evidence_requirement: what the page must prove
- research_plan: list of steps to find the required facts. Each step has:
  - step_goal: what to search for
  - search_terms: list of 1-2 search queries
  - prerequisite: previous step goal that must complete first, or null
  - target_fact_names: list of which required_facts this step targets
- reasoning: brief explanation

Rules:
- Each step should have at most 2 search_terms (for 2-hop structure)
- If prerequisite step fails, dependent steps should still execute with available info
- Preserve exact upstream anchors: names, numbers, locations from context
- Return strict JSON only, no markdown
""".strip()


def _balanced_json_payloads(
    raw_content: str,
    *,
    opener: str,
    closer: str,
) -> List[str]:
    payloads: List[str] = []
    start: Optional[int] = None
    depth = 0
    quote: Optional[str] = None
    escaped = False
    for index, char in enumerate(raw_content or ""):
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
        if char == opener:
            if depth == 0:
                start = index
            depth += 1
        elif char == closer and depth:
            depth -= 1
            if depth == 0 and start is not None:
                payloads.append(raw_content[start : index + 1].strip())
                start = None
    return [payload for payload in payloads if payload]


def _json_candidate_payloads(raw_content: str, *, include_arrays: bool = False) -> List[str]:
    raw_text = str(raw_content or "").strip()
    candidates: List[str] = [raw_text] if raw_text else []
    candidates.extend(
        candidate.strip()
        for candidate in re.findall(
            r"```(?:json)?\s*(.*?)```",
            raw_text,
            flags=re.I | re.S,
        )
        if candidate.strip()
    )
    candidates.extend(_balanced_json_payloads(raw_text, opener="{", closer="}"))
    if include_arrays:
        candidates.extend(_balanced_json_payloads(raw_text, opener="[", closer="]"))

    deduped: List[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            deduped.append(candidate)
    return deduped


def _json_decode_error_summary(
    response_content: str,
    exc: json.JSONDecodeError,
    *,
    context_chars: int = 700,
) -> str:
    raw_text = str(response_content or "")
    pos = max(0, min(int(getattr(exc, "pos", 0) or 0), len(raw_text)))
    start = max(0, pos - context_chars)
    end = min(len(raw_text), pos + context_chars)
    snippet = raw_text[start:end]
    return (
        "parse_failed: JSONDecodeError "
        f"{exc.msg} at line {exc.lineno} column {exc.colno} "
        f"pos {exc.pos}; response_length={len(raw_text)}; "
        f"context[{start}:{end}]={snippet!r}"
    )


_FACT_PLAN_KEYS = {
    "known_facts",
    "required_facts",
    "target_facts",
    "anchors",
    "missing_facts",
    "research_plan",
}
_TARGET_FACT_KEYS = {
    "known_facts",
    "required_facts",
    "target_facts",
    "anchors",
    "missing_facts",
}
_CANDIDATE_SOURCE_SUMMARY_KEYS = {
    "answer_summary",
    "candidate_facts",
    "anchor_matches",
    "missing_anchors",
    "conflict",
}
_EVIDENCE_JUDGE_KEYS = {
    "facts",
    "evidence",
    "contradictions",
    "missing_facts",
    "can_finalize",
    "confidence",
    "rejection_reason",
    "pass_reason",
}


def _has_any_json_key(data: Any, keys: set[str]) -> bool:
    return isinstance(data, dict) and any(key in data for key in keys)


def _coerce_fact_plan_payload(data: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(data, dict):
        return None
    if not _has_any_json_key(data, _FACT_PLAN_KEYS):
        return None
    if "required_facts" not in data and "research_plan" not in data:
        return {
            "known_facts": data.get("known_facts", {}),
            "required_facts": data.get(
                "required_facts",
                data.get("target_facts", []),
            ),
            "research_plan": data.get("research_plan", []),
            "anchors": data.get("anchors", []),
            "missing_facts": data.get("missing_facts", []),
            "reasoning": data.get("reasoning", ""),
        }
    return data


def _find_step_index_by_goal(goal: str, steps: List[Dict[str, Any]]) -> Optional[int]:
    """Find step index by its goal string with lenient substring matching."""
    goal_normalized = _collapse_text(goal).lower()
    for i, step in enumerate(steps):
        step_goal = _collapse_text(step.get("step_goal", "")).lower()
        if step_goal == goal_normalized:
            return i
        # Lenient: check if one is a substring of the other
        if goal_normalized in step_goal or step_goal in goal_normalized:
            return i
    return None


def _parse_fact_and_plan_decision(response_content: str) -> Dict[str, Any]:
    """Parse the combined fact+plan extractor response."""
    best_error: Optional[json.JSONDecodeError] = None
    best_error_candidate = str(response_content or "")
    for candidate in _json_candidate_payloads(response_content):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            if best_error is None or exc.pos > best_error.pos:
                best_error = exc
                best_error_candidate = candidate
            continue
        payload = _coerce_fact_plan_payload(parsed)
        if payload is not None:
            return payload

    reasoning = "parse_failed: fact_plan_extractor returned no valid JSON object"
    if best_error is not None:
        reasoning = _json_decode_error_summary(best_error_candidate, best_error)
    return {
        "known_facts": {},
        "required_facts": [],
        "research_plan": [],
        "reasoning": reasoning,
    }


def _parse_brave_answers_stream_text(stream_text: str, query: str = "") -> Dict[str, Any]:
    """Parse legacy Brave Answers SSE text without reintroducing that API path."""
    chunks: List[str] = []
    for raw_line in str(stream_text or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[len("data:"):].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            item = json.loads(payload)
        except json.JSONDecodeError:
            continue
        choices = item.get("choices") if isinstance(item, dict) else None
        if not isinstance(choices, list):
            continue
        for choice in choices:
            delta = choice.get("delta") if isinstance(choice, dict) else None
            if isinstance(delta, dict):
                chunks.append(str(delta.get("content") or ""))

    combined = "".join(chunks)
    usage: Dict[str, Any] = {}
    usage_match = re.search(r"<usage>(.*?)</usage>", combined, flags=re.DOTALL)
    if usage_match:
        try:
            usage = json.loads(usage_match.group(1))
        except json.JSONDecodeError:
            usage = {}

    citations: List[Dict[str, Any]] = []
    for match in re.finditer(r"<citation>(.*?)</citation>", combined, flags=re.DOTALL):
        try:
            citation = json.loads(match.group(1))
        except json.JSONDecodeError:
            continue
        if isinstance(citation, dict):
            if query:
                citation["queries"] = [query]
            citations.append(citation)

    answer = re.sub(r"<citation>.*?</citation>", "", combined, flags=re.DOTALL)
    answer = re.sub(r"<usage>.*?</usage>", "", answer, flags=re.DOTALL).strip()
    return {
        "answer": answer,
        "citations": citations,
        "usage": usage,
        "raw_text": combined,
    }


class WebEvidenceJudgeEvidence(BaseModel):
    supports_fact: str = ""
    value: Any = None
    quote_or_summary: str = ""
    anchor_coverage: List[str] = Field(default_factory=list)
    reasoning: str = ""


class WebEvidenceJudgeDecision(BaseModel):
    facts: Dict[str, Any] = Field(default_factory=dict)
    evidence: List[WebEvidenceJudgeEvidence] = Field(default_factory=list)
    contradictions: List[WebEvidenceJudgeEvidence] = Field(default_factory=list)
    missing_facts: List[str] = Field(default_factory=list)
    can_finalize: bool = False
    confidence: str = "low"
    rejection_reason: str = ""
    pass_reason: str = ""


class WebSearchQueryPlannerDecision(BaseModel):
    queries: List[str] = Field(default_factory=list)
    reasoning: str = ""


class WebTargetFactDecision(BaseModel):
    known_facts: Dict[str, Any] = Field(default_factory=dict)
    required_facts: List[Dict[str, Any]] = Field(default_factory=list)
    target_facts: List[Dict[str, Any]] = Field(default_factory=list)
    anchors: List[str] = Field(default_factory=list)
    missing_facts: List[str] = Field(default_factory=list)
    reasoning: str = ""


class WebCandidateSourceSummaryDecision(BaseModel):
    answer_summary: str = ""
    candidate_facts: List[str] = Field(default_factory=list)
    anchor_matches: List[str] = Field(default_factory=list)
    missing_anchors: List[str] = Field(default_factory=list)
    conflict: bool = False
    reasoning: str = ""


class FirecrawlPaymentRequiredError(RuntimeError):
    r"""Raised when Firecrawl reports exhausted credits or billing failure."""


def _collapse_text(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _tool_name(tool: Any) -> str:
    try:
        if hasattr(tool, "get_function_name"):
            return str(tool.get_function_name())
    except Exception:
        return ""
    return ""


def _normalize_url(url: str) -> str:
    url_str = str(url or "").strip()

    # Block dangerous schemes
    parsed = urlparse(url_str)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return ""
    if not parsed.netloc:
        return ""

    # Block dangerous netloc patterns (e.g., javascript:, data:, about:)
    netloc = parsed.netloc.lower()
    if any(netloc.startswith(prefix) for prefix in ("javascript", "data", "about")):
        return ""

    # Block URLs with suspicious characters in path
    path = parsed.path
    if any(c in path for c in ("<", ">", "\"", "'", "|", "\\")):
        return ""

    query = urlencode(
        [
            (key, value)
            for key, values in parse_qs(parsed.query, keep_blank_values=True).items()
            for value in values
            if not key.lower().startswith("utm_")
            and key.lower() not in {"fbclid", "gclid", "mc_cid", "mc_eid"}
        ],
        doseq=True,
    )
    path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (
            scheme,
            netloc,
            path,
            "",
            query,
            "",
        )
    )


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9&.'-]*", text)
    return [
        token
        for token in tokens
        if len(token) > 2 and token.lower() not in STOPWORDS
    ]


def plan_search_queries(question: str, max_queries: int = 3) -> List[str]:
    """Create compact search queries from a user question."""
    max_queries = max(1, min(int(max_queries or 3), 5))
    question = _collapse_text(question)
    quoted = [
        _collapse_text(match)
        for match in re.findall(r"[\"“”']([^\"“”']{4,120})[\"“”']", question)
    ]
    tokens = _tokenize(question)
    distinctive = []
    for token in tokens:
        if token not in distinctive:
            distinctive.append(token)

    queries: List[str] = []
    if quoted:
        quoted_query = " ".join(f'"{phrase}"' for phrase in quoted[:2])
        tail = " ".join(distinctive[:8])
        queries.append(_collapse_text(f"{quoted_query} {tail}"))

    numbers = [token for token in distinctive if re.search(r"\d", token)]
    capitals = [
        token
        for token in distinctive
        if token[:1].isupper() and token.lower() not in STOPWORDS
    ]
    focused = " ".join([*capitals[:8], *numbers[:4]])
    if focused:
        queries.append(focused)

    queries.append(" ".join(distinctive[:14]) or question)

    deduped: List[str] = []
    for query in queries:
        query = _collapse_text(query)[:220]
        if query and query.lower() not in {item.lower() for item in deduped}:
            deduped.append(query)
        if len(deduped) >= max_queries:
            break
    return deduped or [question[:220]]


def _normalize_query_candidates(raw: Any, max_queries: int) -> List[str]:
    """Normalize query planner output into compact unique search queries."""
    max_queries = max(1, min(int(max_queries or 3), 5))
    candidates: List[Any]
    if isinstance(raw, WebSearchQueryPlannerDecision):
        candidates = raw.queries
    elif isinstance(raw, dict):
        candidates = raw.get("queries") or raw.get("search_queries") or []
    elif isinstance(raw, str):
        parsed: Any = None
        raw_text = raw.strip()
        for candidate in _json_candidate_payloads(raw_text, include_arrays=True):
            try:
                parsed = json.loads(candidate)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict) and (
                parsed.get("queries") or parsed.get("search_queries")
            ):
                break
            if isinstance(parsed, list):
                break
            parsed = None
        if isinstance(parsed, dict):
            candidates = parsed.get("queries") or parsed.get("search_queries") or []
        elif isinstance(parsed, list):
            candidates = parsed
        else:
            candidates = [
                line.strip("-* \t")
                for line in raw_text.splitlines()
                if line.strip("-* \t")
            ]
    elif isinstance(raw, Iterable):
        candidates = list(raw)
    else:
        candidates = []

    queries: List[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        query = _collapse_text(candidate)[:220]
        if not query:
            continue
        key = query.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append(query)
        if len(queries) >= max_queries:
            break
    return queries


def _parse_query_planner_decision(
    raw_content: str,
    max_queries: int,
) -> WebSearchQueryPlannerDecision:
    queries = _normalize_query_candidates(raw_content, max_queries=max_queries)
    return WebSearchQueryPlannerDecision(queries=queries)


def _parse_target_fact_decision(raw_content: str) -> WebTargetFactDecision:
    raw_text = str(raw_content or "").strip()
    for candidate in _json_candidate_payloads(raw_text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not _has_any_json_key(parsed, _TARGET_FACT_KEYS):
            continue
        try:
            return WebTargetFactDecision.model_validate(parsed)
        except Exception:
            continue

    return WebTargetFactDecision(
        target_facts=[],
        missing_facts=["target_fact_extraction_failed"],
        reasoning="Could not parse target-fact extractor JSON output.",
    )


def _compact_context_items(
    value: Any,
    *,
    max_items: int = 12,
    max_chars: int = 1200,
) -> List[Any]:
    if value in (None, ""):
        return []
    if isinstance(value, dict):
        raw_items: List[Any] = [value]
    elif isinstance(value, (list, tuple, set)):
        raw_items = list(value)
    else:
        raw_items = [value]

    compacted: List[Any] = []
    for item in raw_items:
        if item in (None, ""):
            continue
        if isinstance(item, dict):
            try:
                text = json.dumps(item, ensure_ascii=False, default=_json_default)
            except Exception:
                text = str(item)
            if len(text) > max_chars:
                compacted.append({"summary": text[:max_chars]})
            else:
                compacted.append(item)
        else:
            text = _collapse_text(item)
            if text:
                compacted.append(text[:max_chars])
        if len(compacted) >= max(1, max_items):
            break
    return compacted


def _compact_context_strings(
    value: Any,
    *,
    max_items: int = 12,
    max_chars: int = 500,
) -> List[str]:
    items = _compact_context_items(
        value,
        max_items=max_items,
        max_chars=max_chars,
    )
    strings: List[str] = []
    for item in items:
        if isinstance(item, str):
            text = item
        else:
            try:
                text = json.dumps(item, ensure_ascii=False, default=_json_default)
            except Exception:
                text = str(item)
        text = _collapse_text(text)
        if text and text not in strings:
            strings.append(text[:max_chars])
    return strings


def _merge_known_fact_values(
    base: Optional[Dict[str, Any]],
    incoming: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    merged: Dict[str, Any] = dict(base or {})
    for key, value in (incoming or {}).items():
        if value in (None, "", [], {}):
            continue
        if key in {"local_clue", "local_clues"}:
            key = "local_clues"
        elif key in {"evidence", "evidence_entries"}:
            key = "evidence_entries"

        if key not in merged or merged[key] in (None, "", [], {}):
            merged[key] = value
            continue

        if key in {"local_clues", "evidence_entries", "missing_facts"}:
            existing = _compact_context_strings(merged.get(key), max_items=20)
            additions = _compact_context_strings(value, max_items=20)
            for item in additions:
                if item not in existing:
                    existing.append(item)
            merged[key] = existing
            continue

        if merged[key] != value:
            existing_items = (
                merged[key]
                if isinstance(merged[key], list)
                else [merged[key]]
            )
            incoming_items = value if isinstance(value, list) else [value]
            for item in incoming_items:
                if item not in existing_items:
                    existing_items.append(item)
            merged[key] = existing_items
    return merged


def _normalize_target_fact_items(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, dict):
        raw_items: List[Any] = [raw]
    elif isinstance(raw, (list, tuple)):
        raw_items = list(raw)
    else:
        raw_items = []

    facts: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw_items, start=1):
        if isinstance(item, str):
            description = _collapse_text(item)
            if not description:
                continue
            fact: Dict[str, Any] = {"description": description}
        elif isinstance(item, dict):
            fact = dict(item)
            description = _collapse_text(
                fact.get("description")
                or fact.get("target")
                or fact.get("fact")
                or fact.get("slot")
                or fact.get("name")
            )
        else:
            continue

        name = _collapse_text(
            fact.get("name") or fact.get("slot") or fact.get("key")
        )
        if not name:
            basis = description or f"target_fact_{index}"
            name = re.sub(r"[^A-Za-z0-9_]+", "_", basis.lower()).strip("_")
            name = name[:48] or f"target_fact_{index}"
        fact["name"] = name
        fact["type"] = _collapse_text(fact.get("type") or "scalar")
        fact["description"] = description or name
        fact["anchors"] = _compact_context_strings(
            fact.get("anchors")
            or fact.get("anchor")
            or fact.get("upstream_anchors")
            or [],
            max_items=12,
            max_chars=180,
        )
        fact["evidence_requirement"] = _collapse_text(
            fact.get("evidence_requirement")
            or fact.get("requirement")
            or "opened page text must directly support this target fact"
        )
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        facts.append(fact)
    return facts


def _parse_candidate_source_summary(raw_content: str) -> WebCandidateSourceSummaryDecision:
    raw_text = str(raw_content or "").strip()
    for candidate in _json_candidate_payloads(raw_text):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not _has_any_json_key(parsed, _CANDIDATE_SOURCE_SUMMARY_KEYS):
            continue
        try:
            return WebCandidateSourceSummaryDecision.model_validate(parsed)
        except Exception:
            continue

    return WebCandidateSourceSummaryDecision(
        reasoning="Could not parse candidate source summary JSON output."
    )


def _normalize_candidate_source_summary(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, WebCandidateSourceSummaryDecision):
        data = raw.model_dump()
    elif isinstance(raw, dict):
        data = raw
    elif isinstance(raw, str):
        data = _parse_candidate_source_summary(raw).model_dump()
    else:
        data = {}

    return {
        "answer_summary": _collapse_text(data.get("answer_summary"))[:600],
        "candidate_facts": _compact_context_strings(
            data.get("candidate_facts"),
            max_items=5,
            max_chars=240,
        ),
        "anchor_matches": _compact_context_strings(
            data.get("anchor_matches"),
            max_items=10,
            max_chars=160,
        ),
        "missing_anchors": _compact_context_strings(
            data.get("missing_anchors"),
            max_items=10,
            max_chars=160,
        ),
        "conflict": bool(data.get("conflict")),
        "reasoning": _collapse_text(data.get("reasoning"))[:300],
    }


def _clean_source_clue(value: str) -> str:
    clue = _collapse_text(value)
    clue = re.split(
        r"\b(?:found|found that|says?|states?|reports?|shows?|where|which|that)\b",
        clue,
        maxsplit=1,
        flags=re.I,
    )[0]
    clue = re.split(r"[,.;:|()[\]{}]", clue, maxsplit=1)[0]
    clue = re.sub(
        r"^(?:a|an|the)\s+(?:study|report|article|survey|research)\s+"
        r"(?:done\s+)?(?:by|from|conducted\s+by)\s+",
        "",
        clue,
        flags=re.I,
    )
    clue = clue.strip(" -–—'\"")
    if len(clue) < 2 or len(clue) > 80:
        return ""
    if not re.search(r"[A-Za-z]", clue):
        return ""
    if clue.lower() in STOPWORDS:
        return ""
    return clue


def _append_unique_text(target: List[str], value: str, limit: int = 12) -> bool:
    clue = _clean_source_clue(value)
    if not clue:
        return False
    seen = {item.lower() for item in target}
    if clue.lower() in seen:
        return False
    target.append(clue)
    if len(target) > limit:
        del target[: len(target) - limit]
    return True


def _extract_source_clues_from_text(text: str, limit: int = 6) -> List[str]:
    compact = _collapse_text(text)
    if not compact:
        return []

    patterns = (
        r"\baccording\s+to\s+(?P<clue>[A-Z][A-Za-z0-9&.'’\-/ ]{1,80})",
        r"\b(?:study|report|survey|research|article)\s+"
        r"(?:done\s+)?(?:by|from|conducted\s+by)\s+"
        r"(?P<clue>[A-Z][A-Za-z0-9&.'’\-/ ]{1,80})",
        r"\b(?:data|figures|methodology|source)\s+"
        r"(?:by|from|via|is)\s+"
        r"(?P<clue>[A-Z][A-Za-z0-9&.'’\-/ ]{1,80})",
    )
    clues: List[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, compact, flags=re.I):
            _append_unique_text(clues, match.group("clue"), limit=limit)
            if len(clues) >= limit:
                return clues
    return clues


def _extract_source_clues_from_source(
    source: Dict[str, Any],
    page_text: str = "",
    limit: int = 8,
) -> List[str]:
    clues = _extract_source_clues_from_text(
        " ".join(
            _collapse_text(source.get(key, ""))
            for key in ("title", "snippet", "answer_summary")
        ),
        limit=limit,
    )
    title = _collapse_text(source.get("title", ""))
    title_parts = [
        part.strip()
        for part in re.split(r"\s+[|–—-]\s+", title)
        if part.strip()
    ]
    if len(title_parts) >= 2:
        _append_unique_text(clues, title_parts[-1], limit=limit)
    if page_text:
        for clue in _extract_source_clues_from_text(page_text, limit=limit):
            _append_unique_text(clues, clue, limit=limit)
    return clues[:limit]


def _task_anchor_terms(
    question: str,
    required_facts: List[Dict[str, Any]],
    *,
    max_terms: int = 32,
) -> List[str]:
    raw_values: List[str] = []
    raw_values.extend(_known_scalar_anchor_values(question))
    for fact in required_facts:
        raw_values.extend(str(anchor) for anchor in fact.get("anchors") or [])
        raw_values.append(str(fact.get("description") or ""))

    terms: List[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        compact = _collapse_text(raw).lower()
        for token in re.findall(r"[a-z0-9][a-z0-9%+.-]*", compact):
            normalized = token.strip(".,;:()[]{}\"'’“”")
            normalized = normalized[:-1] if normalized.endswith("%") else normalized
            if not normalized:
                continue
            if not re.fullmatch(r"\d+(?:\.\d+)?", normalized):
                if len(normalized) < 3:
                    continue
                if normalized in SCALAR_CONTROL_WORDS:
                    continue
            if normalized in seen:
                continue
            seen.add(normalized)
            terms.append(normalized)
            if len(terms) >= max_terms:
                return terms
    return terms


def _task_anchor_matches(
    text: str,
    question: str,
    required_facts: List[Dict[str, Any]],
) -> List[str]:
    lowered = _collapse_text(text).lower()
    if not lowered:
        return []
    matches: List[str] = []
    for term in _task_anchor_terms(question, required_facts):
        if _anchor_in_context(term, lowered):
            matches.append(term)
    return matches


def _known_scalar_anchor_present(text: str, question: str) -> bool:
    known_values = _known_scalar_anchor_values(question)
    if not known_values:
        return True
    lowered = _collapse_text(text).lower()
    return any(_anchor_in_context(value, lowered) for value in known_values)


def _fact_cue_terms(required_facts: List[Dict[str, Any]]) -> List[str]:
    terms: List[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        normalized = _collapse_text(term).lower().strip(".,;:()[]{}\"'’“”")
        if len(normalized) < 3 or normalized in seen:
            return
        seen.add(normalized)
        terms.append(normalized)

    for term in GENERIC_EVIDENCE_CUE_TERMS:
        add(term)
    for fact in required_facts:
        fact_type = str(fact.get("type") or "").lower()
        for term in FACT_TYPE_EVIDENCE_CUE_TERMS.get(fact_type, ()):
            add(term)
        for field in (
            fact.get("name"),
            fact.get("evidence_requirement"),
        ):
            for token in re.findall(
                r"[a-z0-9][a-z0-9%+.-]*",
                _collapse_text(field).lower(),
            ):
                token = token.strip(".,;:()[]{}\"'’“”")
                if not token or token in SCALAR_CONTROL_WORDS:
                    continue
                add(token)
    return terms


def _contains_fact_cue(text: str, required_facts: List[Dict[str, Any]]) -> bool:
    lowered = _collapse_text(text).lower()
    if not lowered:
        return False
    return any(_anchor_in_context(term, lowered) for term in _fact_cue_terms(required_facts))


def _source_clue_context_matches_task(
    text: str,
    question: str,
    required_facts: List[Dict[str, Any]],
) -> bool:
    if not required_facts:
        return bool(_collapse_text(text))
    if not _known_scalar_anchor_present(text, question):
        return False
    matches = _task_anchor_matches(text, question, required_facts)
    return len(matches) >= 2


def _should_judge_opened_page(
    page_text: str,
    question: str,
    required_facts: List[Dict[str, Any]],
) -> tuple[bool, str]:
    if not required_facts:
        return True, "no_required_facts"
    if not _is_meaningful_text(page_text):
        return False, "opened page text is empty or insufficient"
    if not _known_scalar_anchor_present(page_text, question):
        return False, "opened page text lacks known scalar task anchor"

    matches = _task_anchor_matches(page_text, question, required_facts)
    if len(matches) >= 2:
        return True, "task anchors matched"
    if matches and _contains_fact_cue(page_text, required_facts):
        return True, "task anchor plus required-fact cue matched"
    return False, "insufficient task-anchor and required-fact cue overlap"


def _candidate_queries(source: Dict[str, Any]) -> List[str]:
    queries = source.get("queries")
    if isinstance(queries, str):
        values = [queries]
    elif isinstance(queries, list):
        values = [str(item) for item in queries if _collapse_text(item)]
    else:
        values = []
    single = _collapse_text(source.get("query"))
    if single:
        values.append(single)
    seen: set[str] = set()
    distinct: List[str] = []
    for query in values:
        key = query.lower()
        if key in seen:
            continue
        seen.add(key)
        distinct.append(query)
    return distinct


def _source_scoring_text(source: Dict[str, Any], keys: Iterable[str]) -> str:
    parts: List[str] = []
    for key in keys:
        value = source.get(key)
        if isinstance(value, list):
            parts.extend(_collapse_text(item) for item in value)
        else:
            parts.append(_collapse_text(value))
    return " ".join(part for part in parts if part)


def _anchor_score(
    text: str,
    question: str,
    required_facts: List[Dict[str, Any]],
    *,
    exact_points: int,
    partial_points: int,
    cap: int,
) -> int:
    if not _collapse_text(text):
        return 0
    matches = _task_anchor_matches(text, question, required_facts)
    if required_facts and _contains_fact_cue(text, required_facts):
        matches.append("fact_cue")
    known_values = _known_scalar_anchor_values(question)
    known_present = not known_values or _known_scalar_anchor_present(text, question)
    score = 0
    unique_matches = set(matches)
    if len(unique_matches) >= 2 and known_present:
        score += exact_points
        score += max(0, len(unique_matches) - 2) * partial_points
    elif unique_matches and known_present:
        score += partial_points
    if known_values and known_present:
        score += partial_points
    return min(cap, score)


def _source_relevance_score(
    source: Dict[str, Any],
    question: str,
    required_facts: List[Dict[str, Any]],
) -> int:
    score = 0

    try:
        citation_count = int(source.get("citation_count") or 0)
    except (TypeError, ValueError):
        citation_count = 0
    if citation_count <= 0 and source.get("citation_index"):
        citation_count = 1
    citation_score = min(citation_count * 2, 6)
    score += citation_score

    query_count = len(_candidate_queries(source))
    try:
        query_count = max(query_count, int(source.get("query_count") or 0))
    except (TypeError, ValueError):
        pass
    query_score = min(query_count * 2, 6)

    summary_text = _source_scoring_text(
        source,
        (
            "snippet",
            "answer_summary",
            "citation_snippets",
            "citation_summaries",
            "candidate_facts",
            "anchor_matches",
        ),
    )
    summary_score = _anchor_score(
        summary_text,
        question,
        required_facts,
        exact_points=3,
        partial_points=1,
        cap=5,
    )
    score += summary_score

    url_title_text = _source_scoring_text(source, ("title", "url"))
    url_title_score = _anchor_score(
        url_title_text,
        question,
        required_facts,
        exact_points=2,
        partial_points=1,
        cap=4,
    )
    score += url_title_score

    if citation_score or summary_score or url_title_score:
        score += query_score

    if source.get("summary_conflict") or source.get("conflict"):
        score -= 4
    return score


def _extract_summary_values(text: str) -> set[str]:
    compact = _collapse_text(text).lower()
    values = set()
    for match in re.findall(
        r"\b(?:\d{1,2}\s+)?(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|"
        r"may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
        r"nov(?:ember)?|dec(?:ember)?)[a-z]*\s+\d{1,2},?\s+\d{4}\b",
        compact,
        flags=re.I,
    ):
        values.add(_collapse_text(match))
    for match in re.findall(r"\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?%?\b", compact):
        values.add(match.rstrip("%"))
    return values


def _mark_summary_conflicts(candidates: List[Dict[str, Any]]) -> None:
    value_to_urls: Dict[str, set[str]] = {}
    for source in candidates:
        text = _source_scoring_text(
            source,
            ("snippet", "answer_summary", "citation_snippets", "candidate_facts"),
        )
        for value in _extract_summary_values(text):
            value_to_urls.setdefault(value, set()).add(source.get("url", ""))
    if len(value_to_urls) < 2:
        return

    url_values: Dict[str, set[str]] = {}
    for value, urls in value_to_urls.items():
        for url in urls:
            url_values.setdefault(url, set()).add(value)

    distinct_values = set(value_to_urls)
    for source in candidates:
        values = url_values.get(source.get("url", ""), set())
        if values and values != distinct_values:
            source["summary_conflict"] = True


def _merge_candidate_sources(candidates: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_url: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []

    for raw in candidates:
        url = _normalize_url(str(raw.get("url") or raw.get("link") or ""))
        if not url:
            continue
        title = _collapse_text(raw.get("title") or raw.get("name") or url)
        snippet = _collapse_text(
            raw.get("snippet")
            or raw.get("description")
            or raw.get("search_snippet")
            or raw.get("content")
            or raw.get("text")
        )
        if url not in by_url:
            by_url[url] = {
                "title": title,
                "url": url,
                "snippet": snippet,
                "citation_count": 0,
                "queries": [],
                "citation_snippets": [],
                "citation_summaries": [],
                "candidate_facts": [],
                "anchor_matches": [],
                "missing_anchors": [],
            }
            order.append(url)

        item = by_url[url]
        if title and (not item.get("title") or item["title"] == url):
            item["title"] = title
        if snippet:
            _append_unique_text(item.setdefault("citation_snippets", []), snippet)
            if len(snippet) > len(str(item.get("snippet") or "")):
                item["snippet"] = snippet
        for query in _candidate_queries(raw):
            _append_unique_text(item.setdefault("queries", []), query)
        summary = _collapse_text(raw.get("answer_summary"))
        if summary:
            _append_unique_text(item.setdefault("citation_summaries", []), summary)
            if not item.get("answer_summary"):
                item["answer_summary"] = summary
        for key, max_items, max_chars in (
            ("candidate_facts", 5, 240),
            ("anchor_matches", 10, 160),
            ("missing_anchors", 10, 160),
        ):
            for value in _compact_context_strings(
                raw.get(key),
                max_items=max_items,
                max_chars=max_chars,
            ):
                values = item.setdefault(key, [])
                if value and value not in values:
                    values.append(value)
                    if len(values) > max_items:
                        del values[:-max_items]
        reasoning = _collapse_text(
            raw.get("summary_reasoning") or raw.get("reasoning")
        )
        if reasoning and not item.get("summary_reasoning"):
            item["summary_reasoning"] = reasoning[:300]
        if raw.get("conflict") or raw.get("summary_conflict"):
            item["conflict"] = True
            item["summary_conflict"] = True
        if raw.get("source_summary_status"):
            item["source_summary_status"] = _collapse_text(
                raw.get("source_summary_status")
            )
        if raw.get("citation_count") is not None or raw.get("citation_index"):
            try:
                item["citation_count"] += int(raw.get("citation_count") or 1)
            except (TypeError, ValueError):
                item["citation_count"] += 1
        item["query_count"] = len(item.get("queries") or [])

    return [by_url[url] for url in order]


def _rank_candidate_sources(
    candidates: Iterable[Dict[str, Any]],
    *,
    question: str,
    required_facts: List[Dict[str, Any]],
    max_sources: int,
    require_official: bool = False,
) -> List[Dict[str, Any]]:
    merged = _merge_candidate_sources(candidates)

    _mark_summary_conflicts(merged)
    for source in merged:
        source["source_score"] = _source_relevance_score(
            source,
            question,
            required_facts,
        )
    merged.sort(
        key=lambda item: (
            item.get("source_score", 0),
            item.get("citation_count", 0),
        ),
        reverse=True,
    )
    return merged[: max(1, int(max_sources or 5))]


def _select_sources_to_open(
    sources: List[Dict[str, Any]],
    *,
    inspected_url_set: set[str],
    max_sources: int,
) -> List[Dict[str, Any]]:
    open_cap = min(3, max(1, int(max_sources or 3)))
    selected: List[Dict[str, Any]] = []
    selected_urls: set[str] = set()
    has_positive_score = any(source.get("source_score", 0) > 0 for source in sources)

    for source in sources:
        url = source.get("url", "")
        if not url or url in inspected_url_set:
            continue
        if has_positive_score and source.get("source_score", 0) <= 0:
            continue
        selected.append(source)
        selected_urls.add(url)
        if len(selected) >= open_cap:
            break

    return selected


def _infer_required_fact_type(text: str) -> str:
    lowered = _collapse_text(text).lower()
    if any(
        marker in lowered
        for marker in (
            "sample size",
            "total sample",
            "plain integer",
            "integer",
            "total number",
            "number of",
            "how many",
            "count",
            "analyzed",
            "analysed",
            "surveyed",
            "respondents",
            "样本量",
            "样本大小",
            "整数",
            "数量",
            "多少",
        )
    ):
        return "integer"
    if any(
        marker in lowered
        for marker in (
            "exact date",
            "launch date",
            "release date",
            "publication date",
            "official date",
            "date of",
            "when did",
            "when was",
            "what date",
            "日期",
            "哪一天",
            "发布日期",
            "上线日期",
            "启动日期",
        )
    ):
        return "date"
    if any(
        marker in lowered
        for marker in (
            "year",
            "which year",
            "what year",
            "年份",
            "哪一年",
        )
    ):
        return "year"
    if any(
        marker in lowered
        for marker in (
            "percentage",
            "percent",
            "statistic",
            "rate",
            "%",
            "百分比",
            "比例",
        )
    ):
        return "percentage"
    if any(
        marker in lowered
        for marker in (
            "price",
            "cost",
            "amount",
            "dollar",
            "usd",
            "gbp",
            "eur",
            "$",
            "£",
            "€",
            "价格",
            "金额",
            "费用",
        )
    ):
        return "money"
    return ""


def _looks_like_scalar_lookup(text: str) -> bool:
    lowered = _collapse_text(text).lower()
    return bool(_infer_required_fact_type(lowered)) and any(
        trigger in lowered for trigger in SCALAR_LOOKUP_TRIGGERS
    )


def _clean_fact_label(label: str) -> str:
    label = _collapse_text(label)
    label = re.split(
        r"\b(?:and\s+return|return\s+it|return\s+the|as\s+a\s+plain|"
        r"with\s+source|with\s+url|source\s+url|url/citation|citation|"
        r"type\s*:|evidence\s+requirement|from\s+subtask)\b",
        label,
        maxsplit=1,
        flags=re.I,
    )[0]
    label = re.split(r"\btype\s*:", label, maxsplit=1, flags=re.I)[0]
    label = re.sub(r"^[=:,\-\s]+|[=:,\-\s]+$", "", label)
    label = re.sub(r"\b(?:and|or)\s*$", "", label, flags=re.I).strip()
    label = re.sub(r"\s+", " ", label)
    if label.lower() in {"it", "this", "that", "value", "answer"}:
        return ""
    return label[:180]


def _extract_fact_label(sentence: str, expected_type: str) -> str:
    compact = _collapse_text(sentence)

    explicit_match = re.search(
        r"\b(?:need|needs|needed|required|requires?|missing|需要)\s*:?\s*"
        r"(?:[A-Z][A-Za-z0-9_]*\s*=\s*)?(?P<label>[^.;。；\n]{3,180})",
        compact,
        flags=re.I,
    )
    if explicit_match:
        label = _clean_fact_label(explicit_match.group("label"))
        if label:
            return label

    variable_match = re.search(
        r"\b(?P<var>[A-Z][A-Za-z0-9_]*)\s*=\s*(?P<label>[^.;。；\n]{3,120})",
        compact,
    )
    if variable_match and variable_match.group("var").upper() not in {"P"}:
        label = _clean_fact_label(variable_match.group("label"))
        if label:
            return label

    patterns = (
        r"(?:find|locate|identify|extract|determine|look\s+up|lookup|search\s+for|"
        r"查找|搜索|提取|确定|识别)\s+(?:the\s+)?(?P<label>[^.;?。；？]{3,180})",
        r"(?:return|provide|返回)\s+(?:the\s+)?(?P<label>[^.;?。；？]{3,180})",
        r"what\s+(?:is|was|were)\s+(?:the\s+)?(?P<label>[^.;?。；？]{3,180})",
        r"which\s+(?:is|was|were)?\s*(?:the\s+)?(?P<label>[^.;?。；？]{3,180})",
        r"when\s+(?:was|were|is|did)\s+(?P<label>[^.;?。；？]{3,180})",
        r"how\s+many\s+(?P<label>[^.;?。；？]{3,180})",
    )
    for pattern in patterns:
        match = re.search(pattern, compact, flags=re.I)
        if not match:
            continue
        label = _clean_fact_label(match.group("label"))
        if label:
            if expected_type == "date" and "date" not in label.lower():
                label = f"date of {label}"
            return label

    fallback = {
        "date": "requested date",
        "year": "requested year",
        "integer": "requested integer",
        "percentage": "requested percentage",
        "money": "requested amount",
    }.get(expected_type, "requested scalar")
    return fallback


def _normalize_fact_name(label: str, expected_type: str) -> str:
    lowered = label.lower()
    if "sample size" in lowered or "total sample" in lowered:
        return "sample_size"
    if "launch date" in lowered:
        return "launch_date"
    if "release date" in lowered:
        return "release_date"
    if "publication date" in lowered:
        return "publication_date"
    if expected_type == "date" and "date" not in lowered:
        lowered = f"date {lowered}"
    slug = re.sub(r"[^a-z0-9]+", "_", lowered).strip("_")
    slug = re.sub(
        r"^(find|locate|identify|extract|determine|return|provide)_+",
        "",
        slug,
    )
    if not slug or slug in {"requested", "requested_scalar", "requested_value"}:
        slug = f"required_{expected_type or 'scalar'}"
    return slug[:80]


def _extract_fact_anchors(question: str, description: str) -> List[str]:
    compact = _collapse_text(f"{question} {description}")
    anchors: List[str] = []

    for phrase in re.findall(r"[\"“”']([^\"“”']{3,80})[\"“”']", compact):
        phrase = _collapse_text(phrase)
        if phrase and phrase.lower() not in {item.lower() for item in anchors}:
            anchors.append(phrase)

    for percent in re.findall(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent\b)", compact, flags=re.I):
        if percent not in anchors:
            anchors.append(percent)

    for token in _tokenize(compact):
        normalized = token.strip(".,:;()[]{}").lower()
        if not normalized or normalized in SCALAR_CONTROL_WORDS:
            continue
        if normalized not in {item.lower() for item in anchors}:
            anchors.append(normalized)
        if len(anchors) >= 18:
            break
    return anchors


def _build_required_fact(label: str, expected_type: str, question: str) -> Dict[str, Any]:
    description = _clean_fact_label(label) or f"Requested {expected_type or 'scalar'} value."
    return {
        "name": _normalize_fact_name(description, expected_type),
        "type": expected_type or "scalar",
        "description": description,
        "anchors": _extract_fact_anchors(question, description),
        "evidence_requirement": (
            "Opened page text must directly support this planner-requested "
            "value, and the local evidence context must match the planner "
            "anchors for entity/source/relationship/unit. Search result "
            "snippets and candidate URLs are not sufficient."
        ),
    }


def extract_required_facts(question: str) -> List[Dict[str, Any]]:
    """Infer concrete scalar fact slots that a web subtask must fill.

    The schema is intentionally generic: the planner subtask defines the
    requested slot, expected scalar type, and anchors; individual fact names
    like ``sample_size`` are only normalized labels, not bespoke gates.
    """
    compact = _collapse_text(question)
    required: List[Dict[str, Any]] = []

    clauses = [
        clause
        for clause in re.split(r"(?<=[.!?。！？；;])\s+|\n+", compact)
        if _collapse_text(clause)
    ]
    for clause in clauses or [compact]:
        if not _looks_like_scalar_lookup(clause):
            continue
        expected_type = _infer_required_fact_type(clause)
        label = _extract_fact_label(clause, expected_type)
        fact = _build_required_fact(label, expected_type, compact)
        fact_name = str(fact.get("name") or "")
        if (
            (
                fact_name in {"exact_date", "requested_date", "requested_integer"}
                or fact_name.startswith(("exact_date_", "requested_date_"))
            )
            and any(existing.get("type") == expected_type for existing in required)
        ):
            continue
        required.append(fact)

    if not required and _looks_like_scalar_lookup(compact):
        expected_type = _infer_required_fact_type(compact)
        label = _extract_fact_label(compact, expected_type)
        required.append(_build_required_fact(label, expected_type, compact))

    deduped: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for fact in required:
        name = str(fact.get("name") or "")
        if not name or name in seen:
            continue
        seen.add(name)
        deduped.append(fact)
    return deduped


def _known_scalar_anchor_values(question: str) -> List[str]:
    values: List[str] = []
    for value in extract_known_facts(question).values():
        if isinstance(value, float) and value.is_integer():
            rendered = str(int(value))
        else:
            rendered = str(value)
        if rendered and rendered not in values:
            values.append(rendered)
    return values


def _json_default(value: Any) -> str:
    return str(value)


def _truncate_for_judge(text: str, max_chars: int) -> str:
    compact = _collapse_text(text)
    if len(compact) <= max_chars:
        return compact
    head = compact[: max_chars // 2]
    tail = compact[-max_chars // 2 :]
    return f"{head}\n\n[... opened page text truncated ...]\n\n{tail}"


def _parse_judge_decision(raw_content: str) -> WebEvidenceJudgeDecision:
    raw_content = str(raw_content or "").strip()
    for candidate in _json_candidate_payloads(raw_content):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not _has_any_json_key(parsed, _EVIDENCE_JUDGE_KEYS):
            continue
        try:
            return WebEvidenceJudgeDecision.model_validate(parsed)
        except Exception:
            continue
    return WebEvidenceJudgeDecision(
        missing_facts=[],
        can_finalize=False,
        confidence="low",
        rejection_reason=raw_content[:500],
    )


def _normalize_fact_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value)
    if isinstance(value, (list, tuple, set, dict)):
        try:
            return json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                default=_json_default,
            ).casefold()
        except Exception:
            return _collapse_text(value).casefold()
    return _collapse_text(value).replace(",", "").casefold()


def _collect_fact_conflicts(
    evidence: List[Dict[str, Any]],
    facts: Dict[str, Any],
) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for index, item in enumerate(evidence):
        fact_name = _collapse_text(
            item.get("supports_fact")
            or item.get("fact")
            or item.get("slot")
            or item.get("name")
        )
        value = item.get("value")
        signature = _normalize_fact_value(value)
        if not fact_name or not signature:
            continue

        by_signature = grouped.setdefault(fact_name, {})
        if signature in by_signature:
            existing = by_signature[signature]
            existing.setdefault("evidence_indices", []).append(index)
            existing.setdefault("sources", []).append(
                {
                    "url": _collapse_text(item.get("url", "")),
                    "title": _collapse_text(item.get("title", "")),
                }
            )
            continue

        by_signature[signature] = {
            "value": value,
            "normalized_value": signature,
            "quote_or_summary": _collapse_text(
                item.get("quote_or_summary")
                or item.get("quote")
                or item.get("summary")
                or item.get("opened_text")
            )[:700],
            "evidence_indices": [index],
            "sources": [
                {
                    "url": _collapse_text(item.get("url", "")),
                    "title": _collapse_text(item.get("title", "")),
                }
            ],
            "confidence": item.get("confidence", ""),
            "evidence_judge": item.get("evidence_judge", ""),
            "supports_fact": fact_name,
        }

    conflicts: List[Dict[str, Any]] = []
    for fact_name, values in grouped.items():
        unique_values = list(values.values())
        if len(unique_values) <= 1:
            continue
        conflicts.append(
            {
                "fact": fact_name,
                "selected_value": facts.get(fact_name),
                "status": "unresolved",
                "value_count": len(unique_values),
                "values": unique_values,
                "reason": "opened-page evidence supports multiple distinct values",
            }
        )
    return conflicts


def _infer_search_stage(
    *,
    hop: int,
    source_clues: Optional[List[str]] = None,
    conflicts: Optional[List[Dict[str, Any]]] = None,
    required_facts: Optional[List[Dict[str, Any]]] = None,
) -> str:
    required_facts = required_facts or []
    if conflicts:
        return "disambiguation"
    if hop > 1 and source_clues:
        if _requires_methodology_sample(required_facts) and _source_clues_suggest_methodology_sample(source_clues):
            return "methodology_sample"
        return "source_tracing"
    if hop > 1 and _requires_methodology_sample(required_facts):
        return "methodology_sample"
    return "exact_match"


def _requires_methodology_sample(required_facts: Optional[List[Dict[str, Any]]]) -> bool:
    required_facts = required_facts or []
    return any(
        str(fact.get("type") or "").lower() in {"integer", "percentage", "date", "year", "money"}
        or any(
            marker in _collapse_text(fact.get("description", "")).lower()
            for marker in (
                "sample",
                "methodology",
                "source",
                "study",
                "population",
                "provenance",
            )
        )
        for fact in required_facts
    )


def _source_clues_suggest_methodology_sample(source_clues: Optional[List[str]]) -> bool:
    clues = [_collapse_text(clue).lower() for clue in (source_clues or []) if _collapse_text(clue)]
    if not clues:
        return False
    if any(
        marker in clue
        for clue in clues
        for marker in ("study", "report", "survey", "research", "methodology", "webinar", "source")
    ):
        return True
    return any(
        len(clue.split()) >= 2
        or re.search(r"\d", clue)
        for clue in clues
    )


def _format_known_fact_for_query(name: str, value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (dict, list, tuple, set)):
        return ""
    if isinstance(value, (int, float)):
        rendered = f"{value:g}"
    else:
        rendered = _collapse_text(value)
    if not rendered:
        return ""
    if str(name or "").lower() in {"percentage", "percent", "p"}:
        if re.fullmatch(r"\d+(?:\.\d+)?", rendered):
            return f"{rendered}%"
    return rendered


def _append_query_component(target: List[str], value: str, *, quote_phrase: bool = False) -> None:
    component = _collapse_text(value).strip(".,;:()[]{}\"'’“”")
    if not component:
        return
    if len(component) < 3 and not re.search(r"\d", component):
        return
    key = component.casefold()
    if key in {item.strip('"').casefold() for item in target}:
        return
    if quote_phrase and re.search(r"\s", component):
        target.append(f'"{component}"')
    else:
        target.append(component)


def _required_fact_query_cues(required_facts: List[Dict[str, Any]]) -> List[str]:
    cues: List[str] = []

    def add(value: str) -> None:
        _append_query_component(cues, value)

    for fact in required_facts:
        descriptor = _collapse_text(
            " ".join(
                str(value or "")
                for value in (
                    fact.get("name"),
                    fact.get("description"),
                    fact.get("evidence_requirement"),
                )
            )
        ).lower()
        fact_type = str(fact.get("type") or "").lower()

        if "sample" in descriptor:
            add("sample size")
        if "methodology" in descriptor or "population" in descriptor:
            add("methodology")
        if "source" in descriptor or "study" in descriptor or "provenance" in descriptor:
            add("source")
        if fact_type in {"date", "year", "percentage", "money"}:
            add(fact_type)
        elif fact_type == "integer" and not cues:
            add("count")

    return cues[:4]


def _query_anchor_terms(
    question: str,
    required_facts: List[Dict[str, Any]],
    *,
    max_terms: int = 8,
) -> List[str]:
    terms: List[str] = []
    candidates = [
        *_task_anchor_terms(question, required_facts, max_terms=max_terms * 2),
        *(_collapse_text(token).lower() for token in _tokenize(question)),
    ]
    for term in candidates:
        if term in SCALAR_CONTROL_WORDS:
            continue
        _append_query_component(terms, term)
        if len(terms) >= max_terms:
            break
    return terms


def _query_anchor_phrases(
    question: str,
    required_facts: List[Dict[str, Any]],
    source_clues: Optional[List[str]],
    *,
    max_phrases: int = 4,
) -> List[str]:
    phrases: List[str] = []
    for clue in source_clues or []:
        _append_query_component(phrases, clue, quote_phrase=True)
        if len(phrases) >= max_phrases:
            return phrases

    compact_question = _collapse_text(question)
    for phrase in re.findall(r"[\"“”']([^\"“”']{3,80})[\"“”']", compact_question):
        _append_query_component(phrases, phrase, quote_phrase=True)
        if len(phrases) >= max_phrases:
            return phrases

    for fact in required_facts:
        for anchor in fact.get("anchors") or []:
            anchor_text = _collapse_text(anchor)
            if re.search(r"\s", anchor_text):
                _append_query_component(phrases, anchor_text, quote_phrase=True)
                if len(phrases) >= max_phrases:
                    return phrases

    return phrases


def _build_compact_query(parts: List[str], *, max_parts: int = 7) -> str:
    selected: List[str] = []
    seen: set[str] = set()
    for part in parts:
        component = _collapse_text(part)[:80]
        if not component:
            continue
        key = component.strip('"').casefold()
        if key in seen:
            continue
        seen.add(key)
        selected.append(component)
        if len(selected) >= max_parts:
            break
    return _collapse_text(" ".join(selected))[:220]


def _stage_specific_search_queries(
    *,
    question: str,
    known_facts: Dict[str, Any],
    required_facts: List[Dict[str, Any]],
    source_clues: Optional[List[str]] = None,
    search_stage: str = "",
) -> List[str]:
    if not required_facts:
        return []

    known_values = [
        rendered
        for name, value in (known_facts or {}).items()
        for rendered in [_format_known_fact_for_query(str(name), value)]
        if rendered
    ]
    phrases = _query_anchor_phrases(question, required_facts, source_clues or [])
    terms = _query_anchor_terms(question, required_facts)
    known_signatures = {value.rstrip("%").casefold() for value in known_values}
    terms = [term for term in terms if term.rstrip("%").casefold() not in known_signatures]
    cues = _required_fact_query_cues(required_facts)

    queries: List[str] = []
    if search_stage == "source_tracing" and source_clues:
        candidate_parts = (
            [*source_clues[:2], *known_values, *cues[:2]],
            [*source_clues[:1], *phrases[:1], *terms[:3], *cues[:2]],
            [*source_clues[:2], *terms[:4]],
        )
    elif search_stage == "methodology_sample" or _requires_methodology_sample(required_facts):
        candidate_parts = (
            [*known_values, *phrases[:2], *cues[:2]],
            [*phrases[:1], *known_values, *terms[:3], *cues[:2]],
            [*known_values, *terms[:4], *cues[:2]],
        )
    else:
        candidate_parts = (
            [*phrases[:2], *known_values, *terms[:4]],
            [*phrases[:1], *known_values, *terms[:3], *cues[:2]],
            [*known_values, *terms[:5], *cues[:2]],
        )

    for parts in candidate_parts:
        query = _build_compact_query(parts)
        if query and query.lower() not in {item.lower() for item in queries}:
            queries.append(query)
        if len(queries) >= 3:
            break

    return queries


def _build_evidence_graph(
    *,
    sources: List[Dict[str, Any]],
    evidence: List[Dict[str, Any]],
    conflicts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    fact_names: set[str] = set()
    for source in sources:
        source_id = source.get("id")
        node_id = f"source-{source_id}" if source_id is not None else ""
        if not node_id:
            continue
        nodes.append(
            {
                "id": node_id,
                "type": "source",
                "url": source.get("url", ""),
                "title": source.get("title", ""),
                "hop": source.get("hop"),
                "query": source.get("query", []),
                "opened_text": source.get("opened_text", ""),
                "quote": source.get("quote", ""),
            }
        )

    for index, item in enumerate(evidence, start=1):
        evidence_id = item.get("id") or f"evidence-{index}"
        nodes.append(
            {
                "id": evidence_id,
                "type": "evidence",
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "source_id": item.get("source_id"),
                "supports_fact": item.get("supports_fact", ""),
                "contradicts_fact": item.get("contradicts_fact", []),
                "value": item.get("value"),
                "quote": item.get("quote_or_summary", ""),
            }
        )
        source_id = item.get("source_id")
        if source_id is not None:
            edges.append(
                {
                    "source": f"source-{source_id}",
                    "target": evidence_id,
                    "relation": "contains",
                }
            )
        fact_name = _collapse_text(item.get("supports_fact") or "")
        if fact_name:
            fact_id = f"fact-{fact_name}"
            fact_names.add(fact_name)
            relation = "contradicts" if item.get("contradicts_fact") else "supports"
            edges.append(
                {
                    "source": evidence_id,
                    "target": fact_id,
                    "relation": relation,
                }
            )

    for fact_name in sorted(fact_names):
        nodes.append(
            {
                "id": f"fact-{fact_name}",
                "type": "fact",
                "name": fact_name,
            }
        )

    for index, conflict in enumerate(conflicts, start=1):
        conflict_id = conflict.get("id") or f"conflict-{index}"
        nodes.append(
            {
                "id": conflict_id,
                "type": "conflict",
                "fact": conflict.get("fact", ""),
                "selected_value": conflict.get("selected_value"),
                "value_count": conflict.get("value_count", 0),
                "reason": conflict.get("reason", ""),
            }
        )
        fact_name = _collapse_text(conflict.get("fact") or "")
        if fact_name:
            edges.append(
                {
                    "source": conflict_id,
                    "target": f"fact-{fact_name}",
                    "relation": "blocks_finalization",
                }
            )

    return {
        "method": "web_research_session",
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
    }


def _build_research_summary(
    *,
    question: str,
    known_facts: Dict[str, Any],
    required_facts: List[Dict[str, Any]],
    facts: Dict[str, Any],
    evidence: List[Dict[str, Any]],
    conflicts: List[Dict[str, Any]],
    missing_facts: List[str],
    queries: List[str],
    source_clues: List[str],
    inspected_urls: List[str],
    sources: List[Dict[str, Any]],
    hop: int,
    max_hops: int,
    search_stage: str,
    should_continue_search: bool,
    can_finalize: bool,
) -> Dict[str, Any]:
    supported_facts = []
    for fact in required_facts:
        fact_name = str(fact.get("name") or "")
        if not fact_name or fact_name not in facts:
            continue
        supported_facts.append(
            {
                "name": fact_name,
                "type": fact.get("type", ""),
                "description": fact.get("description", ""),
                "value": facts.get(fact_name),
            }
        )

    open_questions = []
    for fact in required_facts:
        fact_name = str(fact.get("name") or "")
        if fact_name not in missing_facts:
            continue
        open_questions.append(
            {
                "name": fact_name,
                "type": fact.get("type", ""),
                "description": fact.get("description", ""),
            }
        )

    if can_finalize:
        decision_status = "finalize"
        decision_reason = "all required facts are supported and no unresolved conflicts remain"
    elif conflicts:
        decision_status = "continue_search" if hop < max_hops else "budget_exhausted"
        decision_reason = "unresolved conflicts remain between opened-page evidence values"
    elif missing_facts:
        decision_status = "continue_search" if hop < max_hops else "budget_exhausted"
        decision_reason = "required facts are still missing from opened-page evidence"
    else:
        decision_status = "finalize" if evidence else "continue_search"
        decision_reason = (
            "opened-page evidence is sufficient"
            if evidence
            else "no useful opened-page evidence was extracted"
        )

    confidence = "high" if can_finalize else "medium" if evidence else "low"
    if conflicts and not can_finalize:
        confidence = "low"

    return {
        "question": question,
        "subgoals": [
            {
                "name": str(fact.get("name") or ""),
                "type": fact.get("type", ""),
                "description": fact.get("description", ""),
            }
            for fact in required_facts
        ]
        or [{"name": "answer question from web evidence", "type": "session", "description": question}],
        "known_facts": known_facts,
        "open_questions": open_questions,
        "queries": queries[-12:],
        "sources": sources[-12:],
        "evidence": evidence[-24:],
        "conflicts": conflicts,
        "confidence": confidence,
        "decision": {
            "status": decision_status,
            "reason": decision_reason,
        },
        "should_continue_search": should_continue_search,
        "can_finalize": can_finalize,
        "supported_facts": supported_facts,
        "missing_facts": missing_facts,
        "source_clues": source_clues[-12:],
        "inspected_urls": inspected_urls[-12:],
        "hop": hop,
        "max_hops": max_hops,
        "search_stage": search_stage,
    }


class WebEvidenceJudge:
    """LLM-backed judge for planner-contract webpage evidence."""

    def __init__(
        self,
        model: Any,
        *,
        max_page_chars: int = 18000,
        system_prompt: str = WEB_EVIDENCE_JUDGE_SYSTEM_PROMPT,
    ) -> None:
        from camel.agents import ChatAgent

        self.max_page_chars = max(2000, int(max_page_chars or 9000))
        self.agent = ChatAgent(
            system_message=system_prompt,
            model=model,
            message_window_size=8,
            token_limit=getattr(model, "token_limit", None),
        )

    def __call__(
        self,
        *,
        question: str,
        known_facts: Dict[str, Any],
        required_facts: List[Dict[str, Any]],
        source: Dict[str, Any],
        page_text: str,
        research_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "planner_subtask": question,
            "known_facts": known_facts,
            "target_facts": required_facts,
            "source": source,
            "opened_page_text": _truncate_for_judge(page_text, self.max_page_chars),
            "search_context": research_state or {},
            "output_schema": {
                "facts": {
                    "slot_name": "value only when the opened page satisfies that target fact"
                },
                "evidence": [
                    {
                        "supports_fact": "slot_name",
                        "value": "extracted value",
                        "quote_or_summary": "short opened-page quote or faithful summary",
                        "anchor_coverage": ["planner anchors supported by this context"],
                        "reasoning": "brief why this satisfies or does not satisfy the contract",
                    }
                ],
                "contradictions": [
                    {
                        "supports_fact": "slot_name",
                        "value": "conflicting value",
                        "quote_or_summary": "short opened-page quote or faithful summary",
                        "anchor_coverage": ["planner anchors supported by this context"],
                        "reasoning": "brief why this conflicts with the contract",
                    }
                ],
                "missing_facts": ["slot_name"],
                "can_finalize": False,
                "confidence": "low|medium|high",
                "pass_reason": "why the page is useless, unrelated, or lacks target facts",
            },
        }
        prompt = (
            "Extract target facts from this opened page, or pass if it does not contain them. "
            "Return JSON matching output_schema exactly, with no markdown.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
        )
        self.agent.reset()
        response = self.agent.step(prompt)
        parsed = getattr(response.msg, "parsed", None)
        if isinstance(parsed, WebEvidenceJudgeDecision):
            return parsed.model_dump()
        return _parse_judge_decision(response.msg.content).model_dump()


class WebTargetFactExtractor:
    """LLM-backed extractor for web-verifiable target facts."""

    def __init__(
        self,
        model: Any,
        *,
        system_prompt: str = WEB_TARGET_FACT_EXTRACTOR_SYSTEM_PROMPT,
    ) -> None:
        from camel.agents import ChatAgent

        self.agent = ChatAgent(
            system_message=system_prompt,
            model=model,
            message_window_size=8,
            token_limit=getattr(model, "token_limit", None),
        )

    def __call__(
        self,
        *,
        question: str,
        known_facts: Dict[str, Any],
        original_question: str = "",
        active_subtask: str = "",
        upstream_evidence: Optional[List[Any]] = None,
        local_clues: Optional[List[str]] = None,
        missing_facts: Optional[List[str]] = None,
        accepted_source_hint: Any = None,
        target_facts: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "original_question": _collapse_text(original_question),
            "active_subtask": _collapse_text(active_subtask or question),
            "tool_question": _collapse_text(question),
            "known_facts": known_facts or {},
            "upstream_evidence": _compact_context_items(
                upstream_evidence,
                max_items=12,
                max_chars=1600,
            ),
            "local_clues": _compact_context_strings(
                local_clues,
                max_items=12,
                max_chars=300,
            ),
            "missing_facts": _compact_context_strings(
                missing_facts,
                max_items=12,
                max_chars=220,
            ),
            "accepted_source_hint": _compact_context_items(
                accepted_source_hint,
                max_items=5,
                max_chars=800,
            ),
            "proposed_target_facts": _compact_context_items(
                target_facts,
                max_items=10,
                max_chars=800,
            ),
            "output_schema": {
                "known_facts": {
                    "local_clues": ["upstream clues that should anchor search"],
                    "evidence_entries": ["prior evidence entries useful for search"],
                    "other_key": "other known values from context",
                },
                "required_facts": [
                    {
                        "name": "stable_slot_name",
                        "type": "date|integer|percentage|money|year|entity|string|scalar",
                        "description": "what exact fact web evidence must fill or verify",
                        "anchors": [
                            "exact upstream names/numbers/text that must appear or be supported"
                        ],
                        "evidence_requirement": "what opened page text must prove",
                    }
                ],
                "target_facts": [
                    "same structure as required_facts; duplicate for compatibility"
                ],
                "anchors": ["global upstream anchors for search"],
                "missing_facts": ["why extraction could not identify a slot"],
                "reasoning": "brief extraction rationale",
            },
        }
        prompt = (
            "Extract web target facts from this full context. "
            "Return JSON matching output_schema exactly, with no markdown.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
        )
        self.agent.reset()
        response = self.agent.step(prompt)
        parsed = getattr(response.msg, "parsed", None)
        if isinstance(parsed, WebTargetFactDecision):
            return parsed.model_dump()
        return _parse_target_fact_decision(response.msg.content).model_dump()


class WebFactAndPlanDecision(BaseModel):
    known_facts: Dict[str, Any] = Field(default_factory=dict)
    required_facts: List[Dict[str, Any]] = Field(default_factory=list)
    target_facts: List[Dict[str, Any]] = Field(default_factory=list)
    anchors: List[str] = Field(default_factory=list)
    missing_facts: List[str] = Field(default_factory=list)
    reasoning: str = ""
    research_plan: List[Dict[str, Any]] = Field(default_factory=list)


class WebFactAndPlanExtractor:
    """LLM-backed extractor for web-verifiable target facts + research plan."""

    def __init__(
        self,
        model: Any,
        *,
        system_prompt: str = WEB_FACT_AND_PLAN_EXTRACTOR_SYSTEM_PROMPT,
    ) -> None:
        from camel.agents import ChatAgent

        self.agent = ChatAgent(
            system_message=system_prompt,
            model=model,
            message_window_size=8,
            token_limit=getattr(model, "token_limit", None),
        )

    def __call__(
        self,
        *,
        question: str,
        known_facts: Dict[str, Any],
        original_question: str = "",
        active_subtask: str = "",
        upstream_evidence: Optional[List[Any]] = None,
        local_clues: Optional[List[str]] = None,
        missing_facts: Optional[List[str]] = None,
        accepted_source_hint: Any = None,
        target_facts: Optional[List[Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "original_question": _collapse_text(original_question),
            "active_subtask": _collapse_text(active_subtask or question),
            "tool_question": _collapse_text(question),
            "known_facts": known_facts or {},
            "upstream_evidence": _compact_context_items(
                upstream_evidence,
                max_items=12,
                max_chars=1600,
            ),
            "local_clues": _compact_context_strings(
                local_clues,
                max_items=12,
                max_chars=300,
            ),
            "missing_facts": _compact_context_strings(
                missing_facts,
                max_items=12,
                max_chars=220,
            ),
            "accepted_source_hint": _compact_context_items(
                accepted_source_hint,
                max_items=5,
                max_chars=800,
            ),
            "proposed_target_facts": _compact_context_items(
                target_facts,
                max_items=10,
                max_chars=800,
            ),
            "output_schema": {
                "known_facts": {
                    "local_clues": ["upstream clues that should anchor search"],
                    "evidence_entries": ["prior evidence entries useful for search"],
                    "other_key": "other known values from context",
                },
                "required_facts": [
                    {
                        "name": "stable_slot_name",
                        "type": "date|integer|percentage|money|year|entity|string|scalar",
                        "description": "what exact fact web evidence must fill or verify",
                        "anchors": [
                            "exact upstream names/numbers/text that must appear or be supported"
                        ],
                        "evidence_requirement": "what opened page text must prove",
                    }
                ],
                "research_plan": [
                    {
                        "step_goal": "what to search for in this step",
                        "search_terms": ["query 1", "query 2"],
                        "prerequisite": "previous step goal or null",
                        "target_fact_names": ["fact_name_1", "fact_name_2"],
                    }
                ],
                "target_facts": [
                    "same structure as required_facts; duplicate for compatibility"
                ],
                "anchors": ["global upstream anchors for search"],
                "missing_facts": ["why extraction could not identify a slot"],
                "reasoning": "brief extraction rationale",
            },
        }
        prompt = (
            "Extract web target facts and produce a research plan from this full context. "
            "Return JSON matching output_schema exactly, with no markdown.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
        )
        self.agent.reset()
        response = self.agent.step(prompt)
        parsed = getattr(response.msg, "parsed", None)
        if isinstance(parsed, WebFactAndPlanDecision):
            return parsed.model_dump()
        return _parse_fact_and_plan_decision(response.msg.content)


class WebCandidateSourceSummarizer:
    """LLM-backed summarizer for Brave Web Search candidate pages."""

    def __init__(
        self,
        model: Any,
        *,
        max_page_chars: int = 12000,
        system_prompt: str = WEB_CANDIDATE_SOURCE_SUMMARIZER_SYSTEM_PROMPT,
    ) -> None:
        from camel.agents import ChatAgent

        self.max_page_chars = max(2000, int(max_page_chars or 12000))
        self.agent = ChatAgent(
            system_message=system_prompt,
            model=model,
            message_window_size=8,
            token_limit=getattr(model, "token_limit", None),
        )

    def __call__(
        self,
        *,
        query: str,
        question: str,
        known_facts: Dict[str, Any],
        required_facts: List[Dict[str, Any]],
        source: Dict[str, Any],
        page_text: str,
        research_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "query": query,
            "planner_subtask": question,
            "known_facts": known_facts,
            "target_facts": required_facts,
            "source": {
                "url": source.get("url", ""),
                "title": source.get("title", ""),
                "snippet": source.get("snippet", ""),
            },
            "search_context": research_state or {},
            "opened_page_text": _truncate_for_judge(page_text, self.max_page_chars),
            "output_schema": {
                "answer_summary": "1-3 query-relevant sentences, <=600 chars",
                "candidate_facts": ["candidate clue only, <=5 items, <=240 chars each"],
                "anchor_matches": ["matched exact anchors, <=10 items, <=160 chars each"],
                "missing_anchors": ["important target anchors not found, <=10 items"],
                "conflict": False,
                "reasoning": "brief usefulness/rejection rationale, <=300 chars",
            },
        }
        prompt = (
            "Summarize this Brave Web Search candidate page for source ranking only. "
            "Return JSON matching output_schema exactly, with no markdown.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
        )
        self.agent.reset()
        response = self.agent.step(prompt)
        parsed = getattr(response.msg, "parsed", None)
        if isinstance(parsed, WebCandidateSourceSummaryDecision):
            return _normalize_candidate_source_summary(parsed)
        return _normalize_candidate_source_summary(response.msg.content)


class WebSearchQueryPlanner:
    """LLM-backed planner for concise web search queries."""

    def __init__(
        self,
        model: Any,
        *,
        system_prompt: str = WEB_SEARCH_QUERY_PLANNER_SYSTEM_PROMPT,
    ) -> None:
        from camel.agents import ChatAgent

        self.agent = ChatAgent(
            system_message=system_prompt,
            model=model,
            message_window_size=8,
            token_limit=getattr(model, "token_limit", None),
        )

    def __call__(
        self,
        *,
        question: str,
        known_facts: Dict[str, Any],
        required_facts: List[Dict[str, Any]],
        max_queries: int = 3,
        missing_facts: Optional[List[str]] = None,
        source_clues: Optional[List[str]] = None,
        inspected_urls: Optional[List[str]] = None,
        previous_queries: Optional[List[str]] = None,
        hop: int = 1,
        search_stage: str = "",
        research_state: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        payload = {
            "web_subtask": question,
            "known_facts": known_facts,
            "required_facts": required_facts,
            "missing_facts": missing_facts or [],
            "source_clues": source_clues or [],
            "inspected_urls": inspected_urls or [],
            "previous_queries": previous_queries or [],
            "hop": hop,
            "search_stage": search_stage or "exact_match",
            "research_state": research_state or {},
            "max_queries": max(1, min(int(max_queries or 3), 5)),
            "output_schema": {
                "queries": [
                    "concise search query tied to one target fact and at least one upstream anchor"
                ]
            },
        }
        prompt = (
            "Generate search-engine queries for this web research subtask. "
            "Return JSON only.\n\n"
            + json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default)
        )
        self.agent.reset()
        response = self.agent.step(prompt)
        parsed = getattr(response.msg, "parsed", None)
        if isinstance(parsed, WebSearchQueryPlannerDecision):
            return _normalize_query_candidates(parsed, max_queries=max_queries)
        return _parse_query_planner_decision(
            response.msg.content,
            max_queries=max_queries,
        ).queries


def extract_known_facts(question: str) -> Dict[str, Any]:
    """Extract simple facts already given in the subtask prompt."""
    compact = _collapse_text(question)
    known: Dict[str, Any] = {}

    percent_match = re.search(
        r"(?:\bP\s*=\s*)?(\d+(?:\.\d+)?)\s*(?:%|percent\b)",
        compact,
        flags=re.I,
    )
    if percent_match:
        raw_value = percent_match.group(1)
        value: Any = float(raw_value) if "." in raw_value else int(raw_value)
        known["percentage"] = value

    return known


def filter_candidate_sources(
    candidates: Iterable[Dict[str, Any]],
    max_sources: int = 5,
    require_official: bool = False,
) -> List[Dict[str, str]]:
    """Deduplicate search results without domain allow/deny lists."""
    seen: set[str] = set()
    ranked: List[tuple[int, Dict[str, str]]] = []

    for raw in candidates:
        url = _normalize_url(str(raw.get("url") or raw.get("link") or ""))
        if not url or url in seen:
            continue
        seen.add(url)

        title = _collapse_text(raw.get("title") or raw.get("name") or url)
        snippet = _collapse_text(
            raw.get("snippet")
            or raw.get("description")
            or raw.get("search_snippet")
            or raw.get("content")
        )
        item = {"title": title, "url": url, "snippet": snippet}

        score = 0
        if len(snippet) > 40:
            score += 3

        ranked.append((score, item))

    ranked.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in ranked[: max(1, int(max_sources or 5))]]


def _is_meaningful_text(text: Any) -> bool:
    compact = _collapse_text(text)
    if len(compact) < 160:
        return False
    lowered = compact.lower()
    return not any(
        marker in lowered
        for marker in (
            "could not fetch text",
            "no search results found",
            "captcha",
            "access denied",
        )
    )


def _run_async_from_sync(coro_factory: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    result_box: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            result_box["result"] = asyncio.run(coro_factory())
        except BaseException as exc:
            result_box["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result_box:
        raise result_box["error"]
    return result_box.get("result")


def _extract_relevant_snippets(text: str, question: str, limit: int = 2) -> List[Dict[str, Any]]:
    compact = re.sub(r"\s+", " ", text or "")
    chunks = [
        chunk.strip()
        for chunk in re.split(r"(?<=[.!?])\s+|\n+", compact)
        if len(chunk.strip()) >= 50
    ]
    keywords = {token.lower() for token in _tokenize(question)}
    scored: List[tuple[int, str]] = []
    for chunk in chunks[:300]:
        lowered = chunk.lower()
        score = sum(1 for keyword in keywords if keyword in lowered)
        if score:
            scored.append((score, chunk[:700]))
    if not scored and chunks:
        scored.append((1, chunks[0][:700]))
    scored.sort(key=lambda pair: (pair[0], len(pair[1])), reverse=True)
    return [
        {
            "quote_or_summary": snippet,
            "relevance": "matches query terms" if score > 1 else "general page evidence",
            "confidence": min(0.95, 0.45 + score * 0.1),
        }
        for score, snippet in scored[:limit]
    ]


def _number_from_text(raw: str) -> Optional[int]:
    cleaned = raw.replace(",", "")
    if not cleaned.isdigit():
        return None
    value = int(cleaned)
    if value <= 1:
        return None
    return value


def _context_window(text: str, start: int, end: int, radius: int = 260) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return _collapse_text(text[left:right])


def _near_percent_marker(text: str, start: int, end: int) -> bool:
    right = text[end : min(len(text), end + 24)].lower()
    left = text[max(0, start - 16) : start].lower()
    return bool(
        re.match(r"\s*(?:%|percent\b|percentage\b)", right)
        or re.search(r"(?:%|percent\b|percentage\b)\s*$", left)
    )


def _anchor_in_context(anchor: str, context: str) -> bool:
    normalized = str(anchor or "").strip().lower()
    if not normalized:
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?", normalized):
        return bool(re.search(rf"(?<!\d){re.escape(normalized)}(?!\d)", context))
    return normalized in context


def _fact_context_anchor_matches(
    context: str,
    question: str,
    fact: Dict[str, Any],
) -> List[str]:
    lowered = context.lower()
    anchors = [str(anchor) for anchor in fact.get("anchors") or []]
    matches = [
        anchor
        for anchor in anchors
        if _anchor_in_context(anchor, lowered)
    ]

    known_values = _known_scalar_anchor_values(question)
    if known_values and fact.get("type") != "percentage":
        if not any(_anchor_in_context(value, lowered) for value in known_values):
            return []

    if not anchors:
        return ["no_explicit_anchor"]

    required_match_count = 1 if len(anchors) <= 2 else 2
    if len(matches) < required_match_count:
        return []
    return matches


def _iter_scalar_value_matches(text: str, fact: Dict[str, Any]) -> Iterable[re.Match[str]]:
    fact_type = str(fact.get("type") or "scalar")
    number_pattern = r"\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?"
    if fact_type == "date":
        date_patterns = (
            rf"\b(?:{MONTH_NAME_PATTERN})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{4}}\b",
            rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTH_NAME_PATTERN})\.?,?\s+\d{{4}}\b",
            r"\b\d{4}-\d{2}-\d{2}\b",
        )
        for pattern in date_patterns:
            yield from re.finditer(pattern, text, flags=re.I)
        return
    if fact_type == "year":
        yield from re.finditer(r"\b(?:18|19|20)\d{2}\b", text)
        return
    if fact_type == "percentage":
        yield from re.finditer(r"\b\d+(?:\.\d+)?\s*(?:%|percent\b|percentage\b)", text, flags=re.I)
        return
    if fact_type == "money":
        yield from re.finditer(
            r"(?:[$£€]\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?|\b\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:USD|GBP|EUR|dollars?|pounds?|euros?)\b)",
            text,
            flags=re.I,
        )
        return
    yield from re.finditer(rf"\b(?:{number_pattern})\b", text)


def _normalize_scalar_value(match: re.Match[str], text: str, fact: Dict[str, Any]) -> Any:
    raw = _collapse_text(match.group(0))
    fact_type = str(fact.get("type") or "scalar")
    if fact_type == "integer":
        if _near_percent_marker(text, match.start(), match.end()):
            return None
        cleaned = raw.replace(",", "")
        if not re.fullmatch(r"\d+(?:\.0+)?", cleaned):
            return None
        value = int(float(cleaned))
        if value <= 1:
            return None
        context = _context_window(text, match.start(), match.end(), radius=60).lower()
        if 1800 <= value <= 2100 and re.search(
            rf"\b(?:year|date|launched|released|published|{MONTH_NAME_PATTERN})\b",
            context,
            flags=re.I,
        ):
            return None
        return value
    if fact_type == "year":
        return int(raw)
    if fact_type == "percentage":
        value_match = re.search(r"\d+(?:\.\d+)?", raw)
        if not value_match:
            return None
        value = float(value_match.group(0))
        return int(value) if value.is_integer() else value
    return raw


def _extract_scalar_fact_evidence(
    text: str,
    question: str,
    fact: Dict[str, Any],
) -> List[Dict[str, Any]]:
    compact = _collapse_text(text)
    if not compact:
        return []

    evidence: List[Dict[str, Any]] = []
    seen_values: set[str] = set()
    for match in _iter_scalar_value_matches(compact, fact):
        value = _normalize_scalar_value(match, compact, fact)
        if value is None:
            continue
        value_key = str(value).lower()
        if value_key in seen_values:
            continue
        quote = _context_window(compact, match.start(), match.end())
        anchor_matches = _fact_context_anchor_matches(quote, question, fact)
        if not anchor_matches:
            continue
        seen_values.add(value_key)
        evidence.append(
            {
                "name": fact.get("name"),
                "value": value,
                "quote_or_summary": quote[:700],
                "anchor_matches": anchor_matches,
            }
        )
    return evidence


def _extract_sample_size_evidence(
    text: str,
    question: str,
) -> List[Dict[str, Any]]:
    compact = _collapse_text(text)
    if not compact:
        return []

    entity_terms: List[str] = []
    for token in _tokenize(question):
        term = token.lower().strip(".,;:()[]{}\"'’“”")
        if not term or term in SCALAR_CONTROL_WORDS or re.search(r"\d", term):
            continue
        if term not in entity_terms:
            entity_terms.append(term)
        if len(entity_terms) >= 12:
            break
    entity_pattern = (
        "|".join(re.escape(term) for term in entity_terms)
        if entity_terms
        else r"[A-Za-z][A-Za-z0-9&.'’/-]{2,}"
    )
    number_pattern = r"\d{1,3}(?:,\d{3})+|\d{2,7}"
    patterns = [
        rf"\bsample size\D{{0,40}}(?P<num>{number_pattern})\b",
        rf"\b(?:sample of|surveyed|analy[sz]ed|looked at|studied|included)\D{{0,80}}(?P<num>{number_pattern})\D{{0,80}}(?:{entity_pattern})\b",
        rf"\b(?P<num>{number_pattern})\D{{0,80}}(?:{entity_pattern})\D{{0,100}}(?:sample|surveyed|analy[sz]ed|looked at|studied|methodology|study)\b",
        rf"\btop\s+(?P<num>{number_pattern})\D{{0,50}}(?:{entity_pattern})\b",
    ]

    evidence: List[Dict[str, Any]] = []
    seen_values: set[int] = set()
    for pattern in patterns:
        for match in re.finditer(pattern, compact, flags=re.I):
            value = _number_from_text(match.group("num"))
            if value is None or value in seen_values:
                continue
            seen_values.add(value)
            quote = _context_window(compact, match.start(), match.end())
            evidence.append(
                {
                    "name": "sample_size",
                    "value": value,
                    "quote_or_summary": quote[:700],
                }
            )
    return evidence


def _extract_required_fact_evidence(
    text: str,
    question: str,
    required_facts: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    evidence: List[Dict[str, Any]] = []
    for fact in required_facts:
        evidence.extend(_extract_scalar_fact_evidence(text, question, fact))
    return evidence


class WebSearchAgentToolkit(BaseToolkit):
    r"""High-level web research pipeline for source discovery and evidence."""

    def __init__(
        self,
        search_toolkit: Any,
        document_toolkit: Any,
        *,
        browser_toolkit: Optional[Any] = None,
        mcp_tools: Optional[Iterable[FunctionTool]] = None,
        evidence_judge: Optional[Callable[..., Dict[str, Any]]] = None,
        query_planner: Optional[Callable[..., Any]] = None,
        target_fact_extractor: Optional[Callable[..., Any]] = None,
        source_summarizer: Optional[Callable[..., Any]] = None,
        research_plan_extractor: Optional[Callable[..., Any]] = None,
        fact_plan_extractor: Optional[Callable[..., Any]] = None,
        tool_cache_backend: Optional[Any] = None,
        url_content_cache: Optional[Dict[str, str]] = None,
        shared_sample_memory: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.search_toolkit = search_toolkit
        self.document_toolkit = document_toolkit
        self.browser_toolkit = browser_toolkit
        self.evidence_judge = evidence_judge
        self.query_planner = query_planner
        self.target_fact_extractor = target_fact_extractor
        self.source_summarizer = source_summarizer
        self.research_plan_extractor = research_plan_extractor
        self.fact_plan_extractor = fact_plan_extractor
        self.tool_cache_backend = tool_cache_backend
        self.url_content_cache = url_content_cache or {}
        self.shared_sample_memory = shared_sample_memory

    def _get_tool_cache(self) -> Optional[Any]:
        backend = self.tool_cache_backend
        if backend is None or not getattr(backend, "enabled", False):
            return None
        return backend

    def _proxy_diagnostic_hint(self) -> str:
        proxy_parts = []
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY"):
            value = os.environ.get(key) or os.environ.get(key.lower())
            proxy_parts.append(f"{key}={'set' if value else 'unset'}")
        return (
            "Check proxy/TLS connectivity and Brave API reachability "
            f"({', '.join(proxy_parts)})."
        )

    def _is_brave_retryable_error(self, exc: Exception) -> bool:
        text = str(exc).lower()
        return any(
            marker in text
            for marker in (
                "ssleoferror",
                "unexpected_eof_while_reading",
                "connection reset",
                "remote end closed connection",
                "temporarily unavailable",
                "timeout",
                "timed out",
            )
        )

    def _search_brave(self, query: str, max_results: int) -> List[Dict[str, str]]:
        if not os.getenv("BRAVE_API_KEY"):
            raise RuntimeError("BRAVE_API_KEY is not configured")

        cache = self._get_tool_cache()
        if cache is not None:
            cached = cache.get("brave_search", {"query": query, "max_results": max_results})
            if cached is not None:
                return cached

        max_attempts = 3
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                with futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        self.search_toolkit.search_brave,
                        q=query,
                        count=max(1, min(max_results, 20)),
                        result_filter="web",
                        text_decorations=False,
                    )
                    data = future.result(timeout=15)
                break
            except TimeoutError:
                last_exc = TimeoutError(f"Brave search timed out for query: {query}")
                if attempt < max_attempts:
                    time.sleep(min(0.5 * attempt, 2.0))
                    continue
                raise RuntimeError(f"Brave search timed out after {max_attempts} attempts") from last_exc
            except Exception as exc:
                last_exc = exc
                if self._is_brave_retryable_error(exc) and attempt < max_attempts:
                    time.sleep(min(0.5 * attempt, 2.0))
                    continue
                if self._is_brave_retryable_error(exc):
                    raise RuntimeError(
                        "Brave search failed after retryable network/TLS errors: "
                        f"{exc}. {self._proxy_diagnostic_hint()}"
                    ) from exc
                raise
        else:  # pragma: no cover - loop always exits via break or raise.
            raise RuntimeError(f"Brave search failed: {last_exc}")

        results = data.get("results", []) if isinstance(data, dict) else data
        candidates: List[Dict[str, Any]] = []
        for item in results or []:
            if not isinstance(item, dict):
                continue
            candidates.append(
                {
                    "title": _collapse_text(item.get("title")),
                    "url": _collapse_text(item.get("url")),
                    "snippet": _collapse_text(
                        item.get("description")
                        or " ".join(item.get("extra_snippets") or [])
                    ),
                }
            )

        if cache is not None and candidates:
            cache.set("brave_search", {"query": query, "max_results": max_results}, candidates)
        return candidates

    def _fallback_candidate_summary(
        self,
        *,
        query: str,
        question: str,
        required_facts: List[Dict[str, Any]],
        page_text: str,
    ) -> Dict[str, Any]:
        snippets = _extract_relevant_snippets(
            page_text,
            _collapse_text(f"{query} {question}"),
            limit=3,
        )
        summaries: List[str] = []
        for snippet in snippets:
            quote = _collapse_text(
                snippet.get("quote_or_summary")
                or snippet.get("quote")
                or snippet.get("summary")
            )
            if quote:
                summaries.append(quote[:240])
        answer_summary = _collapse_text(" ".join(summaries))[:600]
        return {
            "answer_summary": answer_summary,
            "candidate_facts": [],
            "anchor_matches": _compact_context_strings(
                _task_anchor_matches(answer_summary, question, required_facts),
                max_items=10,
                max_chars=160,
            ),
            "missing_anchors": [],
            "conflict": False,
            "reasoning": "fallback snippet extraction used for candidate ranking",
        }

    def _summarize_candidate_source(
        self,
        *,
        query: str,
        question: str,
        known_facts: Dict[str, Any],
        required_facts: List[Dict[str, Any]],
        source: Dict[str, Any],
        page_text: str,
        research_state: Optional[Dict[str, Any]],
        failures: List[str],
    ) -> Dict[str, Any]:
        if self.source_summarizer is not None:
            try:
                raw = self.source_summarizer(
                    query=query,
                    question=question,
                    known_facts=known_facts,
                    required_facts=required_facts,
                    source=source,
                    page_text=page_text,
                    research_state=research_state or {},
                )
                summary = _normalize_candidate_source_summary(raw)
                summary["source_summary_status"] = "llm_summary"
                return summary
            except Exception as exc:
                failures.append(
                    f"candidate source summarizer failed for {source.get('url')}: {exc}"
                )
        summary = self._fallback_candidate_summary(
            query=query,
            question=question,
            required_facts=required_facts,
            page_text=page_text,
        )
        summary["source_summary_status"] = "fallback_snippet"
        return summary

    def _search_brave_summarized_sources(
        self,
        query: str,
        max_results: int,
        *,
        question: str,
        known_facts: Dict[str, Any],
        required_facts: List[Dict[str, Any]],
        research_state: Optional[Dict[str, Any]],
        failures: List[str],
    ) -> List[Dict[str, Any]]:
        results = self._search_brave(query, max_results)
        candidates: List[Dict[str, Any]] = []
        summary_cap = max(1, min(int(max_results or 5), 5))

        for index, raw in enumerate(results or []):
            source = {
                "title": _collapse_text(raw.get("title")),
                "url": _collapse_text(raw.get("url")),
                "snippet": _collapse_text(raw.get("snippet")),
                "query": query,
                "queries": [query],
                "source_discovery": "brave_web_search",
            }
            normalized_url = _normalize_url(source["url"])
            if not normalized_url:
                continue
            source["url"] = normalized_url
            if index >= summary_cap:
                candidates.append(source)
                continue

            local_failures: List[str] = []
            page_text = ""
            try:
                page_text = self._read_page(source["url"], question, local_failures)
            except Exception as exc:
                local_failures.append(
                    f"candidate summary reader failed for {source['url']}: {exc}"
                )
            failures.extend(local_failures)

            if not _is_meaningful_text(page_text):
                source["source_summary_status"] = "reader_failed_or_insufficient"
                candidates.append(source)
                continue

            summary = self._summarize_candidate_source(
                query=query,
                question=question,
                known_facts=known_facts,
                required_facts=required_facts,
                source=source,
                page_text=page_text,
                research_state=research_state,
                failures=failures,
            )
            source["answer_summary"] = summary.get("answer_summary", "")
            if source["answer_summary"]:
                source["citation_summaries"] = [source["answer_summary"]]
            source["candidate_facts"] = summary.get("candidate_facts", [])
            source["anchor_matches"] = summary.get("anchor_matches", [])
            source["missing_anchors"] = summary.get("missing_anchors", [])
            source["conflict"] = bool(summary.get("conflict"))
            source["summary_conflict"] = bool(summary.get("conflict"))
            source["summary_reasoning"] = summary.get("reasoning", "")
            source["source_summary_status"] = summary.get(
                "source_summary_status",
                "llm_summary" if self.source_summarizer is not None else "fallback_snippet",
            )
            candidates.append(source)

        return candidates

    def _read_with_firecrawl(self, url: str) -> str:
        api_key = os.getenv("FIRECRAWL_API_KEY")
        if not api_key:
            raise RuntimeError("FIRECRAWL_API_KEY is not configured")

        response = requests.post(
            "https://api.firecrawl.dev/v2/scrape",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "url": url,
                "formats": ["markdown"],
                "onlyMainContent": True,
                "timeout": 30000,
                "removeBase64Images": True,
                "blockAds": True,
            },
            timeout=45,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            status_code = getattr(exc.response, "status_code", None)
            if status_code == 402:
                raise FirecrawlPaymentRequiredError(
                    "Firecrawl API returned HTTP 402 Payment Required; "
                    "check Firecrawl credits/billing for FIRECRAWL_API_KEY."
                ) from exc
            raise
        payload = response.json()
        data = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(data, dict):
            return ""
        markdown = data.get("markdown")
        if markdown:
            return str(markdown)
        html = data.get("html") or data.get("rawHtml")
        return str(html or "")

    def _read_page(self, url: str, question: str, failures: List[str]) -> str:
        # 1. 先查 url_content_cache
        if self.url_content_cache and url in self.url_content_cache:
            cached = self.url_content_cache[url]
            if cached:
                return cached
        # 2. 走 Firecrawl
        label = "firecrawl"
        try:
            text = self._read_with_firecrawl(url)
        except FirecrawlPaymentRequiredError as exc:
            failures.append(f"{label} failed for {url}: {exc}")
            return ""
        except Exception as exc:
            failures.append(f"{label} failed for {url}: {exc}")
            return ""
        if _is_meaningful_text(text):
            # 3. 写入 url_content_cache
            if self.url_content_cache is not None:
                self.url_content_cache[url] = str(text)
            return str(text)
        if text:
            failures.append(f"{label} returned insufficient content for {url}")
        return ""

    def _judge_page_evidence(
        self,
        *,
        question: str,
        known_facts: Dict[str, Any],
        required_facts: List[Dict[str, Any]],
        source: Dict[str, Any],
        page_text: str,
        failures: List[str],
        research_state: Optional[Dict[str, Any]] = None,
    ) -> tuple[Dict[str, Any], bool]:
        if self.evidence_judge is None:
            return {}, False
        try:
            raw = self.evidence_judge(
                question=question,
                known_facts=known_facts,
                required_facts=required_facts,
                source=source,
                page_text=page_text,
                research_state=research_state or {},
            )
            if isinstance(raw, str):
                return json.loads(raw), False
            if isinstance(raw, WebEvidenceJudgeDecision):
                return raw.model_dump(), False
            if isinstance(raw, dict):
                return raw, False
            failures.append(
                f"evidence_judge returned unsupported result type for {source.get('url')}: "
                f"{type(raw).__name__}"
            )
        except Exception as exc:
            failures.append(f"evidence_judge failed for {source.get('url')}: {exc}")
        return {}, True

    def _plan_queries(
        self,
        *,
        question: str,
        known_facts: Dict[str, Any],
        required_facts: List[Dict[str, Any]],
        max_queries: int,
        failures: List[str],
        missing_facts: Optional[List[str]] = None,
        source_clues: Optional[List[str]] = None,
        inspected_urls: Optional[List[str]] = None,
        previous_queries: Optional[List[str]] = None,
        hop: int = 1,
        search_stage: str = "",
        research_state: Optional[Dict[str, Any]] = None,
        previous_subplan_result: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        queries: List[str] = []
        seen: set[str] = set()

        # Merge previous_subplan_result facts into known_facts
        if previous_subplan_result:
            raw_obs = previous_subplan_result.get("raw_observation", "")
            if raw_obs:
                try:
                    prev_facts = json.loads(raw_obs)
                    if isinstance(prev_facts, dict):
                        for k, v in prev_facts.items():
                            if k and v not in (None, "", [], {}):
                                known_facts.setdefault(str(k), v)
                except (json.JSONDecodeError, TypeError):
                    pass
            # Append previous missing_facts
            prev_missing = previous_subplan_result.get("missing_facts", [])
            if isinstance(prev_missing, list) and missing_facts is not None:
                for mf in prev_missing:
                    if mf and mf not in missing_facts:
                        missing_facts.append(mf)

        def add_query(raw_query: str) -> None:
            if len(queries) >= max_queries:
                return
            query = _collapse_text(raw_query)[:220]
            if not query:
                return
            key = query.lower()
            if key in seen:
                return
            seen.add(key)
            queries.append(query)

        if self.query_planner is not None:
            try:
                raw = self.query_planner(
                    question=question,
                    known_facts=known_facts,
                    required_facts=required_facts,
                    max_queries=max_queries,
                    missing_facts=missing_facts or [],
                    source_clues=source_clues or [],
                    inspected_urls=inspected_urls or [],
                    previous_queries=previous_queries or [],
                    hop=hop,
                    search_stage=search_stage,
                    research_state=research_state or {},
                )
                for query in _normalize_query_candidates(raw, max_queries=max_queries):
                    add_query(query)
            except Exception as exc:
                failures.append(f"query_planner failed: {exc}")

        for query in _stage_specific_search_queries(
            question=question,
            known_facts=known_facts,
            required_facts=required_facts,
            source_clues=source_clues or [],
            search_stage=search_stage,
        ):
            add_query(query)

        target_fact_context = " ".join(
            _collapse_text(
                " ".join(
                    [
                        str(fact.get("name") or ""),
                        str(fact.get("type") or ""),
                        str(fact.get("description") or ""),
                        " ".join(str(anchor) for anchor in fact.get("anchors") or []),
                    ]
                )
            )
            for fact in required_facts
        )
        fallback_text = _collapse_text(f"{question} {target_fact_context}")
        if source_clues or missing_facts:
            fallback_text = _collapse_text(
                " ".join(
                    [
                        fallback_text,
                        f"source clues: {' '.join(source_clues or [])}",
                        f"missing facts: {' '.join(missing_facts or [])}",
                    ]
                )
            )
        fallback_queries = plan_search_queries(fallback_text, max_queries=max_queries)
        if not queries:
            return fallback_queries

        seen = {query.lower() for query in queries}
        for query in fallback_queries:
            if len(queries) >= max_queries:
                break
            key = query.lower()
            if key in seen:
                continue
            seen.add(key)
            queries.append(query)
        return queries

    def _append_judged_evidence(
        self,
        *,
        decision: Dict[str, Any],
        source: Dict[str, str],
        page_text: str,
        page_record: Dict[str, Any],
        facts: Dict[str, Any],
        evidence: List[Dict[str, Any]],
    ) -> None:
        opened_text = _truncate_for_judge(page_text, 1200)
        judged_facts = decision.get("facts")
        if isinstance(judged_facts, dict):
            for fact_name, value in judged_facts.items():
                if fact_name and value not in (None, ""):
                    facts.setdefault(str(fact_name), value)

        raw_evidence = decision.get("evidence") or decision.get("evidence_refs") or []
        if isinstance(raw_evidence, dict):
            raw_evidence = [raw_evidence]
        for item in raw_evidence:
            if not isinstance(item, dict):
                continue
            fact_name = _collapse_text(
                item.get("supports_fact")
                or item.get("fact")
                or item.get("slot")
                or item.get("name")
            )
            quote = _collapse_text(
                item.get("quote_or_summary")
                or item.get("quote")
                or item.get("summary")
                or item.get("evidence")
            )
            value = item.get("value")
            if not fact_name or not quote:
                continue
            if value not in (None, "", [], {}):
                facts.setdefault(fact_name, value)
            evidence_id = f"evidence-{len(evidence) + 1}"
            evidence_item = {
                "id": evidence_id,
                "url": source["url"],
                "title": source["title"],
                "opened_text": opened_text,
                "quote": quote[:700],
                "quote_or_summary": quote[:700],
                "relevance": f"judged support for required fact: {fact_name}",
                "confidence": item.get("confidence")
                or decision.get("confidence")
                or "medium",
                "supports_fact": fact_name,
                "contradicts_fact": [],
                "extracted_value": value,
                "value": value,
                "anchor_matches": item.get("anchor_coverage")
                or item.get("anchor_matches")
                or [],
                "judge_reasoning": item.get("reasoning", ""),
                "source_text_type": "opened_page_text",
                "evidence_judge": "web_evidence_judge",
            }
            evidence.append(evidence_item)
            _append_unique_text(page_record.setdefault("supports_fact", []), fact_name)
            if quote and not page_record.get("quote"):
                page_record["quote"] = quote[:700]

        raw_contradictions = decision.get("contradictions") or []
        if isinstance(raw_contradictions, dict):
            raw_contradictions = [raw_contradictions]
        for item in raw_contradictions:
            if not isinstance(item, dict):
                continue
            fact_name = _collapse_text(
                item.get("supports_fact")
                or item.get("fact")
                or item.get("slot")
                or item.get("name")
            )
            quote = _collapse_text(
                item.get("quote_or_summary")
                or item.get("quote")
                or item.get("summary")
                or item.get("evidence")
            )
            value = item.get("value")
            if not fact_name or not quote:
                continue
            evidence_id = f"evidence-{len(evidence) + 1}"
            evidence_item = {
                "id": evidence_id,
                "url": source["url"],
                "title": source["title"],
                "opened_text": opened_text,
                "quote": quote[:700],
                "quote_or_summary": quote[:700],
                "relevance": f"judged contradiction for required fact: {fact_name}",
                "confidence": item.get("confidence")
                or decision.get("confidence")
                or "medium",
                "supports_fact": fact_name,
                "contradicts_fact": [fact_name],
                "extracted_value": value,
                "value": value,
                "anchor_matches": item.get("anchor_coverage")
                or item.get("anchor_matches")
                or [],
                "judge_reasoning": item.get("reasoning", ""),
                "source_text_type": "opened_page_text",
                "evidence_judge": "web_evidence_judge",
                "evidence_role": "contradiction",
            }
            evidence.append(evidence_item)
            _append_unique_text(page_record.setdefault("contradicts_fact", []), fact_name)
            if quote and not page_record.get("quote"):
                page_record["quote"] = quote[:700]

    def _append_heuristic_fact_evidence(
        self,
        *,
        page_text: str,
        question: str,
        required_facts: List[Dict[str, Any]],
        source: Dict[str, str],
        page_record: Dict[str, Any],
        facts: Dict[str, Any],
        evidence: List[Dict[str, Any]],
    ) -> None:
        opened_text = _truncate_for_judge(page_text, 1200)
        for item in _extract_required_fact_evidence(
            page_text,
            question,
            required_facts,
        ):
            fact_name = str(item["name"])
            facts.setdefault(fact_name, item["value"])
            quote = _collapse_text(item["quote_or_summary"])[:700]
            evidence_id = f"evidence-{len(evidence) + 1}"
            evidence_item = {
                "id": evidence_id,
                "url": source["url"],
                "title": source["title"],
                "opened_text": opened_text,
                "quote": quote,
                "quote_or_summary": quote,
                "relevance": f"supports required fact: {fact_name}",
                "confidence": 0.9,
                "supports_fact": fact_name,
                "contradicts_fact": [],
                "extracted_value": item["value"],
                "value": item["value"],
                "anchor_matches": item.get("anchor_matches", []),
                "source_text_type": "opened_page_text",
                "evidence_judge": "heuristic_fallback",
            }
            evidence.append(evidence_item)
            _append_unique_text(page_record.setdefault("supports_fact", []), fact_name)
            if quote and not page_record.get("quote"):
                page_record["quote"] = quote

    def _read_sources_parallel(
        self,
        sources: List[Dict[str, str]],
        question: str,
        failures: List[str],
    ) -> Dict[str, str]:
        if not sources:
            return {}

        def read_one(source: Dict[str, str]) -> tuple[str, str, List[str]]:
            local_failures: List[str] = []
            url = source.get("url", "")
            try:
                page_text = self._read_page(url, question, local_failures)
            except FirecrawlPaymentRequiredError:
                raise
            except Exception as exc:
                local_failures.append(f"read_page failed for {url}: {exc}")
                page_text = ""
            return url, page_text, local_failures

        results: Dict[str, str] = {}
        max_workers = max(1, min(3, len(sources)))
        with futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            submitted = {
                executor.submit(read_one, source): source
                for source in sources
            }
            for future in futures.as_completed(submitted, timeout=60):
                source = submitted[future]
                url = source.get("url", "")
                try:
                    read_url, page_text, local_failures = future.result(timeout=30)
                except TimeoutError:
                    failures.append(f"parallel read timed out for {url}")
                    continue
                except FirecrawlPaymentRequiredError as exc:
                    failures.append(f"read_page failed for {url}: {exc}")
                    raise
                except Exception as exc:
                    failures.append(f"parallel read failed for {url}: {exc}")
                    continue
                failures.extend(local_failures)
                results[read_url] = page_text
        return results

    def web_search_evidence(
        self,
        question: str,
        max_queries: int = 3,
        max_sources: int = 3,
        require_official: bool = False,
        max_hops: int = 2,
        known_facts: dict = None,
        original_question: str = "",
        active_subtask: str = "",
        upstream_evidence: list = None,
        local_clues: list = None,
        missing_facts: list = None,
        accepted_source_hint: object = None,
        target_facts: list = None,
    ) -> str:
        r"""Search, read, filter, and extract web evidence for a question.

        Args:
            question (str): The research question or verification need.
            max_queries (int): Maximum search queries to plan, capped at 5.
            max_sources (int): Maximum candidate sources to read and return.
            require_official (bool): Whether to prefer official/canonical sources.
            max_hops (int): Maximum internal search hops, capped at 3.
            known_facts (dict): Optional facts from previous steps (e.g., from
                SharedSampleMemory) to merge with extracted known_facts.
            original_question (str): Full user question when different from the
                active web subtask.
            active_subtask (str): Planner's current web subtask.
            upstream_evidence (list): Prior multimodal/document/reasoning
                evidence contracts or summaries.
            local_clues (list): Local visual/audio/document clues that should
                anchor the web search.
            missing_facts (list): Known missing slots from previous agents.
            accepted_source_hint: Optional source/domain/URL hint.
            target_facts (list): Optional proposed facts for the LLM extractor
                to validate and enrich with anchors.

        Returns:
            str: JSON containing required facts, candidates, opened-page
                evidence, missing facts, completion status, and failures.
        """
        max_queries = max(1, min(int(max_queries or 3), 5))
        max_sources = max(1, min(int(max_sources or 5), 8))
        max_hops = max(1, min(int(max_hops or 2), 3))
        failures: List[str] = []
        compact_local_clues = _compact_context_strings(
            local_clues,
            max_items=12,
            max_chars=300,
        )
        compact_upstream_evidence = _compact_context_items(
            upstream_evidence,
            max_items=12,
            max_chars=1600,
        )
        compact_missing_facts = _compact_context_strings(
            missing_facts,
            max_items=12,
            max_chars=220,
        )
        compact_source_hints = _compact_context_items(
            accepted_source_hint,
            max_items=5,
            max_chars=800,
        )
        known_facts = _merge_known_fact_values(known_facts or {}, {})
        if compact_local_clues:
            known_facts = _merge_known_fact_values(
                known_facts,
                {"local_clues": compact_local_clues},
            )
        if compact_missing_facts:
            known_facts = _merge_known_fact_values(
                known_facts,
                {"missing_facts": compact_missing_facts},
            )

        # Use merged extractor (single LLM call for facts + plan)
        if self.fact_plan_extractor is None:
            failures.append("fact_plan_extractor_unavailable")
            fact_plan_decision: Dict[str, Any] = {}
        else:
            try:
                raw_decision = self.fact_plan_extractor(
                    question=question,
                    known_facts=known_facts,
                    original_question=original_question or question,
                    active_subtask=active_subtask or question,
                    upstream_evidence=compact_upstream_evidence,
                    local_clues=compact_local_clues,
                    missing_facts=compact_missing_facts,
                    accepted_source_hint=compact_source_hints,
                    target_facts=target_facts,
                )
                if isinstance(raw_decision, str):
                    fact_plan_decision = _parse_fact_and_plan_decision(raw_decision)
                elif hasattr(raw_decision, "model_dump"):
                    fact_plan_decision = raw_decision.model_dump()
                elif isinstance(raw_decision, dict):
                    fact_plan_decision = raw_decision
                else:
                    failures.append(
                        "fact_plan_extractor returned unsupported result type: "
                        f"{type(raw_decision).__name__}"
                    )
                    fact_plan_decision = {}
            except Exception as exc:
                failures.append(f"fact_plan_extractor failed: {exc}")
                fact_plan_decision = {}

        # Process combined result
        known_facts = _merge_known_fact_values(
            known_facts,
            fact_plan_decision.get("known_facts")
            if isinstance(fact_plan_decision, dict)
            else {},
        )
        required_facts = _normalize_target_fact_items(
            fact_plan_decision.get("target_facts")
            if isinstance(fact_plan_decision, dict)
            else []
        )
        if not required_facts:
            required_facts = _normalize_target_fact_items(
                fact_plan_decision.get("required_facts")
                if isinstance(fact_plan_decision, dict)
                else []
            )
        global_extractor_anchors = _compact_context_strings(
            fact_plan_decision.get("anchors")
            if isinstance(fact_plan_decision, dict)
            else [],
            max_items=12,
            max_chars=180,
        )
        if not global_extractor_anchors:
            global_extractor_anchors = compact_local_clues[:12]
        for fact in required_facts:
            if not fact.get("anchors") and global_extractor_anchors:
                fact["anchors"] = global_extractor_anchors[:12]
        target_fact_names = [
            str(fact.get("name") or "")
            for fact in required_facts
            if fact.get("name")
        ]

        # Extract research plan from combined extractor response
        research_plan: List[Dict[str, Any]] = []
        if isinstance(fact_plan_decision, dict):
            raw_plan = fact_plan_decision.get("research_plan", [])
            if isinstance(raw_plan, list):
                research_plan = raw_plan

        if not target_fact_names or not any(fact.get("anchors") for fact in required_facts):
            if not failures:
                failures.append(
                    _collapse_text(
                        fact_plan_decision.get("reasoning")
                        if isinstance(fact_plan_decision, dict)
                        else ""
                    )
                    or "fact_plan_extractor returned empty target_facts"
                )
            if target_fact_names and not any(fact.get("anchors") for fact in required_facts):
                failures.append("fact_plan_extractor returned target_facts without anchors")
            payload = {
                "raw_observation": "",
                "missing_facts": ["target_fact_extraction_failed"],
                "evidence_status": "failed",
                "can_finalize": False,
                "failure_reason": "fact_plan_extractor failed to produce valid target facts",
            }
            return json.dumps(payload, ensure_ascii=False, indent=2)

        evidence: List[Dict[str, Any]] = []
        opened_sources: List[Dict[str, Any]] = []
        passed_pages: List[Dict[str, str]] = []

        def supported_fact_names() -> set[str]:
            return {
                _collapse_text(
                    item.get("supports_fact")
                    or item.get("fact")
                    or item.get("slot")
                    or item.get("name")
                )
                for item in evidence
                if _collapse_text(
                    item.get("supports_fact")
                    or item.get("fact")
                    or item.get("slot")
                    or item.get("name")
                )
                and not item.get("contradicts_fact")
                and item.get("evidence_role") != "contradiction"
            }

        def found_facts() -> Dict[str, Any]:
            supported = supported_fact_names()
            if target_fact_names:
                return {
                    key: value
                    for key, value in facts.items()
                    if key in supported and key in target_fact_names
                }
            return {}

        def missing_fact_names() -> List[str]:
            supported = supported_fact_names()
            if not target_fact_names:
                return ["target_facts"]
            return [
                name
                for name in target_fact_names
                if name not in facts or name not in supported
            ]

        def compact_search_context(
            *,
            missing: Optional[List[str]] = None,
            conflicts: Optional[List[Dict[str, Any]]] = None,
        ) -> Dict[str, Any]:
            compact_conflicts = (conflicts or [])[:3]
            return {
                "target_facts": target_fact_names,
                "known_facts": known_facts,
                "original_question": original_question or question,
                "active_subtask": active_subtask or question,
                "upstream_evidence": compact_upstream_evidence,
                "local_clues": compact_local_clues,
                "found_facts": found_facts(),
                "missing_facts": missing if missing is not None else missing_fact_names(),
                "source_clues": source_clues[-12:],
                "previous_queries": all_queries[-12:],
                "failed_or_passed_pages": passed_pages[-8:],
                "conflicts": compact_conflicts,
                "contradictions": compact_conflicts,
            }

        def supporting_sources() -> List[Dict[str, str]]:
            sources_by_key: Dict[tuple[str, str], Dict[str, str]] = {}
            for item in evidence:
                fact_name = _collapse_text(
                    item.get("supports_fact")
                    or item.get("fact")
                    or item.get("slot")
                    or item.get("name")
                )
                if target_fact_names and fact_name not in target_fact_names:
                    continue
                url = _collapse_text(item.get("url"))
                quote = _collapse_text(
                    item.get("quote_or_summary")
                    or item.get("quote")
                    or item.get("summary")
                )
                if not url or not quote:
                    continue
                key = (url, fact_name)
                sources_by_key.setdefault(
                    key,
                    {
                        "url": url,
                        "title": _collapse_text(item.get("title")),
                        "quote": quote[:700],
                        "supports_fact": fact_name,
                    },
                )
            return list(sources_by_key.values())[: max_sources * 2]

        current_search_stage = _infer_search_stage(
            hop=1,
            source_clues=[],
            conflicts=[],
            required_facts=required_facts,
        )
        facts: Dict[str, Any] = {}
        source_clues: List[str] = list(compact_local_clues)
        for hint in compact_source_hints:
            if isinstance(hint, str):
                _append_unique_text(source_clues, hint)
            else:
                try:
                    _append_unique_text(
                        source_clues,
                        json.dumps(hint, ensure_ascii=False, default=_json_default),
                    )
                except Exception:
                    _append_unique_text(source_clues, str(hint))
        inspected_urls: List[str] = []
        inspected_url_set: set[str] = set()
        seen_queries: set[str] = set()
        all_queries: List[str] = []
        candidates: List[Dict[str, str]] = []

        def normalize_placeholder_key(raw: Any) -> str:
            key = _collapse_text(raw).lower()
            key = re.sub(r"[^a-z0-9]+", "_", key)
            return re.sub(r"_+", "_", key).strip("_")

        def substitutable_fact_items() -> List[tuple[str, str]]:
            items: List[tuple[str, str]] = []
            for source in (facts, known_facts):
                if not isinstance(source, dict):
                    continue
                for fact_name, fact_value in source.items():
                    if fact_value in (None, "", [], {}):
                        continue
                    if isinstance(fact_value, (dict, list, tuple, set)):
                        continue
                    value_text = _collapse_text(fact_value)
                    if value_text:
                        items.append((str(fact_name), value_text))
            return items

        def resolve_query_placeholder(placeholder: str) -> Optional[str]:
            placeholder_key = normalize_placeholder_key(placeholder)
            if not placeholder_key:
                return None

            fact_items = substitutable_fact_items()
            for fact_name, fact_value in fact_items:
                if normalize_placeholder_key(fact_name) == placeholder_key:
                    return fact_value

            suffix_values: List[str] = []
            suffix = f"_{placeholder_key}"
            for fact_name, fact_value in fact_items:
                fact_key = normalize_placeholder_key(fact_name)
                if fact_key.endswith(suffix):
                    suffix_values.append(fact_value)

            unique_values = list(dict.fromkeys(suffix_values))
            if len(unique_values) == 1:
                return unique_values[0]
            return None

        def substitute_query_placeholders(query_text: str) -> str:
            substitutions: Dict[str, str] = {}
            unresolved: List[str] = []

            def replace(match: re.Match[str]) -> str:
                raw_placeholder = match.group(1) or match.group(2) or ""
                placeholder_text = match.group(0)
                value = resolve_query_placeholder(raw_placeholder)
                if value is None:
                    unresolved.append(placeholder_text)
                    return placeholder_text
                substitutions[placeholder_text] = value
                return value

            substituted = re.sub(r"<([^<>]+)>|\[([^\[\]]+)\]", replace, query_text)
            for placeholder_text, value in substitutions.items():
                print(f"    Query placeholder {placeholder_text} -> {value}")
            for placeholder_text in dict.fromkeys(unresolved):
                print(f"    Unresolved query placeholder: {placeholder_text}")
            return substituted

        queries = self._plan_queries(
            question=question,
            known_facts=known_facts,
            required_facts=required_facts,
            max_queries=max_queries,
            failures=failures,
            missing_facts=[
                str(fact.get("name", ""))
                for fact in required_facts
                if fact.get("name")
            ],
            hop=1,
            search_stage=current_search_stage,
            research_state=compact_search_context(),
        )

        # 2x2 execution: iterate through steps and hops
        # 2 queries per step, 2 hops per step
        MAX_QUERIES_PER_STEP = 2
        MAX_HOPS_PER_STEP = 2
        evidence: List[Dict[str, Any]] = []
        step_completed: Dict[int, List[str]] = {}

        if self.fact_plan_extractor is not None:
            # Use 2x2 step-by-step execution with replanning support
            print(f"[WebSearchAgent] Using 2x2 execution with {len(research_plan)} steps")
            print(f"[WebResearchPlanExtractor] Generated {len(research_plan)}-step plan:")
            for i, step in enumerate(research_plan):
                print(f"  Step {i+1}: {step.get('step_goal')} (prerequisite: {step.get('prerequisite')})")
            step_idx = 0
            replan_count = 0
            max_replan_attempts = 3

            def step_target_set(step: Dict[str, Any]) -> set[str]:
                return {
                    _collapse_text(name)
                    for name in (step.get("target_fact_names") or [])
                    if _collapse_text(name)
                }

            def step_plan_key(step: Dict[str, Any]) -> tuple[str, tuple[str, ...]]:
                return (
                    _collapse_text(step.get("step_goal")).lower(),
                    tuple(sorted(step_target_set(step))),
                )

            def remaining_plan_status(
                start_index: int,
                missing_names: List[str],
            ) -> Dict[str, bool]:
                missing_set = {
                    _collapse_text(name)
                    for name in missing_names
                    if _collapse_text(name)
                }
                if not missing_set:
                    return {"can_complete": True, "can_progress": True}

                completed_goals = {
                    _collapse_text(research_plan[index].get("step_goal")).lower()
                    for index, found in step_completed.items()
                    if found and 0 <= index < len(research_plan)
                }
                covered: set[str] = set()
                executable_steps = 0
                for future_step in research_plan[start_index:]:
                    prerequisite_text = _collapse_text(
                        future_step.get("prerequisite")
                    ).lower()
                    if prerequisite_text and prerequisite_text not in completed_goals:
                        continue

                    executable_steps += 1
                    targets = step_target_set(future_step)
                    if targets:
                        covered |= targets & missing_set
                        completed_goals.add(
                            _collapse_text(future_step.get("step_goal")).lower()
                        )
                    if missing_set <= covered:
                        return {"can_complete": True, "can_progress": True}

                if executable_steps == 0:
                    return {"can_complete": False, "can_progress": False}
                return {"can_complete": False, "can_progress": True}

            def step_required_fact_items(step_targets: List[str]) -> List[Dict[str, Any]]:
                target_set = {_collapse_text(name) for name in step_targets}
                return [
                    fact
                    for fact in required_facts
                    if _collapse_text(fact.get("name")) in target_set
                ]

            def known_facts_for_step(
                step_required_facts: List[Dict[str, Any]],
            ) -> Dict[str, Any]:
                merged = _merge_known_fact_values(known_facts, facts)
                target_text = _collapse_text(
                    " ".join(
                        " ".join(
                            [
                                str(fact.get("name") or ""),
                                str(fact.get("description") or ""),
                                str(fact.get("evidence_requirement") or ""),
                                " ".join(str(anchor) for anchor in fact.get("anchors") or []),
                            ]
                        )
                        for fact in step_required_facts
                    )
                ).lower()
                target_tokens = {
                    token
                    for token in re.findall(r"[a-z0-9]+", target_text)
                    if token not in STOPWORDS
                }
                filtered: Dict[str, Any] = {}
                for fact_name, fact_value in merged.items():
                    rendered = _format_known_fact_for_query(str(fact_name), fact_value)
                    if not rendered:
                        continue
                    name_tokens = {
                        token
                        for token in re.findall(
                            r"[a-z0-9]+",
                            normalize_placeholder_key(fact_name),
                        )
                        if token not in STOPWORDS
                    }
                    rendered_lower = rendered.lower()
                    if (
                        name_tokens & target_tokens
                        or rendered_lower in target_text
                        or any(token in rendered_lower for token in target_tokens)
                    ):
                        filtered[str(fact_name)] = fact_value
                return filtered

            def deterministic_hop_query_candidates(
                *,
                step_goal: str,
                step_required_facts: List[Dict[str, Any]],
                search_stage: str,
            ) -> List[str]:
                known_for_query = known_facts_for_step(step_required_facts)
                candidates = _stage_specific_search_queries(
                    question=step_goal,
                    known_facts=known_for_query,
                    required_facts=step_required_facts,
                    source_clues=source_clues[-12:],
                    search_stage=search_stage,
                )
                anchors = [
                    _collapse_text(anchor)
                    for fact in step_required_facts
                    for anchor in (fact.get("anchors") or [])
                    if _collapse_text(anchor)
                ]
                cues = _required_fact_query_cues(step_required_facts)
                known_values = [
                    rendered
                    for name, value in known_for_query.items()
                    for rendered in [_format_known_fact_for_query(str(name), value)]
                    if rendered
                ]
                extra_parts = (
                    [*known_values[:2], *anchors[:2], *cues[:2], "official source"],
                    [*anchors[:2], *cues[:2], "evidence"],
                    [step_goal, "official source"],
                )
                for parts in extra_parts:
                    query = _build_compact_query(parts)
                    if query:
                        candidates.append(query)
                return candidates

            def normalize_hop_queries(
                raw_queries: List[str],
                *,
                exclude_seen: bool,
            ) -> List[str]:
                normalized: List[str] = []
                local_seen: set[str] = set()

                def too_generic_for_later_hop(query_text: str) -> bool:
                    tokens = [
                        token
                        for token in re.findall(r"[a-z0-9]+", query_text.lower())
                        if token not in STOPWORDS
                    ]
                    if len(tokens) < 2 and not re.search(r"\d", query_text):
                        return True
                    generic_tokens = {"source", "evidence", "official", "page", "data"}
                    return bool(tokens) and all(token in generic_tokens for token in tokens)

                for raw_query in raw_queries:
                    query_text = substitute_query_placeholders(_collapse_text(raw_query))
                    if not query_text:
                        continue
                    if exclude_seen and too_generic_for_later_hop(query_text):
                        continue
                    key = query_text.lower()
                    if key in local_seen:
                        continue
                    if exclude_seen and key in seen_queries:
                        continue
                    local_seen.add(key)
                    normalized.append(query_text)
                    if len(normalized) >= MAX_QUERIES_PER_STEP:
                        break
                return normalized

            def build_hop_queries(
                *,
                hop_idx: int,
                step_goal: str,
                step_queries: List[str],
                step_targets: List[str],
                step_found: List[str],
            ) -> List[str]:
                if hop_idx <= 1:
                    return normalize_hop_queries(step_queries, exclude_seen=False)

                step_required_facts = step_required_fact_items(step_targets)
                hop_missing = [
                    target
                    for target in step_targets
                    if target not in step_found
                ] or list(step_targets)
                search_stage = _infer_search_stage(
                    hop=hop_idx,
                    source_clues=source_clues,
                    conflicts=[],
                    required_facts=step_required_facts,
                )
                dynamic_queries = self._plan_queries(
                    question=step_goal,
                    known_facts=known_facts_for_step(step_required_facts),
                    required_facts=step_required_facts,
                    max_queries=MAX_QUERIES_PER_STEP,
                    failures=failures,
                    missing_facts=hop_missing,
                    source_clues=source_clues[-12:],
                    inspected_urls=inspected_urls[-12:],
                    previous_queries=all_queries[-12:],
                    hop=hop_idx,
                    search_stage=search_stage,
                    research_state=compact_search_context(missing=hop_missing),
                    previous_subplan_result=previous_subplan_result,
                )
                dynamic_queries.extend(
                    deterministic_hop_query_candidates(
                        step_goal=step_goal,
                        step_required_facts=step_required_facts,
                        search_stage=search_stage,
                    )
                )
                return normalize_hop_queries(dynamic_queries, exclude_seen=True)

            seen_plan_keys = {step_plan_key(step) for step in research_plan}
            previous_subplan_result: Optional[Dict[str, Any]] = None
            while step_idx < len(research_plan):
                step = research_plan[step_idx]
                step_goal = step.get("step_goal", "")
                step_queries = list(step.get("search_terms", []))[:MAX_QUERIES_PER_STEP]
                step_targets = step.get("target_fact_names", [])
                prerequisite = step.get("prerequisite")

                # Prerequisite check
                if prerequisite:
                    prev_idx = _find_step_index_by_goal(prerequisite, research_plan)
                    prev_completed = step_completed.get(prev_idx)
                    if prev_idx is None or prev_idx >= step_idx or not prev_completed:
                        print(f"[Step {step_idx+1}] Skipped: prerequisite '{prerequisite}' not met")
                        step_idx += 1
                        continue

                print(f"[Step {step_idx+1}] Goal: {step_goal}")
                step_found: List[str] = []

                for hop_idx in range(1, MAX_HOPS_PER_STEP + 1):
                    hop_queries = build_hop_queries(
                        hop_idx=hop_idx,
                        step_goal=step_goal,
                        step_queries=step_queries,
                        step_targets=step_targets,
                        step_found=step_found,
                    )
                    print(f"  [Hop {hop_idx}] queries: {hop_queries}")
                    if not hop_queries:
                        print(
                            f"  [Hop {hop_idx}] No new queries generated "
                            "after duplicate filtering"
                        )
                        break

                    for query in hop_queries:
                        query_text = _collapse_text(query)
                        if not query_text:
                            continue
                        if query_text.lower() in seen_queries:
                            print(f"    Skip duplicate query: {query_text}")
                            continue
                        seen_queries.add(query_text.lower())
                        all_queries.append(query_text)

                        print(f"    Brave search: {query_text}")

                        # Brave search
                        brave_results: List[Dict[str, Any]] = []
                        try:
                            raw_results = self._search_brave(query_text, max_sources)
                            for raw in raw_results or []:
                                normalized_url = _normalize_url(raw.get("url", ""))
                                if not normalized_url:
                                    continue
                                brave_results.append({
                                    "title": _collapse_text(raw.get("title")),
                                    "url": normalized_url,
                                    "snippet": _collapse_text(raw.get("snippet")),
                                    "query": query_text,
                                    "queries": [query_text],
                                    "source_discovery": "brave_web_search",
                                })
                        except Exception as exc:
                            failure = f"Brave search failed for query '{query_text}': {exc}"
                            failures.append(failure)
                            print(f"    Brave search failed: {_collapse_text(str(exc))[:240]}")

                        if not brave_results:
                            failures.append(f"Brave search returned no candidates for query '{query_text}'")
                            print("    Brave search returned no candidates")
                            continue

                        print(f"    Brave returned {len(brave_results)} candidate(s)")
                        candidates.extend(brave_results)

                        # Rank and select sources
                        hop_sources = _rank_candidate_sources(
                            brave_results,
                            question=step_goal,
                            required_facts=[f for f in required_facts if f.get("name") in step_targets],
                            max_sources=max_sources,
                            require_official=require_official,
                        )
                        sources_to_read = _select_sources_to_open(
                            hop_sources,
                            inspected_url_set=inspected_url_set,
                            max_sources=max_sources,
                        )
                        for source in sources_to_read:
                            source_url = _collapse_text(source.get("url", ""))
                            if source_url:
                                inspected_url_set.add(source_url)
                                _append_unique_text(inspected_urls, source_url)
                        if sources_to_read:
                            preview_urls = ", ".join(
                                _collapse_text(source.get("url", ""))[:160]
                                for source in sources_to_read[:3]
                                if _collapse_text(source.get("url", ""))
                            )
                            print(
                                f"    Opening {len(sources_to_read)}/{len(hop_sources)} "
                                f"ranked source(s): {preview_urls}"
                            )
                        else:
                            print(
                                f"    Opening 0/{len(hop_sources)} ranked source(s) "
                                "(all already inspected or unavailable)"
                            )

                        # Firecrawl read
                        page_text_by_url = self._read_sources_parallel(
                            sources_to_read,
                            step_goal,
                            failures,
                        )
                        if sources_to_read:
                            readable_count = sum(
                                1
                                for source in sources_to_read
                                if page_text_by_url.get(source.get("url", ""))
                            )
                            print(
                                f"    Read {readable_count}/{len(sources_to_read)} "
                                "source page(s) with usable text"
                            )

                        # Extract facts from each page
                        for source in sources_to_read:
                            url = source.get("url", "")
                            page_text = page_text_by_url.get(url, "")
                            if not page_text:
                                print(f"    No usable page text: {_collapse_text(url)[:160]}")
                                continue
                            for clue in _extract_source_clues_from_source(source, page_text):
                                _append_unique_text(source_clues, clue)

                            # Use evidence_judge to extract facts
                            step_required_facts = [f for f in required_facts if f.get("name") in step_targets]
                            if step_required_facts and self.evidence_judge is not None:
                                before_supported = supported_fact_names()
                                before_evidence_count = len(evidence)
                                page_record = {
                                    "url": source.get("url", ""),
                                    "title": source.get("title", ""),
                                    "query": source.get("query", query_text),
                                }
                                decision, judge_failed = self._judge_page_evidence(
                                    question=step_goal,
                                    known_facts=facts,
                                    required_facts=step_required_facts,
                                    source=source,
                                    page_text=page_text,
                                    failures=failures,
                                    research_state={
                                        "target_facts": step_targets,
                                        "known_facts": facts,
                                    },
                                )
                                if judge_failed:
                                    print(f"    Evidence judge failed: {_collapse_text(url)[:160]}")
                                raw_decision_evidence = decision.get("evidence")
                                if (
                                    len(step_targets) == 1
                                    and isinstance(raw_decision_evidence, list)
                                ):
                                    for item in raw_decision_evidence:
                                        if not isinstance(item, dict):
                                            continue
                                        if not _collapse_text(
                                            item.get("supports_fact")
                                            or item.get("fact")
                                            or item.get("slot")
                                            or item.get("name")
                                        ):
                                            item["supports_fact"] = step_targets[0]
                                self._append_judged_evidence(
                                    decision=decision,
                                    source=source,
                                    page_text=page_text,
                                    page_record=page_record,
                                    facts=facts,
                                    evidence=evidence,
                                )
                                if (
                                    page_record.get("supports_fact")
                                    or page_record.get("contradicts_fact")
                                    or page_record.get("quote")
                                ):
                                    opened_sources.append(page_record)
                                after_supported = supported_fact_names()
                                for fact_name in step_targets:
                                    if (
                                        fact_name in after_supported
                                        and fact_name not in before_supported
                                        and fact_name not in step_found
                                    ):
                                        step_found.append(fact_name)
                                        print(
                                            f"  [Hop {hop_idx}] Found: "
                                            f"{fact_name} = {facts.get(fact_name)}"
                                        )
                                if not any(
                                    fact_name in after_supported and fact_name not in before_supported
                                    for fact_name in step_targets
                                ):
                                    pass_reason = _collapse_text(
                                        decision.get("pass_reason")
                                        or decision.get("rejection_reason")
                                        or decision.get("reasoning")
                                        or ""
                                    )
                                    evidence_delta = len(evidence) - before_evidence_count
                                    if pass_reason:
                                        print(
                                            "    Evidence judge produced no new target fact "
                                            f"(evidence_delta={evidence_delta}): {pass_reason[:240]}"
                                        )
                                    else:
                                        print(
                                            "    Evidence judge produced no new target fact "
                                            f"(evidence_delta={evidence_delta})"
                                        )
                                    passed_pages.append(
                                        {
                                            "url": url,
                                            "title": _collapse_text(source.get("title", "")),
                                            "reason": pass_reason[:300],
                                        }
                                    )

                        if all(target in step_found for target in step_targets):
                            break

                    # Check if all step_targets found, break hop loop
                    if all(target in step_found for target in step_targets):
                        print(f"  [Hop {hop_idx}] All targets found for step {step_idx+1}, breaking")
                        break

                step_completed[step_idx] = step_found

                # Write current step's web_query_result to SharedSampleMemory
                from owl.utils.enhanced_chat_agent import EvidenceContract
                web_query_result = {
                    "evidence_status": "final" if all(t in step_found for t in step_targets) else "partial",
                    "raw_observation": json.dumps(facts, ensure_ascii=False),
                    "missing_facts": [name for name in step_targets if name not in step_found],
                    "can_finalize": all(t in step_found for t in step_targets),
                    "failure_reason": "" if all(t in step_found for t in step_targets) else "step targets not fully found",
                }
                if self.shared_sample_memory is not None:
                    self.shared_sample_memory.add_web_query_contract(
                        EvidenceContract(
                            agent_role=f"web_query_{step_idx}",
                            **web_query_result,
                        )
                    )

                # Check if we need replanning after this step
                current_missing = missing_fact_names()
                replanned = False
                if not current_missing:
                    print(f"[Step {step_idx+1}] All target facts found, stopping web plan")
                    break
                plan_status = remaining_plan_status(step_idx + 1, current_missing)
                if plan_status["can_complete"]:
                    print(
                        f"[Replan] Skipped after step {step_idx+1}: "
                        "remaining executable planned steps can complete missing facts"
                    )
                elif plan_status["can_progress"]:
                    print(
                        f"[Replan] Deferred after step {step_idx+1}: "
                        "remaining executable planned steps can still reduce missing facts"
                    )
                    step_idx += 1
                    continue
                elif self.fact_plan_extractor is not None and replan_count < max_replan_attempts:
                    print(f"[Replan] After step {step_idx+1}, missing facts: {current_missing}")
                    try:
                        # Get historical web_query_contracts from SharedSampleMemory
                        web_query_contracts = []
                        if self.shared_sample_memory is not None:
                            web_query_contracts = self.shared_sample_memory.get_web_query_contracts()
                        # Merge historical facts into known_facts
                        historical_facts = {}
                        for contract in web_query_contracts:
                            if contract.raw_observation:
                                try:
                                    historical_facts.update(json.loads(contract.raw_observation))
                                except (json.JSONDecodeError, TypeError):
                                    pass
                        replan_result = self.fact_plan_extractor(
                            question=question,
                            known_facts={**facts, **historical_facts},
                            original_question=original_question,
                            active_subtask=active_subtask,
                            upstream_evidence=upstream_evidence,
                            local_clues=source_clues[-12:] if source_clues else [],
                            missing_facts=current_missing,
                            accepted_source_hint=compact_source_hints[-3:] if compact_source_hints else [],
                            target_facts=required_facts,
                        )
                        if isinstance(replan_result, dict):
                            new_plan = replan_result.get("research_plan", [])
                            if new_plan:
                                print(f"[Replan] Got {len(new_plan)}-step replanned strategy, merging...")
                                for new_step in new_plan:
                                    new_targets = new_step.get("target_fact_names", [])
                                    new_key = step_plan_key(new_step)
                                    if new_key in seen_plan_keys:
                                        continue
                                    if any(t in current_missing for t in new_targets):
                                        research_plan.append(new_step)
                                        seen_plan_keys.add(new_key)
                                        print(f"[Replan] Added step: {new_step.get('step_goal')}")
                                        replanned = True
                                if replanned:
                                    replan_count += 1
                                    print(f"[Replan] Replan count: {replan_count}/{max_replan_attempts}")
                    except Exception as replan_exc:
                        failures.append(f"replan failed: {replan_exc}")
                        print(f"[Replan] Replan failed: {replan_exc}")

                # If we replanned, continue to next iteration
                # New steps are appended at the end and will be processed in order
                step_idx += 1
                if replanned:
                    continue

            # All steps processed, build final result from source-backed facts.
            final_found = found_facts()
            verified_lines = []
            for key, value in final_found.items():
                if value in (None, "", [], {}):
                    continue
                try:
                    value_text = json.dumps(value, ensure_ascii=False, default=_json_default)
                except Exception:
                    value_text = str(value)
                verified_lines.append(f"{key}: {value_text}")
            raw_observation = "\n".join(verified_lines)

            # Compute final values from current state
            final_missing = missing_fact_names()
            if not final_missing and final_found:
                final_evidence_status = "final"
            elif final_found:
                final_evidence_status = "partial"
            else:
                final_evidence_status = "failed"
            final_can_finalize = bool(final_evidence_status == "final")
            if final_evidence_status == "final":
                failure_reason_text = ""
            else:
                failure_parts = [
                    _collapse_text(item)
                    for item in failures
                    if _collapse_text(item)
                ]
                if final_missing:
                    failure_parts.append(
                        "missing facts: " + ", ".join(final_missing)
                    )
                failure_reason_text = "; ".join(dict.fromkeys(failure_parts))[:1000]

            payload = {
                "raw_observation": raw_observation,
                "missing_facts": final_missing,
                "evidence_status": final_evidence_status,
                "can_finalize": final_can_finalize,
                "failure_reason": failure_reason_text,
            }
            return json.dumps(payload, ensure_ascii=False, indent=2)

        # If no fact_plan_extractor, fail immediately
        failures.append("fact_plan_extractor_unavailable")
        payload = {
            "raw_observation": "",
            "missing_facts": ["fact_plan_extractor_unavailable"],
            "evidence_status": "failed",
            "can_finalize": False,
            "failure_reason": "fact_plan_extractor is required but not provided",
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def get_tools(self) -> List[FunctionTool]:
        return [FunctionTool(self.web_search_evidence)]
