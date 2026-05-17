from __future__ import annotations

import asyncio
import json
import os
import logging
import re
import textwrap
import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Set,
    Type,
    Union,
)

from openai import (
    AsyncStream,
    Stream,
)
from pydantic import BaseModel, ValidationError

from camel.agents._types import ModelResponse, ToolCallRequest
from camel.agents._utils import (
    convert_to_function_tool,
    convert_to_schema,
    get_info_dict,
    handle_logprobs,
    safe_model_dump,
)
from camel.agents.base import BaseAgent
from camel.memories import (
    AgentMemory,
    ChatHistoryMemory,
    MemoryRecord,
    ScoreBasedContextCreator,
)
from camel.messages import BaseMessage, FunctionCallingMessage, OpenAIMessage
from camel.models import (
    BaseModelBackend,
    ModelFactory,
    ModelManager,
    ModelProcessingError,
)
from camel.prompts import TextPrompt
from camel.responses import ChatAgentResponse
from camel.toolkits import FunctionTool
from camel.types import (
    ChatCompletion,
    ChatCompletionChunk,
    ModelPlatformType,
    ModelType,
    OpenAIBackendRole,
    RoleType,
)
from camel.types.agents import ToolCallingRecord
from camel.utils import (
    get_model_encoding,
    func_string_to_callable,
    get_pydantic_object_schema,
    json_to_function_code,
)
from camel.agents.chat_agent import (
    MAX_STRUCTURED_OUTPUT_HINTS,
    _ensure_output_messages,
    ChatAgent,
)
from retry import retry
import openai

from .skills import SkillManager, SkillRoutingAgent
from .evidence_memory import EvidenceMemory
from .native_multimodal import (
    NativeMultimodalConfig,
    analyze_local_media_for_task,
    has_reusable_native_evidence,
)
from .tool_cache import ToolCache

if TYPE_CHECKING:
    from camel.terminators import ResponseTerminator


logger = logging.getLogger(__name__)


_PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "all_proxy",
    "ALL_PROXY",
)
_proxy_env_stack: List[Dict[str, Optional[str]]] = []
MAX_SHARED_EVIDENCE_ITEMS = 10
MAX_SHARED_SCRATCHPAD_ITEMS = 8
MAX_SHARED_CONTEXT_ITEMS = 6
MAX_SHARED_CONTEXT_CHARS = 4000
MAX_CACHE_RESULT_CHARS = 16000
MAX_BLACKBOARD_LIST_ITEMS = 6
SEARCH_STAGNATION_LIMIT = 3
SEARCH_BUDGET_TOTAL = int(os.environ.get("OWL_WEB_SEARCH_BUDGET", "3"))
MAX_REPEATED_TOOL_CALLS = 3
MAX_TOOL_ROUTE_LOW_YIELD_CALLS = 3
MAX_TOOL_MEMORY_RESULT_CHARS = 2200
MAX_TOOL_MEMORY_SEARCH_ITEMS = 5
CACHEABLE_TOOL_KEYWORDS = (
    "search",
    "fetch",
    "extract",
    "browse",
    "ask_question_about_",
    "convert_to_markdown",
    "image_visual_evidence",
    "qwen_native_multimodal_preflight",
    "qwen_omni_",
    "execute_code",
)
NOISY_TOOL_RESULT_PREFIXES = (
    "duplicate tool call skipped",
    "{'error':",
    '{"error":',
    "error:",
)
SEARCH_TOOL_NAMES = {
    "web_search_evidence",
    "search_web_pages",
    "search_and_fetch_pages",
    "search_web_text",
    "search_web_pages_strict",
    "search_official_pages",
    "resolve_official_domain",
}
SEARCH_BUDGET_TOOL_NAMES = {
    "web_search_evidence",
    "search_web_pages",
    "search_and_fetch_pages",
    "search_web_text",
    "search_web_pages_strict",
    "search_official_pages",
    "search_wiki",
    "search_wiki_revisions",
    "search_archived_webpage",
    "resolve_official_domain",
}
BROAD_SEARCH_TOOL_NAMES = {
    "web_search_evidence",
    "search_web_pages",
    "search_and_fetch_pages",
    "search_web_text",
}
WEB_REUSABLE_TOOL_NAMES = {
    "web_search_evidence",
    "search_and_fetch_pages",
    "fetch_url_text",
    "fetch",
    "browse_url",
    "search_web_pages",
    "search_web_pages_strict",
    "search_official_pages",
    "resolve_official_domain",
    "readArticle",
    "search",
    "search_wiki",
    "search_wiki_revisions",
    "search_archived_webpage",
}
LOCAL_MEDIA_TOOL_NAMES = {
    "ask_question_about_audio",
    "ask_question_about_image",
    "ask_question_about_video",
    "qwen_omni_audio_evidence",
    "qwen_omni_image_evidence",
    "qwen_omni_video_evidence",
    "image_visual_evidence",
    "qwen_native_multimodal_preflight",
    "create_video_evidence_pack",
    "extract_video_frames",
    "extract_dense_video_frames",
    "extract_video_frame_at",
    "create_video_contact_sheet",
    "create_image_contact_sheet",
    "extract_audio_segment",
    "extract_video_clip",
}
LOW_SIGNAL_SEARCH_MARKERS = (
    "no search results",
    "duplicate tool call skipped",
    "connection error",
    "fetch error",
    "error payload",
    "traceback",
    "search strategy halted",
)
LOW_SIGNAL_WEB_EVIDENCE_MARKERS = (
    "could not fetch text",
    "no reliable web evidence",
    "no search results",
    "search strategy halted",
    "captcha",
    "access denied",
    "anti-bot",
    "returned an error payload",
    "error executing tool",
    "traceback",
    "timeout",
    "connecttimeout",
    "connection error",
    "connection refused",
    "all connection attempts failed",
    "429",
    "403",
    "404",
    "insufficient_quota",
    "limit_burst_rate",
)
LOW_YIELD_TOOL_RESULT_MARKERS = (
    "not visible",
    "not audible",
    "not found",
    "no result",
    "no results",
    "no relevant",
    "nothing relevant",
    "cannot determine",
    "can't determine",
    "unable to determine",
    "unable to identify",
    "failed\": true",
    "failed': true",
    "success=false",
    "timeout",
    "connecterror",
    "connection error",
    "connection refused",
    "all connection attempts failed",
    "apiconnectionerror",
    "invalid_request_error",
    "badrequesterror",
    "string value length exceeds the maximum allowed",
    "limit_burst_rate",
    "insufficient_quota",
    "error executing",
    "tool-use stagnation detected",
)
FAILED_TOOL_RESULT_MARKERS = (
    "returned an error payload",
    "toolerror:",
    "error executing tool",
    "traceback",
    "no such file or directory",
    "missing dependency",
    "failed due to missing",
    "search strategy halted",
    "mcp error",
    "eai_again",
    "ssleoferror",
    "429",
    "invalid_request_error",
    "badrequesterror",
    "string value length exceeds the maximum allowed",
    "connection refused",
    "all connection attempts failed",
    "apiconnectionerror",
    "limit_burst_rate",
    "insufficient_quota",
)
HARD_FAILED_TOOL_RESULT_MARKERS = (
    "invalid_request_error",
    "badrequesterror",
    "string value length exceeds the maximum allowed",
    "connection refused",
    "all connection attempts failed",
    "apiconnectionerror",
    "limit_burst_rate",
    "insufficient_quota",
)
FALSE_DOMAIN_CANDIDATES = {
    "f.read",
    "line.strip",
    "math.asin",
    "math.sqrt",
    "os.path",
    "path.exists",
    "re.findall",
    "re.search",
    "text.lower",
}
MEMORY_RESULT_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*"
    r"\s+\d{1,2},?\s+\d{4})\b",
    re.IGNORECASE,
)
MEMORY_RESULT_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
MEMORY_RESULT_PATH_RE = re.compile(r"(?:/home/|tmp/)\S+")
ROUTING_LOW_VALUE_TOKENS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "into",
    "using",
    "used",
    "what",
    "which",
    "when",
    "where",
    "who",
    "whom",
    "whose",
    "your",
    "task",
    "tasks",
    "subtask",
    "subtasks",
    "question",
    "questions",
    "provided",
    "details",
    "detail",
    "information",
    "current",
    "given",
    "return",
    "answer",
    "final",
    "exact",
    "about",
    "there",
    "their",
    "them",
    "they",
    "into",
    "also",
    "have",
    "has",
    "had",
    "been",
    "being",
    "were",
    "was",
    "are",
    "any",
    "only",
    "more",
    "most",
    "some",
    "than",
    "then",
    "after",
    "before",
    "over",
    "under",
    "between",
    "just",
}
DEFAULT_MCP_TOP_K_MIN = 4
DEFAULT_MCP_TOP_K_MAX = 8


@dataclass
class CachedToolResult:
    tool_name: str
    args_json: str
    result: Any
    summary: str
    hits: int = 0


@dataclass
class ToolEvidenceSummary:
    tool_name: str
    query: str
    result_type: str  # "media_path", "text_evidence", "search_results", "computed_value"
    key_findings: str
    timestamp: float = 0.0


@dataclass
class EvidenceContract:
    agent_role: str
    raw_observation: str = ""
    evidence_status: str = "partial"
    missing_facts: List[str] = field(default_factory=list)
    can_finalize: bool = False
    failure_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_role": self.agent_role,
            "raw_observation": self.raw_observation,
            "evidence_status": self.evidence_status,
            "missing_facts": list(self.missing_facts),
            "can_finalize": self.can_finalize,
            "failure_reason": self.failure_reason,
        }


@dataclass
class SearchBudgetState:
    total_budget: int = SEARCH_BUDGET_TOTAL
    used: int = 0
    search_history: List[Dict[str, Any]] = field(default_factory=list)
    locked_queries: List[str] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        return max(self.total_budget - self.used, 0)

    def reset(self) -> None:
        self.used = 0
        self.search_history.clear()
        self.locked_queries.clear()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_budget": self.total_budget,
            "used": self.used,
            "remaining": self.remaining,
            "search_history": list(self.search_history),
            "locked_queries": list(self.locked_queries),
        }

    def consume(
        self,
        *,
        tool_name: str,
        query: str,
    ) -> tuple[bool, str]:
        normalized_query = _truncate_shared_text(str(query or "").strip(), 220)
        if normalized_query and normalized_query in self.locked_queries:
            return False, "duplicate_query"
        if self.remaining <= 0:
            return False, "budget_exhausted"

        stages = ("anchor_search", "canonical_search", "verification_search")
        stage = stages[min(self.used, len(stages) - 1)]
        self.used += 1
        if normalized_query:
            self.locked_queries.append(normalized_query)
        self.search_history.append(
            {
                "stage": stage,
                "tool_name": tool_name,
                "query": normalized_query,
                "used": self.used,
                "remaining": self.remaining,
            }
        )
        return True, stage


@dataclass
class SharedSampleMemory:
    context_id: Optional[str] = None
    evidence_entries: List[str] = field(default_factory=list)
    evidence_hashes: Set[str] = field(default_factory=set)
    scratchpad_entries: List[str] = field(default_factory=list)
    scratchpad_hashes: Set[str] = field(default_factory=set)
    tool_cache: Dict[str, CachedToolResult] = field(default_factory=dict)
    tool_cache_backend: Optional[ToolCache] = None
    tool_cache_hits: int = 0
    tool_cache_misses: int = 0
    query_hash_cache: Dict[str, str] = field(default_factory=dict)
    url_hash_cache: Dict[str, str] = field(default_factory=dict)
    media_hash_cache: Dict[str, str] = field(default_factory=dict)
    # Phase 3 additions
    tool_evidence_summaries: List[ToolEvidenceSummary] = field(default_factory=list)
    evidence_contracts: List[EvidenceContract] = field(default_factory=list)
    evidence_memory: EvidenceMemory = field(default_factory=EvidenceMemory)
    search_budget: SearchBudgetState = field(default_factory=SearchBudgetState)
    # Evidence Buffer: completed subtask result by task_id
    completed_subtask_results: Dict[str, str] = field(default_factory=dict)
    # Evidence Buffer: extracted structured facts by task_id
    structured_facts_cache: Dict[str, str] = field(default_factory=dict)
    # URL → Firecrawl page content cache (sample-level shared)
    url_content_cache: Dict[str, str] = field(default_factory=dict)
    # Web query intermediate results (EvidenceContract per step)
    web_query_contracts: List[EvidenceContract] = field(default_factory=list)
    blackboard: Dict[str, Any] = field(default_factory=dict)
    runtime_budget: Dict[str, Any] = field(default_factory=dict)
    runtime_options: Dict[str, Any] = field(default_factory=dict)
    tool_call_count: int = 0
    sample_start_time: Optional[float] = None

    def clear(self) -> None:
        self.evidence_entries.clear()
        self.evidence_hashes.clear()
        self.scratchpad_entries.clear()
        self.scratchpad_hashes.clear()
        self.tool_cache.clear()
        self.tool_cache_hits = 0
        self.tool_cache_misses = 0
        self.query_hash_cache.clear()
        self.url_hash_cache.clear()
        self.media_hash_cache.clear()
        self.tool_evidence_summaries.clear()
        self.evidence_contracts.clear()
        self.evidence_memory.clear()
        self.search_budget.reset()
        self.completed_subtask_results.clear()
        self.structured_facts_cache.clear()
        self.url_content_cache.clear()
        self.web_query_contracts.clear()
        self.blackboard.clear()
        self.runtime_budget.clear()
        self.runtime_options.clear()
        self.tool_call_count = 0
        self.sample_start_time = None

    def set_blackboard_key(self, key: str, value: Any) -> None:
        self.blackboard[key] = value

    def get_blackboard_key(self, key: str, default: Any = None) -> Any:
        return self.blackboard.get(key, default)

    def append_blackboard_list(
        self,
        key: str,
        value: Any,
        *,
        max_items: int = MAX_BLACKBOARD_LIST_ITEMS,
    ) -> None:
        normalized = str(value).strip()
        if not normalized:
            return
        current = self.blackboard.get(key)
        if not isinstance(current, list):
            current = []
        if normalized in current:
            return
        current.append(normalized)
        if len(current) > max_items:
            current = current[-max_items:]
        self.blackboard[key] = current

    def increment_blackboard_counter(self, key: str, delta: int = 1) -> int:
        current = int(self.blackboard.get(key, 0) or 0)
        current += delta
        self.blackboard[key] = current
        return current

    def reset_blackboard_counter(self, key: str) -> None:
        self.blackboard[key] = 0

    def consume_search_budget(self, tool_name: str, query: str) -> tuple[bool, str]:
        return self.search_budget.consume(tool_name=tool_name, query=query)

    def add_url_content_cache(self, url: str, content: str) -> None:
        self.url_content_cache[url] = content

    def get_url_content_cache(self, url: str) -> Optional[str]:
        return self.url_content_cache.get(url)

    def add_web_query_contract(self, contract: EvidenceContract) -> None:
        self.web_query_contracts.append(contract)

    def get_web_query_contracts(self) -> List[EvidenceContract]:
        return list(self.web_query_contracts)

    def search_budget_summary(self) -> Dict[str, Any]:
        return self.search_budget.to_dict()

    def tool_cache_summary(self) -> Dict[str, int]:
        backend = self.tool_cache_backend
        return {
            "hits": self.tool_cache_hits,
            "misses": self.tool_cache_misses,
            "backend_hits": int(getattr(backend, "hits", 0) or 0),
            "backend_misses": int(getattr(backend, "misses", 0) or 0),
        }

    def add_evidence_contract(self, contract: EvidenceContract) -> None:
        self.evidence_contracts.append(contract)

    def evidence_graph_summary(self) -> Dict[str, Any]:
        nodes = [contract.to_dict() for contract in self.evidence_contracts]
        graph_nodes = [
            {"id": idx, **node}
            for idx, node in enumerate(nodes)
        ]
        graph_edges = [
            {"source": idx - 1, "target": idx, "relation": "depends_on_previous"}
            for idx in range(1, len(graph_nodes))
        ]
        return {
            "method": "BMEG",
            "node_count": len(graph_nodes),
            "edge_count": len(graph_edges),
            "finalizable_node_count": sum(
                1 for node in graph_nodes if node.get("can_finalize")
            ),
            "missing_fact_count": sum(
                len(node.get("missing_facts") or []) for node in graph_nodes
            ),
            "nodes": graph_nodes,
            "edges": graph_edges,
        }

    def add_evidence(self, entry: str) -> bool:
        normalized = entry.strip()
        if not normalized:
            return False
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
        if digest in self.evidence_hashes:
            return False
        self.evidence_hashes.add(digest)
        self.evidence_entries.append(normalized)
        if len(self.evidence_entries) > MAX_SHARED_EVIDENCE_ITEMS:
            removed = self.evidence_entries.pop(0)
            self.evidence_hashes.discard(
                hashlib.sha1(removed.encode("utf-8")).hexdigest()
            )
        return True

    def add_scratchpad(self, entry: str) -> bool:
        normalized = entry.strip()
        if not normalized:
            return False
        digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
        if digest in self.scratchpad_hashes:
            return False
        self.scratchpad_hashes.add(digest)
        self.scratchpad_entries.append(normalized)
        if len(self.scratchpad_entries) > MAX_SHARED_SCRATCHPAD_ITEMS:
            removed = self.scratchpad_entries.pop(0)
            self.scratchpad_hashes.discard(
                hashlib.sha1(removed.encode("utf-8")).hexdigest()
            )
        return True


@dataclass
class ToolRouteState:
    low_yield_count: int = 0
    blocked: bool = False
    block_reason: str = ""
    recent_results: List[str] = field(default_factory=list)
    evidence_signatures: Set[str] = field(default_factory=set)


@dataclass
class ToolYieldDecision:
    low_yield: bool
    memory_worthy: bool
    reason: str
    evidence_signature: Set[str] = field(default_factory=set)


def _proxy_on():
    _proxy_env_stack.append({key: os.environ.get(key) for key in _PROXY_ENV_KEYS})

    proxy = os.environ.get("OWL_PROXY")
    http_proxy = os.environ.get("OWL_HTTP_PROXY", proxy)
    https_proxy = os.environ.get("OWL_HTTPS_PROXY", proxy or http_proxy)

    if http_proxy is None and https_proxy is None:
        return

    if http_proxy is not None:
        os.environ["http_proxy"] = http_proxy
        os.environ["HTTP_PROXY"] = http_proxy

    if https_proxy is not None:
        os.environ["https_proxy"] = https_proxy
        os.environ["HTTPS_PROXY"] = https_proxy

    all_proxy = os.environ.get("OWL_ALL_PROXY")
    if all_proxy is not None:
        os.environ["all_proxy"] = all_proxy
        os.environ["ALL_PROXY"] = all_proxy


def _proxy_off():
    if not _proxy_env_stack:
        return

    previous = _proxy_env_stack.pop()
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _find_duplicate_tool_record(
    tool_call_records: List[ToolCallingRecord],
    tool_call_request: ToolCallRequest,
) -> Optional[ToolCallingRecord]:
    for record in reversed(tool_call_records):
        if (
            record.tool_name == tool_call_request.tool_name
            and record.args == tool_call_request.args
        ):
            return record
    return None


def _count_duplicate_tool_calls(
    tool_call_records: List[ToolCallingRecord],
    tool_call_request: ToolCallRequest,
) -> int:
    return sum(
        1
        for record in tool_call_records
        if (
            record.tool_name == tool_call_request.tool_name
            and record.args == tool_call_request.args
        )
    )


def _classify_tool_family(tool_name: str) -> str:
    lowered = tool_name.lower()
    if lowered == "return_json_response" or "structure_output" in lowered:
        return "finalize"
    if lowered in {
        "qwen_omni_image_evidence",
        "image_visual_evidence",
        "qwen_native_multimodal_preflight",
        "ask_question_about_image",
        "ocr_image",
    }:
        return "image_qa"
    if lowered in {"qwen_omni_audio_evidence", "ask_question_about_audio", "transcribe_audio"}:
        return "audio_qa"
    if lowered in {"qwen_omni_video_evidence", "ask_question_about_video"}:
        return "video_qa"
    if lowered in {
        "create_video_evidence_pack",
        "extract_video_frames",
        "extract_dense_video_frames",
        "extract_video_frame_at",
        "create_video_contact_sheet",
        "extract_audio_segment",
        "extract_video_clip",
    }:
        return "video_extract"
    if any(marker in lowered for marker in ("document", "pdf", "table", "markdown", "excel", "csv", "sheet")):
        return "document_extract"
    if lowered in SEARCH_TOOL_NAMES or "search" in lowered:
        return "web_search"
    if "fetch" in lowered or "crawl" in lowered or "browser" in lowered:
        return "web_fetch"
    if "code" in lowered or "python" in lowered or "execute" in lowered:
        return "code_exec"
    return "other"


def _extract_path_like_values(args: Any) -> List[str]:
    values: List[str] = []
    if isinstance(args, dict):
        for key, value in args.items():
            lowered_key = str(key).lower()
            if any(marker in lowered_key for marker in ("path", "file", "image", "audio", "video")):
                values.extend(_extract_text_values(value))
    return [
        value
        for value in values
        if "/" in value or re.search(r"\.(?:png|jpe?g|webp|gif|wav|mp3|mp4|pdf|txt|csv|json)$", value, re.I)
    ]


def _normalize_tool_intent(tool_name: str, args: Any) -> str:
    family = _classify_tool_family(tool_name)
    text_values = _extract_text_values(args)
    path_values = _extract_path_like_values(args)

    if family in {"image_qa", "audio_qa", "video_qa", "video_extract", "document_extract"} and path_values:
        parts = [os.path.basename(value) for value in path_values[:2]]
    elif family == "web_search":
        joined = " ".join(text_values).lower()
        domains = _extract_domain_candidates(joined)
        if domains:
            parts = domains[:2]
        elif "site:" in joined:
            parts = ["site_constrained_search"]
        else:
            parts = ["broad_search"]
    elif family == "web_fetch":
        domains = _extract_domain_candidates(" ".join(text_values))
        parts = domains[:2] or text_values[:2]
    else:
        parts = text_values[:3]

    normalized = " ".join(str(part).lower().strip() for part in parts if str(part).strip())
    if not normalized:
        normalized = _safe_args_json(args)
    tokens = re.findall(r"[a-z0-9._/-]+", normalized.lower())
    normalized = " ".join(tokens[:24])
    return _stable_hash(f"{family}:{normalized}")


def _tool_route_key(tool_call_request: ToolCallRequest) -> tuple[str, str]:
    return (
        _classify_tool_family(tool_call_request.tool_name),
        _normalize_tool_intent(tool_call_request.tool_name, tool_call_request.args),
    )


def _tool_result_is_low_yield(
    tool_name: str,
    result: Any,
    *,
    cache_hit: bool = False,
) -> bool:
    if cache_hit:
        return True

    payload, success = _unwrap_tool_payload(result)
    if success is False:
        return True
    structured_payload = _structured_tool_payload(payload)
    if structured_payload is not None and structured_payload.get("can_finalize") is True:
        return False

    text = str(payload if payload is not None else result or "").strip()
    if not text:
        return True

    lowered = text.lower()
    if lowered.startswith(NOISY_TOOL_RESULT_PREFIXES):
        return True
    if any(marker in lowered for marker in LOW_YIELD_TOOL_RESULT_MARKERS):
        return True
    if _classify_tool_family(tool_name) == "web_search" and _result_is_low_signal(text):
        return True
    return False


def _extract_evidence_signature(result: Any) -> Set[str]:
    payload, _ = _unwrap_tool_payload(result)
    text = str(payload if payload is not None else result or "")
    signature: Set[str] = set()

    for url in MEMORY_RESULT_URL_RE.findall(text):
        signature.add("url:" + url.rstrip(".,);]"))
    for path in MEMORY_RESULT_PATH_RE.findall(text):
        signature.add("path:" + path.rstrip(".,);]"))
    for date in MEMORY_RESULT_DATE_RE.findall(text):
        signature.add("date:" + str(date).lower())
    for number in re.findall(r"\b\d+(?:\.\d+)?(?:%|\^\d+)?\b", text):
        signature.add("num:" + number)
    for entity in re.findall(r"\b[A-Z][A-Za-z0-9&'./-]*(?:\s+[A-Z][A-Za-z0-9&'./-]*){0,4}", text):
        cleaned = " ".join(entity.split())
        if len(cleaned) >= 3:
            signature.add("entity:" + cleaned.lower())

    if not signature:
        preview = _truncate_shared_text(text, 160)
        if preview:
            signature.add("text:" + _stable_hash(preview.lower()))
    return signature


def _rule_tool_yield_decision(
    tool_name: str,
    result: Any,
    state: Optional[ToolRouteState] = None,
    *,
    cache_hit: bool = False,
) -> ToolYieldDecision:
    signature = _extract_evidence_signature(result)
    if cache_hit:
        return ToolYieldDecision(
            low_yield=True,
            memory_worthy=False,
            reason="cache hit with no new tool evidence",
            evidence_signature=signature,
        )

    low_yield = _tool_result_is_low_yield(tool_name, result)
    has_new_signature = bool(signature) and not (
        state is not None and signature.issubset(state.evidence_signatures)
    )
    memory_worthy = not low_yield and has_new_signature
    reason = (
        "rule-based failure or no-answer marker"
        if low_yield
        else (
            "new evidence signature detected"
            if memory_worthy
            else "no evidence novelty compared with this route"
        )
    )
    return ToolYieldDecision(
        low_yield=low_yield or not has_new_signature,
        memory_worthy=memory_worthy,
        reason=reason,
        evidence_signature=signature,
    )


def _append_recent_route_result(state: ToolRouteState, result: Any) -> None:
    preview = _truncate_shared_text(str(result or ""), 220)
    if preview:
        state.recent_results.append(preview)
        if len(state.recent_results) > 3:
            state.recent_results = state.recent_results[-3:]


def _tool_route_guidance(family: str) -> str:
    guidance = {
        "web_search": (
            "Stop broad/query-variant search. Use a concrete URL with fetch, "
            "a site-constrained/wiki/archive lookup, or return the best sourced partial evidence."
        ),
        "web_fetch": (
            "Stop fetching the same route. Try a different canonical source, "
            "switch back to targeted search, or return partial evidence with uncertainty."
        ),
        "image_qa": (
            "Do not ask the same image route again. Return visible clues and uncertainty, "
            "or hand off to web/document lookup if the needed fact is not visible."
        ),
        "audio_qa": (
            "Do not repeat the same audio route. Use a shorter clip/timestamp if available, "
            "or return the best transcript and uncertainty."
        ),
        "video_qa": (
            "Do not keep asking the video directly. Extract frames/contact sheets or audio clips, "
            "then hand off to image/audio analysis."
        ),
        "video_extract": (
            "Do not keep extracting equivalent artifacts. Reuse the produced frames/contact sheet/audio clip "
            "or hand off to the next worker."
        ),
        "document_extract": (
            "Do not repeat the same document extraction route. Try a narrower page/table/field target "
            "or return partial evidence."
        ),
        "code_exec": (
            "Do not keep rerunning the same failing code route. Fix the error once with a different approach "
            "or return the error and inputs needed by a downstream step."
        ),
        "finalize": "Return a concise final/partial result; do not emit another identical finalization call.",
    }
    return guidance.get(
        family,
        "Change tool, source, or evidence target; otherwise return partial evidence with uncertainty.",
    )


def _make_tool_stagnation_record(
    agent: ChatAgent,
    tool_call_request: ToolCallRequest,
    reason: str,
    state: Optional[ToolRouteState] = None,
) -> ToolCallingRecord:
    family = _classify_tool_family(tool_call_request.tool_name)
    recent_results = state.recent_results if state else []
    recent_block = ""
    if recent_results:
        recent_block = "\nRecent low-yield observations:\n" + "\n".join(
            f"- {item}" for item in recent_results[-3:]
        )
    result = (
        f"Tool-use stagnation detected: {reason}\n"
        f"Blocked route: family={family}, tool={tool_call_request.tool_name}\n"
        "Do not repeat this same tool route in the current worker step.\n"
        f"Required next action: {_tool_route_guidance(family)}"
        f"{recent_block}"
    )
    return agent._record_tool_calling(
        tool_call_request.tool_name,
        tool_call_request.args,
        result,
        tool_call_request.tool_call_id,
    )


def _get_tool_route_state(
    route_states: Dict[tuple[str, str], ToolRouteState],
    tool_call_request: ToolCallRequest,
) -> ToolRouteState:
    key = _tool_route_key(tool_call_request)
    if key not in route_states:
        route_states[key] = ToolRouteState()
    return route_states[key]


def _make_blocked_tool_route_record(
    agent: ChatAgent,
    route_states: Dict[tuple[str, str], ToolRouteState],
    tool_call_request: ToolCallRequest,
) -> Optional[ToolCallingRecord]:
    if _classify_tool_family(tool_call_request.tool_name) == "finalize":
        return None
    state = _get_tool_route_state(route_states, tool_call_request)
    if not state.blocked:
        return None
    return _make_tool_stagnation_record(
        agent,
        tool_call_request,
        state.block_reason or "this route has already produced repeated low-yield results",
        state,
    )


def _update_tool_route_state(
    route_states: Dict[tuple[str, str], ToolRouteState],
    tool_call_request: ToolCallRequest,
    tool_call_record: ToolCallingRecord,
    *,
    cache_hit: bool = False,
    yield_decision: Optional[ToolYieldDecision] = None,
) -> None:
    family = _classify_tool_family(tool_call_request.tool_name)
    if family == "finalize":
        return
    state = _get_tool_route_state(route_states, tool_call_request)
    hard_failure_reason = _extract_hard_failed_tool_reason(tool_call_record.result)
    if hard_failure_reason is not None:
        state.low_yield_count = max(state.low_yield_count + 1, 1)
        state.blocked = True
        state.block_reason = (
            f"hard failure for {family} route; last reason: {hard_failure_reason}"
        )
        _append_recent_route_result(state, tool_call_record.result)
        return
    decision = yield_decision or _rule_tool_yield_decision(
        tool_call_request.tool_name,
        tool_call_record.result,
        state,
        cache_hit=cache_hit,
    )
    if decision.low_yield:
        state.low_yield_count += 1
        _append_recent_route_result(state, tool_call_record.result)
        if state.low_yield_count >= MAX_TOOL_ROUTE_LOW_YIELD_CALLS:
            state.blocked = True
            state.block_reason = (
                f"{state.low_yield_count} consecutive low-yield "
                f"{family} attempts for the same route; last reason: "
                f"{decision.reason}"
            )
        return

    state.low_yield_count = 0
    state.blocked = False
    state.block_reason = ""
    state.recent_results.clear()
    state.evidence_signatures.update(decision.evidence_signature)


def _mark_exact_duplicate_route_blocked(
    route_states: Dict[tuple[str, str], ToolRouteState],
    tool_call_request: ToolCallRequest,
    duplicate_record: ToolCallingRecord,
) -> ToolRouteState:
    state = _get_tool_route_state(route_states, tool_call_request)
    state.blocked = True
    state.block_reason = (
        f"{MAX_REPEATED_TOOL_CALLS} identical tool requests were already observed"
    )
    _append_recent_route_result(state, duplicate_record.result)
    return state


def _summarize_useful_tool_results(
    tool_call_records: List[ToolCallingRecord],
    max_items: int = 3,
) -> List[str]:
    useful_results: List[str] = []
    for record in tool_call_records:
        result = str(record.result).strip()
        lowered = result.lower()
        if not result:
            continue
        if "duplicate tool call skipped" in lowered:
            continue
        if lowered.startswith("{'error':") or lowered.startswith('{"error":'):
            continue
        useful_results.append(f"{record.tool_name}: {result}")
        if len(useful_results) >= max_items:
            break
    return useful_results


def _serialize_structured_tool_result(result: Any) -> str:
    """Return a valid JSON string for structured-output tool results."""
    if isinstance(result, BaseModel):
        result = result.model_dump()
    if isinstance(result, str):
        stripped = result.strip()
        if stripped:
            try:
                json.loads(stripped)
                return stripped
            except json.JSONDecodeError:
                pass
        return json.dumps(result, ensure_ascii=False)
    return json.dumps(result, ensure_ascii=False, default=str)


def _strip_code_fences(text: str) -> str:
    match = re.search(r"```(?:json|python|py)?\s*(.*?)```", text or "", re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return (text or "").strip()


def _extract_json_object_text(text: str) -> str:
    stripped = _strip_code_fences(text)
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        return stripped[start : end + 1]
    return stripped


def _coerce_optional_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "y", "1"}:
            return True
        if normalized in {"false", "no", "n", "0"}:
            return False
    return None


def _truncate_shared_text(text: str, max_chars: int = 240) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[: max_chars - 3].rstrip() + "..."


def _safe_args_json(args: Any) -> str:
    try:
        return json.dumps(args, sort_keys=True, ensure_ascii=False)
    except TypeError:
        return json.dumps(str(args), ensure_ascii=False)


def _stable_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def _extract_text_values(value: Any) -> List[str]:
    extracted: List[str] = []

    def _visit(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            stripped = node.strip()
            if stripped:
                extracted.append(stripped)
            return
        if isinstance(node, dict):
            for nested in node.values():
                _visit(nested)
            return
        if isinstance(node, (list, tuple, set)):
            for nested in node:
                _visit(nested)
            return
        extracted.append(str(node))

    _visit(value)
    return extracted


def _unwrap_tool_payload(result: Any) -> tuple[Any, Optional[bool]]:
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and isinstance(result[0], bool)
    ):
        return result[1], result[0]
    return result, None


def _structured_tool_payload(payload: Any) -> Optional[Dict[str, Any]]:
    if isinstance(payload, dict):
        return payload
    if not isinstance(payload, str):
        return None
    try:
        parsed = json.loads(_extract_json_object_text(payload))
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _is_failed_tool_result(result: Any) -> bool:
    payload, success = _unwrap_tool_payload(result)
    if success is False:
        return True
    structured_payload = _structured_tool_payload(payload)
    if structured_payload is not None:
        if structured_payload.get("can_finalize") is True:
            return False
        status = str(structured_payload.get("evidence_status") or "").strip().lower()
        if status == "failed":
            return True
        if structured_payload.get("failed") is True:
            return True
    if isinstance(payload, dict):
        status = str(payload.get("evidence_status") or "").strip().lower()
        if status == "failed":
            return True
        if payload.get("failed") is True:
            return True
    text = str(payload if payload is not None else result or "").strip()
    if not text:
        return True
    lowered = text.lower()
    if lowered.startswith(NOISY_TOOL_RESULT_PREFIXES):
        return True
    return any(marker in lowered for marker in FAILED_TOOL_RESULT_MARKERS)


def _payload_value_has_content(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        return bool(value)
    if isinstance(value, (list, tuple, set)):
        return any(_payload_value_has_content(item) for item in value)
    return bool(str(value).strip())


def _structured_payload_has_media_evidence(
    payload: Dict[str, Any],
    *,
    allow_path_refs: bool = False,
) -> bool:
    if payload.get("failed") is True:
        return False
    if str(payload.get("evidence_status") or "").strip().lower() == "failed":
        return False
    if payload.get("can_finalize") is True:
        return True

    evidence_keys = (
        "raw_observation",
        "facts",
        "visible_text",
        "transcript",
        "timestamps",
        "semantic",
        "transcript_or_semantic",
        "ocr_text",
        "observed_text",
        "objects",
        "labels",
        "key_findings",
    )
    if any(_payload_value_has_content(payload.get(key)) for key in evidence_keys):
        return True

    if allow_path_refs:
        ref_keys = (
            "evidence_refs",
            "source_paths_or_urls",
            "source_paths",
            "paths",
            "frames",
            "image_paths",
            "clip_paths",
        )
        return any(_payload_value_has_content(payload.get(key)) for key in ref_keys)
    return False


def _media_text_has_reusable_signal(text: str, *, allow_path_refs: bool) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(NOISY_TOOL_RESULT_PREFIXES):
        return False

    has_path = bool(MEMORY_RESULT_PATH_RE.search(stripped))
    has_number = bool(re.search(r"\b\d+(?:\.\d+)?%?\b", stripped))
    has_text = bool(re.search(r"[A-Za-z]{3,}", stripped))

    if allow_path_refs and has_path:
        return True
    if has_number:
        return True
    if not has_text:
        return False
    if any(marker in lowered for marker in LOW_YIELD_TOOL_RESULT_MARKERS):
        return False
    return True


def _has_reusable_media_tool_result(
    skill_target: str,
    tool_name: str,
    result: Any,
) -> bool:
    if skill_target not in {
        "image_visual_ocr_agent",
        "audio_agent",
        "video_agent",
    }:
        return False

    family = _classify_tool_family(tool_name)
    if tool_name not in LOCAL_MEDIA_TOOL_NAMES and family not in {
        "image_qa",
        "audio_qa",
        "video_qa",
        "video_extract",
    }:
        return False
    if _is_failed_tool_result(result):
        return False

    payload, success = _unwrap_tool_payload(result)
    if success is False:
        return False
    allow_path_refs = family == "video_extract" or tool_name in {
        "create_video_evidence_pack",
        "extract_video_frames",
        "extract_dense_video_frames",
        "extract_video_frame_at",
        "create_video_contact_sheet",
        "create_image_contact_sheet",
        "extract_audio_segment",
        "extract_video_clip",
    }

    structured_payload = _structured_tool_payload(payload)
    if structured_payload is not None:
        return _structured_payload_has_media_evidence(
            structured_payload,
            allow_path_refs=allow_path_refs,
        )

    text = str(payload if payload is not None else result or "").strip()
    return _media_text_has_reusable_signal(text, allow_path_refs=allow_path_refs)


def _web_text_has_reusable_signal(text: str) -> bool:
    stripped = str(text or "").strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if lowered.startswith(NOISY_TOOL_RESULT_PREFIXES):
        return False
    if any(marker in lowered for marker in LOW_SIGNAL_WEB_EVIDENCE_MARKERS):
        return False

    has_url = bool(MEMORY_RESULT_URL_RE.search(stripped))
    has_path = bool(MEMORY_RESULT_PATH_RE.search(stripped))
    has_domain = bool(re.search(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", lowered))
    has_number = bool(re.search(r"\b\d+(?:\.\d+)?%?\b", stripped))
    has_text = bool(re.search(r"[A-Za-z]{3,}", stripped))
    has_web_marker = any(
        marker in lowered
        for marker in (
            "fetched text snapshot",
            "top search results",
            "strict top search results",
            "fetched evidence",
            "evidence snippet",
            "source_url",
            "source url",
            "url:",
            "saved to:",
            "title:",
            "snippet:",
            "preview:",
            "contents of http",
        )
    )

    if has_url or has_path or has_domain:
        return True
    if has_web_marker and has_text:
        return True
    if has_number and has_text:
        return True
    return len(stripped) >= 160 and has_text


def _payload_value_has_web_evidence(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, dict):
        skipped_keys = {
            "failed_queries",
            "failed_urls",
            "failures",
            "missing_facts",
            "errors",
            "error",
        }
        for key, item in value.items():
            lowered_key = str(key).lower()
            if lowered_key in skipped_keys:
                continue
            if lowered_key == "raw_observation" and _payload_value_has_content(item):
                return True
            if lowered_key in {
                "url",
                "link",
                "href",
                "source_url",
                "domain",
                "official_domain",
                "evidence_refs",
                "source_paths_or_urls",
                "saved_path",
                "path",
            } and _web_text_has_reusable_signal(str(item)):
                return True
            if lowered_key in {
                "raw_observation",
                "title",
                "snippet",
                "quote_or_summary",
                "content",
                "body",
                "summary",
                "facts",
                "answer",
                "suggested_answer",
                "preview",
            } and _web_text_has_reusable_signal(str(item)):
                return True
            if _payload_value_has_web_evidence(item):
                return True
        return False
    if isinstance(value, (list, tuple, set)):
        return any(_payload_value_has_web_evidence(item) for item in value)
    return _web_text_has_reusable_signal(str(value))


def _structured_payload_has_web_evidence(payload: Dict[str, Any]) -> bool:
    if payload.get("failed") is True:
        return False
    if str(payload.get("evidence_status") or "").strip().lower() == "failed":
        return False
    if payload.get("can_finalize") is True:
        return _payload_value_has_web_evidence(payload)

    evidence_keys = (
        "raw_observation",
        "evidence",
        "sources",
        "facts",
        "evidence_refs",
        "source_paths_or_urls",
        "answer",
        "suggested_answer",
        "content",
        "summary",
        "official_domain",
        "domain",
    )
    return any(
        _payload_value_has_web_evidence(payload.get(key))
        for key in evidence_keys
    )


def _has_reusable_web_tool_result(
    skill_target: str,
    tool_name: str,
    result: Any,
) -> bool:
    if skill_target != "web_agent":
        return False

    lowered_name = tool_name.lower()
    if (
        tool_name not in WEB_REUSABLE_TOOL_NAMES
        and lowered_name not in {name.lower() for name in WEB_REUSABLE_TOOL_NAMES}
        and _classify_tool_family(tool_name) not in {"web_search", "web_fetch"}
    ):
        return False
    if _is_failed_tool_result(result):
        return False

    payload, success = _unwrap_tool_payload(result)
    if success is False:
        return False

    structured_payload = _structured_tool_payload(payload)
    if structured_payload is not None:
        return _structured_payload_has_web_evidence(structured_payload)

    text = str(payload if payload is not None else result or "").strip()
    return _web_text_has_reusable_signal(text)


def _tool_result_to_content_text(result: Any) -> str:
    payload, _ = _unwrap_tool_payload(result)
    if isinstance(payload, str):
        return payload.strip()
    if payload is None:
        return ""
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str)


def _coerce_tool_result_to_evidence_content(result: Any) -> str:
    payload, _ = _unwrap_tool_payload(result)
    structured_payload = _structured_tool_payload(payload)
    if structured_payload is None:
        text = _tool_result_to_content_text(result)
        if not text:
            raw_observation = ""
            status = "failed"
            missing_facts = ["tool returned no reusable evidence"]
            can_finalize = False
        else:
            raw_observation = text
            status = "partial"
            missing_facts = []
            can_finalize = False
        five_field_payload = {
            "raw_observation": raw_observation,
            "missing_facts": missing_facts,
            "evidence_status": status,
            "can_finalize": can_finalize,
            "failure_reason": "" if raw_observation else "tool returned empty output",
        }
        return json.dumps(five_field_payload, ensure_ascii=False, indent=2)

    def flatten_value(value: Any, prefix: str = "") -> List[str]:
        if value in (None, "", [], {}):
            return []
        if isinstance(value, dict):
            lines: List[str] = []
            for key, item in value.items():
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                lines.extend(flatten_value(item, next_prefix))
            return lines
        if isinstance(value, (list, tuple, set)):
            lines: List[str] = []
            for item in value:
                lines.extend(flatten_value(item, prefix))
            return lines
        text = str(value).strip()
        if not text:
            return []
        return [f"{prefix}: {text}" if prefix else text]

    raw_observation = str(structured_payload.get("raw_observation") or "").strip()
    if not raw_observation:
        observation_keys = (
            "raw_observations",
            "facts",
            "found_facts",
            "evidence",
            "sources",
            "known_values",
            "calculation_code_or_formula",
            "result",
            "answer",
            "predicted_answer",
            "visible_text",
            "all_visible_text",
            "transcript",
            "full_or_segmented_transcript",
            "timestamps",
            "semantic",
            "transcript_or_semantic",
            "ocr_text",
            "observed_text",
            "objects",
            "labels",
            "key_findings",
            "uncertain_clues",
            "evidence_refs",
            "source_paths_or_urls",
            "source_paths",
            "source_urls",
            "urls",
        )
        lines: List[str] = []
        for key in observation_keys:
            prefix = "" if key in {"facts", "found_facts", "result", "answer", "predicted_answer", "semantic", "key_findings"} else key
            lines.extend(flatten_value(structured_payload.get(key), prefix))
        raw_observation = "\n".join(line for line in dict.fromkeys(lines) if line)

    missing_raw = structured_payload.get("missing_facts") or []
    missing_facts = [
        str(item).strip()
        for item in (missing_raw if isinstance(missing_raw, list) else [missing_raw])
        if str(item).strip()
    ]
    status = str(structured_payload.get("evidence_status") or "").strip().lower()
    can_finalize = bool(structured_payload.get("can_finalize"))
    if status not in {"final", "partial", "failed"}:
        if can_finalize and raw_observation and not missing_facts:
            status = "final"
        elif raw_observation or missing_facts:
            status = "partial"
        else:
            status = "failed"
    failure_reason = str(structured_payload.get("failure_reason") or "").strip()
    if status == "failed" and not failure_reason:
        failure_reason = str(
            structured_payload.get("error")
            or structured_payload.get("rejection_reason")
            or "tool returned no reusable evidence"
        )

    five_field_payload = {
        "raw_observation": raw_observation,
        "missing_facts": missing_facts,
        "evidence_status": status,
        "can_finalize": bool(can_finalize and status == "final"),
        "failure_reason": failure_reason if status == "failed" else "",
    }
    return json.dumps(five_field_payload, ensure_ascii=False, indent=2, default=str)


def _extract_hard_failed_tool_reason(result: Any) -> Optional[str]:
    payload, _ = _unwrap_tool_payload(result)
    structured_payload = _structured_tool_payload(payload)
    if structured_payload is not None and structured_payload.get("can_finalize") is True:
        return None
    text = str(payload if payload is not None else result or "").strip()
    if not text:
        return None
    lowered = text.lower()
    for marker in HARD_FAILED_TOOL_RESULT_MARKERS:
        if marker in lowered:
            return _truncate_shared_text(text, 220)
    return None


def _extract_memory_query_terms(args: Any, max_terms: int = 12) -> List[str]:
    preferred_keys = {"query", "q", "question", "prompt", "content"}
    preferred_values: List[str] = []
    other_values: List[str] = []

    if isinstance(args, dict):
        for key, value in args.items():
            bucket = preferred_values if str(key).lower() in preferred_keys else other_values
            bucket.extend(_extract_text_values(value))
    else:
        other_values.extend(_extract_text_values(args))

    values = preferred_values + other_values
    terms: List[str] = []
    seen: Set[str] = set()
    for value in values:
        if len(value) > 400:
            continue
        lowered_value = value.lower()
        if lowered_value.startswith(("http://", "https://", "/home/")):
            continue
        for token in re.findall(r"[a-z0-9][a-z0-9._-]{2,}", lowered_value):
            if token in ROUTING_LOW_VALUE_TOKENS:
                continue
            if token.startswith(("http", "www.")):
                continue
            if token in seen:
                continue
            seen.add(token)
            terms.append(token)
            if len(terms) >= max_terms:
                return terms
    return terms


def _segment_tool_text_for_memory(text: str) -> List[str]:
    nonempty_lines = [
        " ".join(line.split())
        for line in text.splitlines()
        if line.strip()
    ]
    if len(nonempty_lines) >= 4:
        return nonempty_lines

    sentence_like = [
        " ".join(part.split())
        for part in re.split(r"(?<=[.!?])\s+", text)
        if part.strip()
    ]
    if len(sentence_like) >= 4:
        return sentence_like
    return nonempty_lines or [" ".join(text.split())]


def _head_tail_excerpt(text: str, max_chars: int) -> str:
    normalized = text.strip()
    if len(normalized) <= max_chars:
        return normalized
    head_chars = max_chars * 2 // 3
    tail_chars = max_chars - head_chars - 5
    return (
        normalized[:head_chars].rstrip()
        + "\n...\n"
        + normalized[-tail_chars:].lstrip()
    )


def _score_tool_text_segment(segment: str, query_terms: List[str]) -> int:
    lowered = segment.lower()
    score = 0
    score += 4 * sum(1 for term in query_terms if term in lowered)
    if MEMORY_RESULT_DATE_RE.search(segment):
        score += 3
    if MEMORY_RESULT_URL_RE.search(segment) or MEMORY_RESULT_PATH_RE.search(segment):
        score += 3
    if any(ch.isdigit() for ch in segment):
        score += 2
    if any(marker in segment for marker in ("%", "$", "£", "€", "¥")):
        score += 2
    if lowered.startswith(
        ("title:", "summary:", "answer:", "result:", "date:", "#")
    ):
        score += 2
    if len(segment) <= 240:
        score += 1
    return score


def _compress_text_for_memory(
    text: str,
    *,
    query_terms: Optional[List[str]] = None,
    max_chars: int = MAX_TOOL_MEMORY_RESULT_CHARS,
) -> str:
    normalized = textwrap.dedent(str(text or "")).strip()
    if not normalized:
        return ""
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    if len(normalized) <= max_chars:
        return normalized

    query_terms = query_terms or []
    segments = _segment_tool_text_for_memory(normalized)
    if not segments:
        return _head_tail_excerpt(normalized, max_chars)

    scored_segments = []
    for idx, segment in enumerate(segments):
        compact = _truncate_shared_text(segment, 320)
        score = _score_tool_text_segment(compact, query_terms)
        if score > 0:
            scored_segments.append((score, idx, compact))

    if scored_segments:
        selected = sorted(
            scored_segments,
            key=lambda item: (-item[0], item[1]),
        )[:10]
        selected = sorted(selected, key=lambda item: item[1])
        summary_lines = [f"- {segment}" for _, _, segment in selected]
        header_lines = [
            _truncate_shared_text(segment, 220)
            for segment in segments[:2]
        ]
        rendered_parts = []
        if header_lines:
            rendered_parts.append("Context:\n- " + "\n- ".join(header_lines))
        rendered_parts.append("Key excerpts:\n" + "\n".join(summary_lines))
        rendered = "\n\n".join(rendered_parts)
        if len(rendered) <= max_chars:
            return rendered
        return _head_tail_excerpt(rendered, max_chars)

    return _head_tail_excerpt(normalized, max_chars)


def _compress_search_result_for_memory(
    payload: Any,
    *,
    query_terms: Optional[List[str]] = None,
    max_chars: int = MAX_TOOL_MEMORY_RESULT_CHARS,
) -> str:
    query_terms = query_terms or []
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        lines: List[str] = []
        for item in payload["results"][:MAX_TOOL_MEMORY_SEARCH_ITEMS]:
            if not isinstance(item, dict):
                lines.append(_truncate_shared_text(str(item), 260))
                continue
            title = item.get("title") or item.get("name") or ""
            url = item.get("url") or item.get("link") or item.get("href") or ""
            snippet = (
                item.get("snippet")
                or item.get("description")
                or item.get("body")
                or item.get("content")
                or ""
            )
            line = " | ".join(
                part
                for part in (
                    _truncate_shared_text(str(title), 120),
                    _truncate_shared_text(str(url), 140),
                    _truncate_shared_text(str(snippet), 200),
                )
                if part
            )
            if line:
                lines.append(line)
        if lines:
            remainder = len(payload["results"]) - len(lines)
            rendered = "Search results:\n- " + "\n- ".join(lines)
            if remainder > 0:
                rendered += f"\n(+{remainder} more results suppressed)"
            return _compress_text_for_memory(
                rendered,
                query_terms=query_terms,
                max_chars=max_chars,
            )

    compact_json = _safe_args_json(payload)
    return _compress_text_for_memory(
        compact_json,
        query_terms=query_terms,
        max_chars=max_chars,
    )


def _prepare_tool_result_for_memory_payload(
    func_name: str,
    args: Dict[str, Any],
    result: Any,
) -> Any:
    payload, success = _unwrap_tool_payload(result)
    query_terms = _extract_memory_query_terms(args)
    lowered_name = func_name.lower()

    if lowered_name in SEARCH_TOOL_NAMES or "search" in lowered_name:
        compressed_payload = _compress_search_result_for_memory(
            payload,
            query_terms=query_terms,
        )
    elif lowered_name in {"extract_document_content", "fetch_url_text", "fetch"}:
        compressed_payload = _compress_text_for_memory(
            str(payload or ""),
            query_terms=query_terms,
        )
    elif isinstance(payload, (dict, list, tuple)):
        compressed_payload = _compress_search_result_for_memory(
            payload,
            query_terms=query_terms,
        )
    else:
        compressed_payload = _compress_text_for_memory(
            str(payload or ""),
            query_terms=query_terms,
        )

    if success is None:
        return compressed_payload
    return f"success={success}\n{compressed_payload}".strip()


def _extract_domain_candidates(text: str) -> List[str]:
    candidates: List[str] = []
    for match in re.findall(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}\b", text.lower()):
        cleaned = match.strip().strip(".,);:]}")
        if cleaned and cleaned not in FALSE_DOMAIN_CANDIDATES:
            candidates.append(cleaned)
    return list(dict.fromkeys(candidates))


def _result_is_low_signal(text: str) -> bool:
    lowered = text.lower()
    if not lowered.strip():
        return True
    return any(marker in lowered for marker in LOW_SIGNAL_SEARCH_MARKERS)


def _request_has_domain_constraint(tool_call_request: ToolCallRequest) -> bool:
    if tool_call_request.tool_name in {"search_web_pages_strict", "search_official_pages"}:
        return True
    for text_value in _extract_text_values(tool_call_request.args):
        lowered = text_value.lower()
        if "site:" in lowered:
            return True
        if any(key in lowered for key in ("official_domain", "include_domains", "domain_hint")):
            return True
        if any(part.count(".") >= 1 for part in lowered.split()):
            if _extract_domain_candidates(lowered):
                return True
    return False


def _extract_dict_like_payloads(text: str) -> List[str]:
    payloads: List[str] = []
    seen: Set[str] = set()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if "{" not in line or "}" not in line:
            continue
        start = line.find("{")
        end = line.rfind("}")
        if start == -1 or end <= start:
            continue
        candidate = line[start : end + 1].strip()
        if candidate and candidate not in seen:
            seen.add(candidate)
            payloads.append(candidate)

    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}") and stripped not in seen:
        payloads.insert(0, stripped)

    return payloads


def _dedupe_preserve_order(values: List[str]) -> List[str]:
    seen: Set[str] = set()
    deduped: List[str] = []
    for value in values:
        normalized = value.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)
    return deduped


def _clean_candidate_answer_text(text: str) -> str:
    cleaned = _strip_code_fences(str(text or "")).strip()
    cleaned = cleaned.strip().strip('"').strip("'").strip()
    cleaned = re.sub(r"^final[_ ]answer\s*:\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(
        r"^tool call limit was reached[^.\n]*\.\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(
        r"^use the strongest evidence gathered so far[^.\n]*\.\s*",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip()


def _collect_final_answer_candidates(answer: Any, _depth: int = 0) -> List[str]:
    if _depth > 4 or answer is None:
        return []

    preferred_keys = ("final_answer", "answer", "result", "content")
    candidates: List[str] = []

    if isinstance(answer, dict):
        for key in preferred_keys:
            if key in answer and answer.get(key) is not None:
                candidates.extend(
                    _collect_final_answer_candidates(answer.get(key), _depth + 1)
                )
        if answer.get("failed") is False:
            for value in answer.values():
                if value not in (None, False, "", []):
                    candidates.extend(
                        _collect_final_answer_candidates(value, _depth + 1)
                    )
        return _dedupe_preserve_order(candidates)

    for attr in ("final_answer", "answer", "result", "content"):
        parsed_value = getattr(answer, attr, None)
        if parsed_value is not None:
            candidates.extend(
                _collect_final_answer_candidates(parsed_value, _depth + 1)
            )
    if candidates:
        return _dedupe_preserve_order(candidates)

    text = _strip_code_fences(str(answer))
    if not text.strip():
        return []

    for payload_text in _extract_dict_like_payloads(text):
        try:
            parsed = json.loads(payload_text)
        except Exception:
            continue
        candidates.extend(_collect_final_answer_candidates(parsed, _depth + 1))

    for line in text.splitlines():
        lowered = line.lower()
        if "return_json_response" not in lowered and "final_answer" not in lowered:
            continue
        for payload_text in _extract_dict_like_payloads(line):
            try:
                parsed = json.loads(payload_text)
            except Exception:
                continue
            candidates.extend(_collect_final_answer_candidates(parsed, _depth + 1))

    for match in re.finditer(
        r"final_answer[\"']?\s*[:=]\s*[\"']([^\"']+)[\"']",
        text,
        flags=re.IGNORECASE,
    ):
        candidates.append(match.group(1).strip())

    cleaned_text = _clean_candidate_answer_text(text)
    if cleaned_text and "return_json_response" not in cleaned_text:
        candidates.append(cleaned_text)

    return _dedupe_preserve_order(candidates)


def _choose_best_final_answer_candidate(candidates: List[str]) -> str:
    if not candidates:
        return ""

    scored: List[tuple[int, int, int, str]] = []
    for idx, candidate in enumerate(candidates):
        cleaned = _clean_candidate_answer_text(candidate)
        if not cleaned:
            continue
        lowered = cleaned.lower()
        penalty = 0
        if "tool call limit was reached" in lowered:
            penalty += 5
        if "return_json_response" in lowered:
            penalty += 5
        if cleaned.startswith("{") and cleaned.endswith("}"):
            penalty += 3
        if "\n" in cleaned:
            penalty += 2
        score = (
            -penalty,
            -len(cleaned),
            idx,
            cleaned,
        )
        scored.append(score)

    if not scored:
        return ""

    scored.sort(reverse=True)
    return scored[0][3].strip()


def _extract_tool_limit_final_answer(
    tool_call_records: List[ToolCallingRecord],
) -> str:
    candidates: List[str] = []
    for record in tool_call_records:
        result_text = str(record.result or "").strip()
        if not result_text:
            continue
        candidates.extend(_collect_final_answer_candidates(result_text))
    return _choose_best_final_answer_candidate(candidates)


def _tokenize_tool_routing_text(text: str) -> List[str]:
    tokens: List[str] = []
    for token in re.findall(r"[a-z0-9]+(?:[._/-][a-z0-9]+)?", str(text or "").lower()):
        if len(token) < 3:
            continue
        if token in ROUTING_LOW_VALUE_TOKENS:
            continue
        tokens.append(token)
    return tokens


def _tool_profile_text(tool: FunctionTool) -> str:
    parts: List[str] = []
    try:
        schema = tool.get_openai_tool_schema()
        function_schema = schema.get("function", {})
        parts.extend(
            [
                function_schema.get("name", ""),
                function_schema.get("description", ""),
            ]
        )
        properties = (
            function_schema.get("parameters", {})
            .get("properties", {})
        )
        if isinstance(properties, dict):
            parts.extend(properties.keys())
            for value in properties.values():
                if isinstance(value, dict):
                    parts.extend(
                        str(value.get(key, ""))
                        for key in ("description", "title")
                    )
    except Exception:
        parts.append(getattr(tool, "name", ""))
    return " ".join(part for part in parts if part).strip()


def _score_tool_profile_for_query(tool: FunctionTool, query_text: str) -> float:
    query_tokens = _tokenize_tool_routing_text(query_text)
    if not query_tokens:
        return 0.0

    tool_profile = _tool_profile_text(tool)
    tool_tokens = set(_tokenize_tool_routing_text(tool_profile))
    if not tool_tokens:
        return 0.0

    overlap_score = 0.0
    for token in query_tokens:
        if token in tool_tokens:
            overlap_score += 1.0

    query_bigrams = {
        " ".join(query_tokens[idx : idx + 2])
        for idx in range(max(len(query_tokens) - 1, 0))
    }
    query_trigrams = {
        " ".join(query_tokens[idx : idx + 3])
        for idx in range(max(len(query_tokens) - 2, 0))
    }
    lowered_profile = tool_profile.lower()
    overlap_score += 2.5 * sum(1 for phrase in query_bigrams if phrase in lowered_profile)
    overlap_score += 4.0 * sum(1 for phrase in query_trigrams if phrase in lowered_profile)

    return overlap_score


def _dynamic_mcp_top_k(tool_count: int) -> int:
    if tool_count <= DEFAULT_MCP_TOP_K_MIN:
        return tool_count
    dynamic = int(tool_count ** 0.5) + 3
    dynamic = max(DEFAULT_MCP_TOP_K_MIN, dynamic)
    dynamic = min(DEFAULT_MCP_TOP_K_MAX, dynamic)
    return min(tool_count, dynamic)


class OwlChatAgent(ChatAgent):
    def __init__(
        self, 
        system_message: Optional[Union[BaseMessage, str]] = None,
        model: Optional[
            Union[BaseModelBackend, List[BaseModelBackend]]
        ] = None,
        memory: Optional[AgentMemory] = None,
        message_window_size: Optional[int] = None,
        token_limit: Optional[int] = None,
        output_language: Optional[str] = None,
        tools: Optional[List[Union[FunctionTool, Callable]]] = None,
        external_tools: Optional[
            List[Union[FunctionTool, Callable, Dict[str, Any]]]
        ] = None,
        response_terminators: Optional[List[ResponseTerminator]] = None,
        scheduling_strategy: str = "round_robin",
        single_iteration: bool = False,
        agent_id: Optional[str] = None,
    ):
        super().__init__(
            system_message,
            model,
            memory,
            message_window_size,
            token_limit,
            output_language,
            tools,
            external_tools,
            response_terminators,
            scheduling_strategy,
            single_iteration,
            agent_id
        )

    def _prepare_tool_result_for_memory(
        self,
        func_name: str,
        args: Dict[str, Any],
        result: Any,
    ) -> Any:
        return _prepare_tool_result_for_memory_payload(
            func_name,
            args,
            result,
        )

    @retry(
        openai.APIConnectionError,
        tries=2,
        delay=1,
        backoff=2,
        max_delay=5,
    )
    def step(
        self,
        input_message: Union[BaseMessage, str],
        response_format: Optional[Type[BaseModel]] = None,
        max_tool_calls: int = 15,
        tool_call_based_structured_output: Optional[bool] = True,
    ) -> ChatAgentResponse:
        input_message = self._augment_input_with_shared_context(input_message)

        # Add user input to memory
        self.update_memory(input_message, OpenAIBackendRole.USER)

        tool_call_records: List[ToolCallingRecord] = []
        external_tool_call_requests: Optional[List[ToolCallRequest]] = None
        structured_output_hint_count = 0
        tool_route_states: Dict[tuple[str, str], ToolRouteState] = {}
        
        # If tool_call_based_structured_output is True and we have a
        # response_format, add the output schema as a special tool
        if tool_call_based_structured_output and response_format:
            # Extract the schema from the response format and create a function
            schema_json = get_pydantic_object_schema(response_format)
            func_str = json_to_function_code(schema_json)
            func_callable = func_string_to_callable(func_str)

            # Create a function tool and add it to tools
            func_tool = FunctionTool(func_callable)
            self._internal_tools[
                self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
            ] = func_tool

        while True:
            is_tool_call_limit_reached = False
            try:
                openai_messages, num_tokens = self.memory.get_context()
            except RuntimeError as e:
                return self._step_token_exceed(
                    e.args[1], tool_call_records, "max_tokens_exceeded"
                )
            full_tool_schemas = self._get_full_tool_schemas()
            openai_messages, num_tokens = self._maybe_compact_context(
                openai_messages,
                num_tokens,
                full_tool_schemas,
            )
            # Get response from model backend
            response = self._get_model_response(
                openai_messages,
                num_tokens,
                None if tool_call_based_structured_output else response_format,
                full_tool_schemas,
            )

            if self.single_iteration:
                break

            if tool_call_requests := response.tool_call_requests:
                # Process all tool calls
                for tool_call_request in tool_call_requests:
                    if tool_call_request.tool_name in self._external_tool_schemas:
                        if external_tool_call_requests is None:
                            external_tool_call_requests = []
                        external_tool_call_requests.append(tool_call_request)
                    else:
                        blocked_record = _make_blocked_tool_route_record(
                            self,
                            tool_route_states,
                            tool_call_request,
                        )
                        if blocked_record is not None:
                            tool_call_records.append(blocked_record)
                            if len(tool_call_records) > max_tool_calls:
                                is_tool_call_limit_reached = True
                                break
                            continue
                        duplicate_record = _find_duplicate_tool_record(
                            tool_call_records,
                            tool_call_request,
                        )
                        if duplicate_record is not None:
                            duplicate_count = _count_duplicate_tool_calls(
                                tool_call_records,
                                tool_call_request,
                            )
                            if duplicate_count >= MAX_REPEATED_TOOL_CALLS:
                                route_state = _mark_exact_duplicate_route_blocked(
                                    tool_route_states,
                                    tool_call_request,
                                    duplicate_record,
                                )
                                tool_call_records.append(
                                    _make_tool_stagnation_record(
                                        self,
                                        tool_call_request,
                                        route_state.block_reason,
                                        route_state,
                                    )
                                )
                                if len(tool_call_records) > max_tool_calls:
                                    is_tool_call_limit_reached = True
                                    break
                                continue
                            duplicate_result = (
                                "Duplicate tool call skipped. This exact request "
                                "has already been tried; do not assume the previous "
                                "result is sufficient. Change strategy if it did "
                                "not answer the subtask.\n"
                                f"Previous result: {duplicate_record.result}"
                            )
                            duplicate_tool_record = self._record_tool_calling(
                                tool_call_request.tool_name,
                                tool_call_request.args,
                                duplicate_result,
                                tool_call_request.tool_call_id,
                            )
                            tool_call_records.append(duplicate_tool_record)
                            _update_tool_route_state(
                                tool_route_states,
                                tool_call_request,
                                duplicate_tool_record,
                                cache_hit=True,
                            )
                            continue
                        budget_record = self._consume_search_budget_or_record(
                            tool_call_request
                        )
                        if budget_record is not None:
                            tool_call_records.append(budget_record)
                            self._update_search_stagnation(
                                tool_call_request,
                                budget_record,
                                added_evidence=False,
                            )
                            if len(tool_call_records) > max_tool_calls:
                                is_tool_call_limit_reached = True
                                break
                            continue
                        tool_call_record = self._execute_tool(tool_call_request)
                        tool_call_records.append(tool_call_record)
                        _update_tool_route_state(
                            tool_route_states,
                            tool_call_request,
                            tool_call_record,
                        )
                        if len(tool_call_records) > max_tool_calls:
                            is_tool_call_limit_reached = True
                            break

                # If we found external tool calls or reached the limit, break the loop
                if external_tool_call_requests or is_tool_call_limit_reached:
                    break

                # For tool_call_based_structured_output, check if we need to
                # add the output schema after all tool calls are done but
                # before the final response
                if tool_call_based_structured_output and response_format:
                    # Determine if we need to update with structured output
                    # Check if all tool calls are not for the special
                    # structured output
                    if all(
                        record.tool_name
                        != self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records
                    ):
                        # Continue the loop to get a structured response
                        if not self.single_iteration:
                            continue

                if self.single_iteration:
                    break

                # If we're still here, continue the loop
                continue

            # If tool_call_based_structured_output and we have a response_format
            # but no tool calls were made for the structured output, we need to continue
            if (tool_call_based_structured_output and response_format and 
                not any(record.tool_name == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records) and
                not self.single_iteration):
                if structured_output_hint_count >= MAX_STRUCTURED_OUTPUT_HINTS:
                    _ensure_output_messages(response)
                    break
                # add information to inform agent that it should use tool to structure the output
                hint_message = BaseMessage.make_user_message(
                    role_name="User",
                    content=f"Please invoke the function {self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT} to structure your output."
                )
                structured_output_hint_count += 1
                self.update_memory(hint_message, OpenAIBackendRole.USER)
                continue
                
            break

        _ensure_output_messages(response)

        # If using tool_call_based_structured_output and response_format is
        # provided, update the message content with the structured result
        if tool_call_based_structured_output and response_format:
            # Go through tool calls and process any special structured output
            # calls
            for record in tool_call_records:
                if (
                    record.tool_name
                    == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                ):
                    # Update all output messages with the structured output
                    # result
                    for message in response.output_messages:
                        message.content = _serialize_structured_tool_result(
                            record.result
                        )
                    break
        # If not using tool call based structured output, format the response
        # if needed
        else:
            self._format_response_if_needed(response, response_format)
            
        self._record_final_output(response.output_messages)
        
        if is_tool_call_limit_reached:
            tool_call_msgs = []
            useful_results = _summarize_useful_tool_results(tool_call_records)
            for tool_call in tool_call_records:
                
                result = str(tool_call.result)
                # if result is too long, truncate it
                max_result_length = 4000
                if len(result) > max_result_length:
                    result = result[:max_result_length] + "..." + f" (truncated, total length: {len(result)})"
                
                tool_call_msgs.append({
                    "function": tool_call.tool_name,
                    "args": tool_call.args,
                    "result": result
                })
            
            response.output_messages[0].content = f"""
The tool call limit has been reached. Here is the tool calling history so far:
{json.dumps(tool_call_msgs, indent=2)}

Please try other ways to get the information.
"""
            return self._convert_to_chatagent_response(
                response, tool_call_records, num_tokens, external_tool_call_requests
            )
        
        return self._convert_to_chatagent_response(
            response, tool_call_records, num_tokens, external_tool_call_requests
        )
        
        
    async def astep(
        self,
        input_message: Union[BaseMessage, str],
        response_format: Optional[Type[BaseModel]] = None,
        max_tool_calls: int = 15,
        tool_call_based_structured_output: Optional[bool] = True,
    ) -> ChatAgentResponse:

        input_message = self._augment_input_with_shared_context(input_message)

        self.update_memory(input_message, OpenAIBackendRole.USER)

        tool_call_records: List[ToolCallingRecord] = []
        external_tool_call_requests: Optional[List[ToolCallRequest]] = None
        tool_route_states: Dict[tuple[str, str], ToolRouteState] = {}
        
        # If tool_call_based_structured_output is True and we have a
        # response_format, add the output schema as a special tool
        if tool_call_based_structured_output and response_format:
            # Extract the schema from the response format and create a function
            schema_json = get_pydantic_object_schema(response_format)
            func_str = json_to_function_code(schema_json)
            func_callable = func_string_to_callable(func_str)

            # Create a function tool and add it to tools
            func_tool = FunctionTool(func_callable)
            self._internal_tools[
                self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
            ] = func_tool
            
        while True:
            is_tool_call_limit_reached = False
            try:
                openai_messages, num_tokens = self.memory.get_context()
            except RuntimeError as e:
                return self._step_token_exceed(
                    e.args[1], tool_call_records, "max_tokens_exceeded"
                )
            full_tool_schemas = self._get_full_tool_schemas()
            openai_messages, num_tokens = await self._maybe_acompact_context(
                openai_messages,
                num_tokens,
                full_tool_schemas,
            )
            response = await self._aget_model_response(
                openai_messages,
                num_tokens,
                None if tool_call_based_structured_output else response_format,
                full_tool_schemas,
            )

            if self.single_iteration:
                break

            if tool_call_requests := response.tool_call_requests:
                # Process all tool calls
                for tool_call_request in tool_call_requests:
                    if tool_call_request.tool_name in self._external_tool_schemas:
                        if external_tool_call_requests is None:
                            external_tool_call_requests = []
                        external_tool_call_requests.append(tool_call_request)
                    else:
                        blocked_record = _make_blocked_tool_route_record(
                            self,
                            tool_route_states,
                            tool_call_request,
                        )
                        if blocked_record is not None:
                            tool_call_records.append(blocked_record)
                            if len(tool_call_records) > max_tool_calls:
                                is_tool_call_limit_reached = True
                                break
                            continue
                        duplicate_record = _find_duplicate_tool_record(
                            tool_call_records,
                            tool_call_request,
                        )
                        if duplicate_record is not None:
                            duplicate_count = _count_duplicate_tool_calls(
                                tool_call_records,
                                tool_call_request,
                            )
                            if duplicate_count >= MAX_REPEATED_TOOL_CALLS:
                                route_state = _mark_exact_duplicate_route_blocked(
                                    tool_route_states,
                                    tool_call_request,
                                    duplicate_record,
                                )
                                tool_call_records.append(
                                    _make_tool_stagnation_record(
                                        self,
                                        tool_call_request,
                                        route_state.block_reason,
                                        route_state,
                                    )
                                )
                                if len(tool_call_records) > max_tool_calls:
                                    is_tool_call_limit_reached = True
                                    break
                                continue
                            duplicate_result = (
                                "Duplicate tool call skipped. This exact request "
                                "has already been tried; do not assume the previous "
                                "result is sufficient. Change strategy if it did "
                                "not answer the subtask.\n"
                                f"Previous result: {duplicate_record.result}"
                            )
                            duplicate_tool_record = self._record_tool_calling(
                                tool_call_request.tool_name,
                                tool_call_request.args,
                                duplicate_result,
                                tool_call_request.tool_call_id,
                            )
                            tool_call_records.append(duplicate_tool_record)
                            _update_tool_route_state(
                                tool_route_states,
                                tool_call_request,
                                duplicate_tool_record,
                                cache_hit=True,
                            )
                            continue
                        tool_call_record = await self._aexecute_tool(tool_call_request)
                        tool_call_records.append(tool_call_record)
                        _update_tool_route_state(
                            tool_route_states,
                            tool_call_request,
                            tool_call_record,
                        )
                        if len(tool_call_records) > max_tool_calls:
                            is_tool_call_limit_reached = True
                            break

                # If we found external tool calls or reached the limit, break the loop
                if external_tool_call_requests or is_tool_call_limit_reached:
                    break
                    
                # For tool_call_based_structured_output, check if we need to
                # add the output schema after all tool calls are done but
                # before the final response
                if tool_call_based_structured_output and response_format:
                    # Determine if we need to update with structured output
                    # Check if all tool calls are not for the special
                    # structured output
                    if all(
                        record.tool_name
                        != self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records
                    ):
                        # Continue the loop to get a structured response
                        if not self.single_iteration:
                            continue

                if self.single_iteration:
                    break

                # If we're still here, continue the loop
                continue

            # If tool_call_based_structured_output and we have a response_format
            # but no tool calls were made for the structured output, we need to continue
            if (tool_call_based_structured_output and response_format and 
                not any(record.tool_name == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records) and
                not self.single_iteration):
                # add information to inform agent that it should use tool to structure the output
                hint_message = BaseMessage.make_user_message(
                    role_name="User",
                    content=f"Please invoke the function {self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT} to structure your output."
                )
                self.update_memory(hint_message, OpenAIBackendRole.USER)
                continue
                
            break

        # If using tool_call_based_structured_output and response_format is
        # provided, update the message content with the structured result
        if tool_call_based_structured_output and response_format:
            # Go through tool calls and process any special structured output
            # calls
            for record in tool_call_records:
                if (
                    record.tool_name
                    == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                ):
                    # Update all output messages with the structured output
                    # result
                    for message in response.output_messages:
                        message.content = _serialize_structured_tool_result(
                            record.result
                        )
                    break
        # If not using tool call based structured output, format the response
        # if needed
        else:
            await self._aformat_response_if_needed(response, response_format)
            
        self._record_final_output(response.output_messages)
        
        if is_tool_call_limit_reached:
            tool_call_msgs = []
            for tool_call in tool_call_records:
                
                result = str(tool_call.result)
                # if result is too long, truncate it
                max_result_length = 4000
                if len(result) > max_result_length:
                    result = result[:max_result_length] + "..." + f" (truncated, total length: {len(result)})"
                
                tool_call_msgs.append({
                    "function": tool_call.tool_name,
                    "args": tool_call.args,
                    "result": result
                })
            debug_content = f"""
The tool call limit has been reached. Here is the tool calling history so far:
{json.dumps(tool_call_msgs, indent=2)}

Please try other ways to get the information.
"""         
            response.output_messages[0].content = debug_content

            return self._convert_to_chatagent_response(
                response, tool_call_records, num_tokens, external_tool_call_requests
            )

        return self._convert_to_chatagent_response(
            response, tool_call_records, num_tokens, external_tool_call_requests
        )



class OwlWorkforceChatAgent(ChatAgent):
    def __init__(
        self, 
        system_message: Optional[Union[BaseMessage, str]] = None,
        model: Optional[
            Union[BaseModelBackend, List[BaseModelBackend]]
        ] = None,
        memory: Optional[AgentMemory] = None,
        message_window_size: Optional[int] = None,
        token_limit: Optional[int] = None,
        output_language: Optional[str] = None,
        tools: Optional[List[Union[FunctionTool, Callable]]] = None,
        external_tools: Optional[
            List[Union[FunctionTool, Callable, Dict[str, Any]]]
        ] = None,
        response_terminators: Optional[List[ResponseTerminator]] = None,
        scheduling_strategy: str = "round_robin",
        single_iteration: bool = False,
        agent_id: Optional[str] = None,
        shared_sample_memory: Optional[SharedSampleMemory] = None,
        skill_manager: Optional[SkillManager] = None,
        skill_router: Optional[SkillRoutingAgent] = None,
        skill_target: Optional[str] = None,
        base_system_prompt: Optional[str] = None,
        native_multimodal_config: Optional[NativeMultimodalConfig] = None,
    ):
        super().__init__(
            system_message,
            model,
            memory,
            message_window_size,
            token_limit,
            output_language,
            tools,
            external_tools,
            response_terminators,
            scheduling_strategy,
            single_iteration,
            agent_id
        )
        self.shared_sample_memory = shared_sample_memory or SharedSampleMemory()
        self._sample_context_id: Optional[str] = None
        self._full_internal_tools: Dict[str, FunctionTool] = dict(self._internal_tools)
        self._tool_selection_cache: Dict[str, List[str]] = {}
        self._skill_manager = skill_manager
        self._skill_router = skill_router
        self._skill_target = skill_target or ""
        self._native_multimodal_config = native_multimodal_config
        self._base_system_prompt = (
            base_system_prompt
            if base_system_prompt is not None
            else (
                system_message.content
                if isinstance(system_message, BaseMessage)
                else str(system_message or "")
            )
        )

    def attach_shared_sample_memory(
        self, shared_sample_memory: SharedSampleMemory
    ) -> None:
        self.shared_sample_memory = shared_sample_memory
        self._inject_sample_memory_to_system_prompt()

    def _inject_sample_memory_to_system_prompt(self) -> None:
        """Prepend SharedSampleMemory context to the agent's system prompt."""
        if self.shared_sample_memory is None:
            return

        memory = self.shared_sample_memory
        parts = ["\n[Sample Context]"]

        # Original task question
        task_content = memory.get_blackboard_key("sample_task_content", "")
        if task_content:
            parts.append(f"Original task: {task_content[:1000]}")

        # Local clues from media agents
        local_clues = memory.get_blackboard_key("local_clues", [])
        if local_clues:
            parts.append(f"Local clues: {', '.join(local_clues[-6:])}")

        # Upstream evidence from completed subtasks
        contracts = memory.evidence_contracts[-6:]
        if contracts:
            obs_lines = []
            for c in contracts:
                if c.raw_observation:
                    obs_lines.append(c.raw_observation[:300])
            if obs_lines:
                parts.append("Upstream evidence:\n" + "\n".join(f"  - {o}" for o in obs_lines))

        # Completed subtask results (all facts including coordinates)
        cached = getattr(memory, "completed_subtask_results", {})
        if cached:
            cached_facts = []
            for tid, result in cached.items():
                try:
                    parsed = json.loads(result)
                    if isinstance(parsed, dict):
                        for k, v in parsed.items():
                            if v and k not in ("raw_observation", "missing_facts", "evidence_status", "can_finalize", "failure_reason"):
                                cached_facts.append(f"{k}={v}")
                except:
                    pass
            if cached_facts:
                parts.append("Known facts: " + ", ".join(cached_facts))

        if len(parts) == 1:
            return  # Nothing to inject

        context_block = "\n".join(parts) + "\n[/Sample Context]\n"
        new_system_prompt = context_block + (self._base_system_prompt or "")

        # Update the agent's system message
        if hasattr(self, "system_message") and hasattr(self.system_message, "content"):
            self.system_message.content = new_system_prompt

    def _inject_web_search_context(self) -> None:
        """Wrap web_search_evidence to inject structured SharedSampleMemory context."""
        from functools import wraps

        tool_name = "web_search_evidence"
        if tool_name not in self._full_internal_tools:
            return

        original_tool = self._full_internal_tools[tool_name]
        original_func = getattr(original_tool, "func", None) or getattr(
            original_tool, "_func", None
        )
        if original_func is None:
            return

        def merge_string_list(existing: Any, additions: Iterable[Any], limit: int) -> List[str]:
            merged: List[str] = []
            existing_values = (
                [existing]
                if isinstance(existing, str)
                else list(existing or [])
            )
            for value in existing_values:
                text = _truncate_shared_text(str(value), 500)
                if text and text not in merged:
                    merged.append(text)
            addition_values = (
                [additions]
                if isinstance(additions, str)
                else list(additions or [])
            )
            for value in addition_values:
                text = _truncate_shared_text(str(value), 500)
                if text and text not in merged:
                    merged.append(text)
                if len(merged) >= limit:
                    break
            return merged[-limit:]

        def compact_contract(contract: EvidenceContract) -> Dict[str, Any]:
            return {
                "agent_role": contract.agent_role,
                "raw_observation": _truncate_shared_text(
                    contract.raw_observation,
                    1200,
                ),
                "missing_facts": [
                    _truncate_shared_text(fact, 240)
                    for fact in contract.missing_facts[:12]
                    if _truncate_shared_text(fact, 240)
                ],
                "can_finalize": contract.can_finalize,
                "failure_reason": _truncate_shared_text(contract.failure_reason, 300),
                "evidence_status": contract.evidence_status,
            }

        @wraps(original_func)
        def wrapped_web_search_evidence(**kwargs):
            # Extract context from SharedSampleMemory
            context_facts: Dict[str, Any] = {}
            if self.shared_sample_memory is not None:
                # Get local_clues and other useful facts from blackboard
                local_clues = self.shared_sample_memory.get_blackboard_key("local_clues", [])
                if local_clues:
                    context_facts["local_clues"] = merge_string_list(
                        [],
                        local_clues[-12:],
                        12,
                    )
                # Get any explicit numeric facts
                evidence_entries = self.shared_sample_memory.evidence_entries[-3:]
                numeric_entries = [
                    _truncate_shared_text(entry, 500)
                    for entry in evidence_entries
                    if any(c.isdigit() for c in entry)
                ]
                if numeric_entries:
                    context_facts["evidence_entries"] = numeric_entries

                upstream_evidence = [
                    compact_contract(contract)
                    for contract in self.shared_sample_memory.evidence_contracts[-8:]
                ]
                if upstream_evidence and "upstream_evidence" not in kwargs:
                    kwargs["upstream_evidence"] = upstream_evidence
                contract_missing_facts: List[str] = []
                for contract in self.shared_sample_memory.evidence_contracts[-8:]:
                    contract_missing_facts.extend(contract.missing_facts)
                if contract_missing_facts and "missing_facts" not in kwargs:
                    kwargs["missing_facts"] = merge_string_list(
                        [],
                        contract_missing_facts,
                        12,
                    )
                if context_facts.get("local_clues") and "local_clues" not in kwargs:
                    kwargs["local_clues"] = context_facts["local_clues"]
                if not kwargs.get("original_question"):
                    original_question = self.shared_sample_memory.get_blackboard_key(
                        "sample_task_content",
                        "",
                    )
                    if original_question:
                        kwargs["original_question"] = original_question
                if not kwargs.get("active_subtask"):
                    active_subtask = self.shared_sample_memory.get_blackboard_key(
                        "active_subtask",
                        "",
                    )
                    if active_subtask:
                        kwargs["active_subtask"] = active_subtask

                # Inject cached intermediate facts from previously FAILED subtasks
                # This prevents re-doing work that already found partial evidence
                cached_subtask_results = getattr(
                    self.shared_sample_memory, "completed_subtask_results", {}
                )
                if cached_subtask_results:
                    cached_facts = {}
                    for tid, result in cached_subtask_results.items():
                        try:
                            parsed = json.loads(result)
                            if isinstance(parsed, dict):
                                for key, val in parsed.items():
                                    if val in (None, "", [], {}):
                                        continue
                                    if key in {
                                        "raw_observation", "missing_facts", "evidence_status",
                                        "can_finalize", "failure_reason", "facts", "found_facts",
                                        "evidence", "sources",
                                    }:
                                        continue
                                    cached_facts[key] = val
                        except Exception:
                            pass
                    if cached_facts:
                        # Merge into known_facts so the web search knows what's already found
                        existing_known_facts = kwargs.get("known_facts") or {}
                        if not isinstance(existing_known_facts, dict):
                            existing_known_facts = {"provided_known_facts": existing_known_facts}
                        existing_known_facts["cached_coordinates"] = cached_facts
                        kwargs["known_facts"] = existing_known_facts

            # Merge context into known_facts argument
            if context_facts:
                existing_known_facts = kwargs.get("known_facts") or {}
                if not isinstance(existing_known_facts, dict):
                    existing_known_facts = {"provided_known_facts": existing_known_facts}
                for key, value in context_facts.items():
                    if key in {"local_clues", "evidence_entries"}:
                        existing_known_facts[key] = merge_string_list(
                            existing_known_facts.get(key, []),
                            value,
                            20,
                        )
                    elif key not in existing_known_facts:
                        existing_known_facts[key] = value
                kwargs["known_facts"] = existing_known_facts

            return original_func(**kwargs)

        wrapped_tool = FunctionTool(wrapped_web_search_evidence)
        if hasattr(wrapped_tool, "set_function_name"):
            wrapped_tool.set_function_name(tool_name)
        if hasattr(original_tool, "get_function_description") and hasattr(
            wrapped_tool, "set_function_description"
        ):
            wrapped_tool.set_function_description(
                original_tool.get_function_description()
            )
        self._full_internal_tools[tool_name] = wrapped_tool

    def _prepare_tool_result_for_memory(
        self,
        func_name: str,
        args: Dict[str, Any],
        result: Any,
    ) -> Any:
        return _prepare_tool_result_for_memory_payload(
            func_name,
            args,
            result,
        )

    def _refresh_tool_pool_snapshot(self) -> None:
        for name, tool in self._internal_tools.items():
            if name == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT:
                continue
            self._full_internal_tools[name] = tool

    def _refresh_skill_routes(
        self,
        input_message: Union[BaseMessage, str],
    ) -> None:
        if self.shared_sample_memory is None or self._skill_manager is None:
            return

        task_content = self.shared_sample_memory.get_blackboard_key(
            "sample_task_content",
            "",
        )
        additional_info = self.shared_sample_memory.get_blackboard_key(
            "sample_additional_info",
            "",
        )
        if isinstance(input_message, str):
            latest_input = input_message
        else:
            latest_input = input_message.content

        if self._skill_router is not None:
            routes = self._skill_router.route_task_skills(
                task_content or latest_input,
                additional_info,
                blackboard=self.shared_sample_memory.blackboard,
            )
        else:
            routes = self._skill_manager.route_task_skills(
                task_content or latest_input,
                additional_info,
                blackboard=self.shared_sample_memory.blackboard,
            )
        if routes:
            self.shared_sample_memory.set_blackboard_key("skill_routes", routes)
            if self._skill_target:
                self.shared_sample_memory.set_blackboard_key(
                    f"active_skills::{self._skill_target}",
                    routes.get(self._skill_target, []),
                )

    def _render_runtime_skill_guidance(self) -> str:
        if self.shared_sample_memory is None or self._skill_manager is None:
            return ""
        if not self._skill_target:
            return ""

        routes = self.shared_sample_memory.get_blackboard_key("skill_routes", {})
        if not isinstance(routes, dict):
            return ""

        active_targets = routes.get(self._skill_target, [])
        if not active_targets and not self._skill_manager.emit_observability:
            return ""

        rendered = self._skill_manager.compose_prompt_for_routes(
            "",
            self._skill_target,
            active_targets,
        )
        return rendered.strip()

    def _build_coarse_tool_routing_query(
        self,
        input_message: Union[BaseMessage, str],
    ) -> str:
        if isinstance(input_message, str):
            query_parts = [input_message]
        else:
            query_parts = [input_message.content]

        if self.shared_sample_memory is not None:
            task_content = self.shared_sample_memory.get_blackboard_key(
                "sample_task_content",
                "",
            )
            additional_info = self.shared_sample_memory.get_blackboard_key(
                "sample_additional_info",
                "",
            )
            if task_content:
                query_parts.append(task_content)
            if additional_info:
                info_lines = [
                    line.strip()
                    for line in additional_info.splitlines()
                    if line.strip().startswith("- ")
                ]
                if info_lines:
                    query_parts.append(" ".join(info_lines[:6]))

        return "\n".join(part for part in query_parts if part).strip()

    def _build_evidence_tool_routing_query(
        self,
        input_message: Union[BaseMessage, str],
    ) -> str:
        query_parts = [self._build_coarse_tool_routing_query(input_message)]
        if self.shared_sample_memory is not None:
            query_parts.extend(self.shared_sample_memory.scratchpad_entries[-3:])
            query_parts.extend(self.shared_sample_memory.evidence_entries[-4:])
            for key in ("resolved_entities", "official_domains", "local_clues"):
                values = self.shared_sample_memory.get_blackboard_key(key, [])
                if values:
                    query_parts.append(" ".join(values[-4:]))
        return "\n".join(part for part in query_parts if part).strip()

    def _build_tool_routing_query(
        self,
        input_message: Union[BaseMessage, str],
    ) -> str:
        return self._build_evidence_tool_routing_query(input_message)

    def _rank_mcp_tool_names(
        self,
        query_text: str,
        *,
        candidate_names: Optional[List[str]] = None,
        top_k_override: Optional[int] = None,
    ) -> List[str]:
        mcp_tools = [
            (name, tool)
            for name, tool in self._full_internal_tools.items()
            if getattr(tool, "_owl_tool_source", None) == "mcp"
        ]
        if candidate_names is not None:
            allowed = set(candidate_names)
            mcp_tools = [
                (name, tool)
                for name, tool in mcp_tools
                if name in allowed
            ]
        if not mcp_tools:
            return []

        cache_key = _stable_hash(
            query_text
            + "||"
            + "|".join(name for name, _ in mcp_tools)
            + f"||{top_k_override or 0}"
        )
        if cache_key in self._tool_selection_cache:
            return self._tool_selection_cache[cache_key]

        scored_tools = [
            (name, tool, _score_tool_profile_for_query(tool, query_text))
            for name, tool in mcp_tools
        ]
        top_k = top_k_override or _dynamic_mcp_top_k(len(scored_tools))

        if any(score > 0 for _, _, score in scored_tools):
            ranked = sorted(
                scored_tools,
                key=lambda item: (
                    item[2],
                    len(_tool_profile_text(item[1])),
                    item[0],
                ),
                reverse=True,
            )
            selected = ranked[:top_k]
            if selected:
                cutoff = selected[-1][2]
                if cutoff > 0:
                    for item in ranked[top_k:]:
                        if item[2] == cutoff:
                            selected.append(item)
                        else:
                            break
            selected_names = [name for name, _, _ in selected]
        else:
            selected_names = [name for name, _ in mcp_tools[:top_k]]

        selected_names = _dedupe_preserve_order(selected_names)
        self._tool_selection_cache[cache_key] = selected_names
        return selected_names

    def _select_relevant_mcp_tool_names(
        self,
        input_message: Union[BaseMessage, str],
    ) -> List[str]:
        coarse_query = self._build_coarse_tool_routing_query(input_message)
        coarse_names = self._rank_mcp_tool_names(coarse_query)
        selected_names = list(coarse_names)

        has_evidence_signals = False
        stagnation_count = 0
        if self.shared_sample_memory is not None:
            has_evidence_signals = any(
                self.shared_sample_memory.get_blackboard_key(key, [])
                for key in ("resolved_entities", "official_domains", "local_clues")
            ) or bool(self.shared_sample_memory.evidence_entries)
            stagnation_count = int(
                self.shared_sample_memory.get_blackboard_key(
                    "search_stagnation_count",
                    0,
                )
                or 0
            )

        evidence_names: List[str] = []
        if has_evidence_signals:
            evidence_query = self._build_evidence_tool_routing_query(input_message)
            evidence_names = self._rank_mcp_tool_names(evidence_query)
            selected_names = _dedupe_preserve_order(selected_names + evidence_names)

        if selected_names and stagnation_count > 0:
            shrink_query = self._build_evidence_tool_routing_query(input_message)
            shrink_top_k = max(
                2,
                min(
                    len(selected_names),
                    _dynamic_mcp_top_k(len(selected_names)) - stagnation_count,
                ),
            )
            selected_names = self._rank_mcp_tool_names(
                shrink_query,
                candidate_names=selected_names,
                top_k_override=shrink_top_k,
            )

        if self.shared_sample_memory is not None:
            self.shared_sample_memory.set_blackboard_key(
                "mcp_routing_phase",
                {
                    "coarse": coarse_names,
                    "evidence": evidence_names,
                    "final": selected_names,
                    "search_stagnation_count": stagnation_count,
                },
            )
        return selected_names

    def _activate_relevant_tool_subset(
        self,
        input_message: Union[BaseMessage, str],
        *,
        preserve_tools: Optional[Dict[str, FunctionTool]] = None,
    ) -> None:
        selected_tools: Dict[str, FunctionTool] = {}
        for name, tool in self._full_internal_tools.items():
            if getattr(tool, "_owl_tool_source", None) != "mcp":
                selected_tools[name] = tool

        selected_mcp_names = self._select_relevant_mcp_tool_names(input_message)
        for name in selected_mcp_names:
            tool = self._full_internal_tools.get(name)
            if tool is not None:
                selected_tools[name] = tool

        if preserve_tools:
            selected_tools.update(preserve_tools)

        self._internal_tools = selected_tools

        if self.shared_sample_memory is not None and selected_mcp_names:
            self.shared_sample_memory.set_blackboard_key(
                "active_mcp_tools",
                selected_mcp_names,
            )

    def set_sample_context(
        self,
        sample_context_id: str,
        task_content: Optional[str] = None,
        additional_info: Optional[str] = None,
    ) -> None:
        import time as _time
        sample_key = str(sample_context_id)
        if self.shared_sample_memory.context_id != sample_key:
            self.shared_sample_memory.clear()
            self.shared_sample_memory.context_id = sample_key
            self.shared_sample_memory.sample_start_time = _time.time()
            if task_content:
                self.shared_sample_memory.add_scratchpad(
                    "Question focus: " + _truncate_shared_text(task_content, 180)
                )
                self.shared_sample_memory.set_blackboard_key(
                    "sample_task_content",
                    task_content,
                )
            if additional_info:
                self.shared_sample_memory.set_blackboard_key(
                    "sample_additional_info",
                    additional_info,
                )
                info_lines = [
                    line.strip()
                    for line in additional_info.splitlines()
                    if line.strip().startswith("- ")
                ]
                if info_lines:
                    self.shared_sample_memory.add_scratchpad(
                        "Metadata: " + _truncate_shared_text(" ".join(info_lines[:4]), 220)
                    )
        self._sample_context_id = sample_key

    def _augment_input_with_shared_context(
        self,
        input_message: Union[BaseMessage, str],
    ) -> BaseMessage:
        if isinstance(input_message, str):
            role_name = "User"
            content = input_message
        else:
            role_name = input_message.role_name or "User"
            content = input_message.content

        skill_guidance = self._render_runtime_skill_guidance()
        if skill_guidance and skill_guidance not in content:
            content = (
                f"{content}\n\n<runtime_skill_guidance target=\"{self._skill_target or 'unknown'}\">\n"
                f"{skill_guidance}\n"
                f"</runtime_skill_guidance>"
            )

        shared_context = self._render_shared_context()
        if shared_context and shared_context not in content:
            content = (
                f"{content}\n\n<shared_sample_memory>\n"
                f"{shared_context}\n"
                f"</shared_sample_memory>"
            )

        return BaseMessage.make_user_message(role_name=role_name, content=content)

    def _render_shared_context(self) -> str:
        if self.shared_sample_memory is None:
            return ""

        sections: List[str] = []

        # Scratchpad: keep most recent 2 entries
        if self.shared_sample_memory.scratchpad_entries:
            scratchpad = self.shared_sample_memory.scratchpad_entries[-2:]
            sections.append(
                "Shared scratchpad:\n- " + "\n- ".join(scratchpad)
            )

        # Evidence: keep most recent 4, note if older items suppressed
        if self.shared_sample_memory.evidence_entries:
            total_evidence = len(self.shared_sample_memory.evidence_entries)
            evidence = self.shared_sample_memory.evidence_entries[-4:]
            ev_section = "Evidence memory:\n- " + "\n- ".join(evidence)
            if total_evidence > 4:
                ev_section += f"\n(+{total_evidence - 4} earlier evidence items suppressed)"
            sections.append(ev_section)

        if self.shared_sample_memory.runtime_options.get("enable_evidence_memory"):
            task_content = self.shared_sample_memory.get_blackboard_key(
                "sample_task_content",
                "",
            )
            topk = int(self.shared_sample_memory.runtime_options.get("evidence_topk", 8) or 8)
            structured_summary = self.shared_sample_memory.evidence_memory.summarize(
                query=task_content,
                topk=topk,
            )
            if structured_summary:
                sections.append(
                    "Structured evidence memory:\n" + structured_summary
                )

        # Tool evidence summaries: show latest 3
        if self.shared_sample_memory.tool_evidence_summaries:
            recent = self.shared_sample_memory.tool_evidence_summaries[-3:]
            summary_lines = []
            for s in recent:
                summary_lines.append(f"- [{s.tool_name}] {s.key_findings[:100]}")
            sections.append("Recent tool evidence:\n" + "\n".join(summary_lines))

        blackboard_sections: List[str] = []
        resolved_entities = self.shared_sample_memory.get_blackboard_key(
            "resolved_entities", []
        )
        if resolved_entities:
            blackboard_sections.append(
                "resolved_entities=" + ", ".join(resolved_entities[-3:])
            )
        official_domains = self.shared_sample_memory.get_blackboard_key(
            "official_domains", []
        )
        if official_domains:
            blackboard_sections.append(
                "official_domains=" + ", ".join(official_domains[-3:])
            )
        local_clues = self.shared_sample_memory.get_blackboard_key(
            "local_clues", []
        )
        if local_clues:
            blackboard_sections.append(
                "local_clues="
                + " | ".join(
                    _truncate_shared_text(clue, 80) for clue in local_clues[-2:]
                )
            )
        failed_queries = self.shared_sample_memory.get_blackboard_key(
            "failed_queries", []
        )
        if failed_queries:
            blackboard_sections.append(
                "failed_queries="
                + " | ".join(
                    _truncate_shared_text(query, 80) for query in failed_queries[-2:]
                )
            )
        stagnation_count = int(
            self.shared_sample_memory.get_blackboard_key(
                "search_stagnation_count", 0
            )
            or 0
        )
        if stagnation_count:
            blackboard_sections.append(f"search_stagnation_count={stagnation_count}")
        if blackboard_sections:
            sections.append("Strategy blackboard:\n- " + "\n- ".join(blackboard_sections))

        skill_routes = self.shared_sample_memory.get_blackboard_key("skill_routes", {})
        if isinstance(skill_routes, dict):
            active_skills = skill_routes.get(self._skill_target, [])
            if active_skills:
                sections.append(
                    "Active skill route:\n- " + ", ".join(active_skills)
                )

        active_mcp_tools = self.shared_sample_memory.get_blackboard_key(
            "active_mcp_tools",
            [],
        )
        if active_mcp_tools:
            sections.append(
                "Active MCP tools:\n- " + ", ".join(active_mcp_tools[:8])
            )
        mcp_routing_phase = self.shared_sample_memory.get_blackboard_key(
            "mcp_routing_phase",
            {},
        )
        if isinstance(mcp_routing_phase, dict) and mcp_routing_phase.get("final"):
            sections.append(
                "MCP routing phase:\n- coarse="
                + ", ".join(mcp_routing_phase.get("coarse", [])[:6])
                + "\n- evidence="
                + ", ".join(mcp_routing_phase.get("evidence", [])[:6])
                + "\n- final="
                + ", ".join(mcp_routing_phase.get("final", [])[:6])
            )

        cache_summary_parts: List[str] = []
        if self.shared_sample_memory.query_hash_cache:
            cache_summary_parts.append(
                f"queries={len(self.shared_sample_memory.query_hash_cache)}"
            )
        if self.shared_sample_memory.url_hash_cache:
            cache_summary_parts.append(
                f"urls={len(self.shared_sample_memory.url_hash_cache)}"
            )
        if self.shared_sample_memory.media_hash_cache:
            cache_summary_parts.append(
                f"media={len(self.shared_sample_memory.media_hash_cache)}"
            )
        if self.shared_sample_memory.tool_cache:
            cache_summary_parts.append(
                f"tool_cache={len(self.shared_sample_memory.tool_cache)}"
            )
        if cache_summary_parts:
            sections.append("Reusable cache signals: " + ", ".join(cache_summary_parts))

        rendered = "\n\n".join(section.strip() for section in sections if section.strip())
        if len(rendered) <= MAX_SHARED_CONTEXT_CHARS:
            return rendered
        return rendered[: MAX_SHARED_CONTEXT_CHARS - 3].rstrip() + "..."

    def _is_cacheable_tool(self, tool_name: str) -> bool:
        lowered = tool_name.lower()
        return any(keyword in lowered for keyword in CACHEABLE_TOOL_KEYWORDS)

    def _cache_key_for_request(self, tool_call_request: ToolCallRequest) -> Optional[str]:
        if not self._is_cacheable_tool(tool_call_request.tool_name):
            return None
        args_json = _safe_args_json(tool_call_request.args)
        return f"{tool_call_request.tool_name}:{args_json}"

    def _tool_cache_namespace(self, tool_call_request: ToolCallRequest) -> str:
        tool_name = tool_call_request.tool_name.lower()
        tool = self._internal_tools.get(tool_call_request.tool_name)
        tool_source = str(getattr(tool, "_owl_tool_source", "") or "").lower()
        if any(name in tool_name for name in ("ask_question_about_image", "ocr", "image")):
            return "ocr"
        if any(name in tool_name for name in ("audio", "video", "media")):
            return "media"
        if any(name in tool_name for name in ("document", "excel", "pdf", "docx", "sheet", "table", "markdown", "csv", "read_file")):
            return "document"
        if "search" in tool_name:
            return "web_search"
        if any(name in tool_name for name in ("fetch", "browse", "crawl", "url", "page", "wiki", "archive")):
            return "web_page"
        if tool_source == "mcp":
            return "mcp"
        return "mcp"

    def _tool_cache_payload(self, tool_call_request: ToolCallRequest) -> Dict[str, Any]:
        return {
            "tool": tool_call_request.tool_name,
            "arguments": tool_call_request.args,
        }

    def _tool_result_is_cacheable(self, result: Any) -> bool:
        text = str(result or "").strip()
        if not text:
            return False
        lowered = text.lower()
        if lowered.startswith(NOISY_TOOL_RESULT_PREFIXES):
            return False
        if _is_failed_tool_result(result):
            return False
        return len(text) <= MAX_CACHE_RESULT_CHARS

    def _lookup_cached_tool_call(
        self,
        tool_call_request: ToolCallRequest,
    ) -> Optional[ToolCallingRecord]:
        cache_key = self._cache_key_for_request(tool_call_request)
        if not cache_key or self.shared_sample_memory is None:
            return None
        cached = self.shared_sample_memory.tool_cache.get(cache_key)
        if cached is not None:
            cached_result = cached.result if cached.result is not None else cached.summary
            if not self._tool_result_is_cacheable(cached_result):
                self.shared_sample_memory.tool_cache.pop(cache_key, None)
                self.shared_sample_memory.tool_cache_misses += 1
                return None
            cached.hits += 1
            self.shared_sample_memory.tool_cache_hits += 1
            cache_hit_summary = "Cache hit reused from shared sample memory.\n"
            if cached.result is not None:
                cache_hit_summary += str(cached.result)
            elif cached.summary:
                cache_hit_summary += cached.summary
            return self._record_tool_calling(
                tool_call_request.tool_name,
                tool_call_request.args,
                cache_hit_summary,
                tool_call_request.tool_call_id,
            )

        backend = self.shared_sample_memory.tool_cache_backend
        if backend is None or not getattr(backend, "enabled", False):
            return None
        namespace = self._tool_cache_namespace(tool_call_request)
        payload = self._tool_cache_payload(tool_call_request)
        cached_value = backend.get(namespace, payload)
        if cached_value is None:
            self.shared_sample_memory.tool_cache_misses += 1
            return None
        if not self._tool_result_is_cacheable(cached_value):
            delete = getattr(backend, "delete", None)
            if callable(delete):
                delete(namespace, payload)
            self.shared_sample_memory.tool_cache_misses += 1
            return None
        self.shared_sample_memory.tool_cache_hits += 1
        self.shared_sample_memory.tool_cache[cache_key] = CachedToolResult(
            tool_name=tool_call_request.tool_name,
            args_json=_safe_args_json(tool_call_request.args),
            result=cached_value,
            summary=_truncate_shared_text(str(cached_value), 500),
            hits=1,
        )
        cache_hit_summary = "Cache hit reused from shared sample memory.\n"
        cache_hit_summary += str(cached_value)
        return self._record_tool_calling(
            tool_call_request.tool_name,
            tool_call_request.args,
            cache_hit_summary,
            tool_call_request.tool_call_id,
        )

    def _store_cached_tool_call(
        self,
        tool_call_request: ToolCallRequest,
        tool_call_record: ToolCallingRecord,
    ) -> None:
        cache_key = self._cache_key_for_request(tool_call_request)
        if not cache_key or self.shared_sample_memory is None:
            return
        if not self._tool_result_is_cacheable(tool_call_record.result):
            return
        args_json = _safe_args_json(tool_call_request.args)
        summary = self._summarize_tool_record(tool_call_record)
        self.shared_sample_memory.tool_cache[cache_key] = CachedToolResult(
            tool_name=tool_call_request.tool_name,
            args_json=args_json,
            result=tool_call_record.result,
            summary=summary,
        )
        backend = self.shared_sample_memory.tool_cache_backend
        if backend is not None and getattr(backend, "enabled", False):
            backend.set(
                self._tool_cache_namespace(tool_call_request),
                self._tool_cache_payload(tool_call_request),
                tool_call_record.result,
            )

    def _summarize_tool_record(self, record: ToolCallingRecord) -> str:
        text = str(record.result or "").strip()
        if not text:
            return ""
        lowered = text.lower()
        if lowered.startswith(NOISY_TOOL_RESULT_PREFIXES):
            return ""
        preview_lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]
        if not preview_lines:
            return ""
        tool_name = record.tool_name.lower()
        preview = _truncate_shared_text(" | ".join(preview_lines[:3]), 260)

        if tool_name in {
            "ask_question_about_audio",
            "ask_question_about_image",
            "ask_question_about_video",
        }:
            return "Media evidence: " + preview
        if tool_name == "extract_audio_segment":
            return "Audio clip prepared: " + preview
        if tool_name in {
            "image_visual_evidence",
            "qwen_omni_image_evidence",
            "qwen_native_multimodal_preflight",
            "analyze_image_with_ollama",
            "ocr_image",
            "extract_image_text",
            "describe_image",
        }:
            return "Visual evidence: " + preview
        if tool_name == "qwen_omni_audio_evidence":
            return "Audio evidence: " + preview
        if tool_name == "qwen_omni_video_evidence":
            return "Video evidence: " + preview
        if tool_name in {
            "create_video_evidence_pack",
            "extract_video_frames",
            "create_video_contact_sheet",
        }:
            return "Video artifacts prepared: " + preview
        if tool_name in {"fetch_url_text", "fetch", "extract_document_content", "convert_to_markdown"}:
            return "Document evidence: " + preview
        if tool_name in {
            "web_search_evidence",
            "search_web_pages",
            "search_and_fetch_pages",
            "search_web_text",
        }:
            return "Candidate sources: " + preview
        if tool_name == "execute_code":
            return "Computed result: " + preview
        return "Reusable evidence: " + preview

    def _update_hash_caches(self, tool_call_request: ToolCallRequest) -> None:
        if self.shared_sample_memory is None:
            return
        for text_value in _extract_text_values(tool_call_request.args):
            if len(text_value) > 400 or "\n" in text_value:
                continue
            lowered = text_value.lower()
            digest = _stable_hash(text_value)
            if lowered.startswith(("http://", "https://")):
                self.shared_sample_memory.url_hash_cache[digest] = text_value
            elif lowered.startswith("/home/") or any(
                lowered.endswith(suffix)
                for suffix in (
                    ".png",
                    ".jpg",
                    ".jpeg",
                    ".gif",
                    ".wav",
                    ".mp3",
                    ".mp4",
                    ".pdf",
                    ".txt",
                )
            ):
                self.shared_sample_memory.media_hash_cache[digest] = text_value
            elif len(text_value.split()) >= 2:
                self.shared_sample_memory.query_hash_cache[digest] = text_value

    def _remember_request_intent(self, tool_call_request: ToolCallRequest) -> None:
        if self.shared_sample_memory is None:
            return
        for text_value in _extract_text_values(tool_call_request.args):
            lowered = text_value.lower()
            if tool_call_request.tool_name in SEARCH_TOOL_NAMES and len(text_value.split()) >= 2:
                self.shared_sample_memory.set_blackboard_key(
                    "last_query",
                    _truncate_shared_text(text_value, 180),
                )
            if tool_call_request.tool_name in {"search_official_pages", "resolve_official_domain"}:
                if len(text_value.split()) <= 10 and not lowered.startswith(("http://", "https://")):
                    self.shared_sample_memory.append_blackboard_list(
                        "resolved_entities",
                        _truncate_shared_text(text_value, 80),
                    )
            for domain in _extract_domain_candidates(text_value):
                self.shared_sample_memory.append_blackboard_list(
                    "official_domains",
                    domain,
                )

    def _make_search_interruption_record(
        self,
        tool_call_request: ToolCallRequest,
    ) -> ToolCallingRecord:
        official_domains = self.shared_sample_memory.get_blackboard_key(
            "official_domains", []
        )
        resolved_entities = self.shared_sample_memory.get_blackboard_key(
            "resolved_entities", []
        )
        guidance_lines = [
            "Search strategy halted because recent web lookups were low-yield.",
            "Do not continue broad web search.",
            "Narrow the next query using a named entity, exact clue, and an official or canonical domain.",
        ]
        if resolved_entities:
            guidance_lines.append(
                "Resolved entities: " + ", ".join(resolved_entities[-3:])
            )
        if official_domains:
            guidance_lines.append(
                "Known official domains: " + ", ".join(official_domains[-3:])
            )
        guidance_lines.append(
            "Prefer search_official_pages, search_web_pages_strict, resolve_official_domain, or fetch_url_text on a concrete canonical URL."
        )
        self.shared_sample_memory.append_blackboard_list(
            "failed_strategies",
            f"{tool_call_request.tool_name}:{_truncate_shared_text(str(tool_call_request.args), 120)}",
        )
        return self._record_tool_calling(
            tool_call_request.tool_name,
            tool_call_request.args,
            "\n".join(guidance_lines),
            tool_call_request.tool_call_id,
        )

    def _search_budget_query_text(
        self,
        tool_call_request: ToolCallRequest,
    ) -> str:
        values = [
            str(value).strip()
            for value in _extract_text_values(tool_call_request.args)
            if str(value).strip()
        ]
        return " | ".join(values) or str(tool_call_request.args or "")

    def _consume_search_budget_or_record(
        self,
        tool_call_request: ToolCallRequest,
    ) -> Optional[ToolCallingRecord]:
        if self.shared_sample_memory is None:
            return None
        if tool_call_request.tool_name not in SEARCH_BUDGET_TOOL_NAMES:
            return None

        query_text = self._search_budget_query_text(tool_call_request)
        allowed, reason = self.shared_sample_memory.consume_search_budget(
            tool_call_request.tool_name,
            query_text,
        )
        if allowed:
            self.shared_sample_memory.set_blackboard_key(
                "search_budget_state",
                self.shared_sample_memory.search_budget_summary(),
            )
            return None

        budget = self.shared_sample_memory.search_budget_summary()
        if reason == "duplicate_query":
            # Try to return cached result for duplicate query
            cache_key = self._cache_key_for_request(tool_call_request)
            cached_record = None
            if cache_key:
                cached = self.shared_sample_memory.tool_cache.get(cache_key)
                if cached is not None:
                    cached_result = cached.result if cached.result is not None else cached.summary
                    if cached_result:
                        cached.hits += 1
                        self.shared_sample_memory.tool_cache_hits += 1
                        cache_hit_summary = "Cache hit (duplicate query) reused from shared sample memory.\n"
                        if cached.result is not None:
                            cache_hit_summary += str(cached.result)
                        elif cached.summary:
                            cache_hit_summary += cached.summary
                        cached_record = self._record_tool_calling(
                            tool_call_request.tool_name,
                            tool_call_request.args,
                            cache_hit_summary,
                            tool_call_request.tool_call_id,
                        )
                else:
                    backend = self.shared_sample_memory.tool_cache_backend
                    if backend is not None and getattr(backend, "enabled", False):
                        namespace = self._tool_cache_namespace(tool_call_request)
                        payload = self._tool_cache_payload(tool_call_request)
                        cached_value = backend.get(namespace, payload)
                        if cached_value is not None:
                            val = cached_value.get("value") or cached_value
                            result_str = str(val) if val else ""
                            if result_str:
                                cached_record = self._record_tool_calling(
                                    tool_call_request.tool_name,
                                    tool_call_request.args,
                                    f"Cache hit (duplicate query) from persistent cache.\n{result_str[:500]}",
                                    tool_call_request.tool_call_id,
                                )
            if cached_record is not None:
                self.shared_sample_memory.set_blackboard_key("search_budget_state", budget)
                return cached_record
            # No cache found — fall through to blocking message
            message = (
                "BMEG search budget manager blocked this search because the "
                "same query has already been used in this sample. No cached result "
                "was found. Reuse existing evidence, fetch a concrete URL "
                "already discovered, or return a structured failed result naming "
                "the missing evidence."
            )
        else:
            message = (
                "BMEG search budget exhausted: this sample allows at most "
                f"{budget['total_budget']} web-search calls. Do not run more "
                "search tools. You may only inspect already discovered concrete "
                "URLs with fetch tools, use local evidence, or return a structured "
                "failed result naming the missing evidence."
            )
        message += f"\nSearch budget state: {json.dumps(budget, ensure_ascii=False)}"
        self.shared_sample_memory.set_blackboard_key("search_budget_state", budget)
        self.shared_sample_memory.append_blackboard_list(
            "failed_strategies",
            f"search_budget:{tool_call_request.tool_name}:{_truncate_shared_text(query_text, 120)}",
        )
        return self._record_tool_calling(
            tool_call_request.tool_name,
            tool_call_request.args,
            message,
            tool_call_request.tool_call_id,
        )

    def _parse_tool_yield_judge_response(
        self,
        content: str,
        fallback: ToolYieldDecision,
    ) -> ToolYieldDecision:
        raw = _extract_json_object_text(content)
        try:
            payload = json.loads(raw)
        except Exception:
            return fallback
        if not isinstance(payload, dict):
            return fallback

        low_yield = _coerce_optional_bool(payload.get("low_yield"))
        if low_yield is None:
            low_yield = fallback.low_yield
        has_new_evidence = _coerce_optional_bool(
            payload.get("has_new_evidence")
        )
        if has_new_evidence is None:
            has_new_evidence = not fallback.low_yield
        memory_worthy = _coerce_optional_bool(
            payload.get("memory_worthy")
        )
        if memory_worthy is None:
            memory_worthy = has_new_evidence and not low_yield
        reason = str(payload.get("reason") or fallback.reason).strip()
        if low_yield:
            memory_worthy = False
        return ToolYieldDecision(
            low_yield=low_yield or not has_new_evidence,
            memory_worthy=memory_worthy and has_new_evidence,
            reason=reason or fallback.reason,
            evidence_signature=fallback.evidence_signature,
        )

    def _judge_tool_result_yield(
        self,
        tool_call_request: ToolCallRequest,
        tool_call_record: ToolCallingRecord,
        route_state: ToolRouteState,
        *,
        cache_hit: bool = False,
    ) -> ToolYieldDecision:
        fallback = _rule_tool_yield_decision(
            tool_call_request.tool_name,
            tool_call_record.result,
            route_state,
            cache_hit=cache_hit,
        )
        if cache_hit or _classify_tool_family(tool_call_request.tool_name) == "finalize":
            return fallback

        payload, success = _unwrap_tool_payload(tool_call_record.result)
        result_text = str(payload if payload is not None else tool_call_record.result or "").strip()
        if not result_text or success is False:
            return fallback

        # Only use LLM judge for the first 3 tool calls per route;
        # subsequent calls use the faster rule-based fallback.
        call_count = len(route_state.recent_results) + 1
        if call_count > 3:
            return fallback

        task_content = ""
        additional_info = ""
        evidence_context = ""
        if self.shared_sample_memory is not None:
            task_content = self.shared_sample_memory.get_blackboard_key(
                "sample_task_content",
                "",
            )
            additional_info = self.shared_sample_memory.get_blackboard_key(
                "sample_additional_info",
                "",
            )
            evidence_context = "\n".join(
                self.shared_sample_memory.evidence_entries[-5:]
            )

        prompt_messages: List[OpenAIMessage] = [
            {
                "role": "system",
                "content": (
                    "You are a tool-result quality judge for an agentic worker. "
                    "Decide whether the latest tool result provides concrete, reusable, "
                    "new evidence for the current subtask. Be strict about novelty: "
                    "repeated, vague, failed, empty, or no-answer outputs are low-yield. "
                    "Do not solve the task. Return only JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Current overall task:\n"
                    f"{_truncate_shared_text(task_content, 700)}\n\n"
                    "Additional info:\n"
                    f"{_truncate_shared_text(additional_info, 600)}\n\n"
                    "Existing useful memory evidence:\n"
                    f"{_truncate_shared_text(evidence_context, 900)}\n\n"
                    "Recent low-yield results on this same route:\n"
                    f"{json.dumps(route_state.recent_results[-3:], ensure_ascii=False)}\n\n"
                    "Tool call:\n"
                    f"name={tool_call_request.tool_name}\n"
                    f"args={_truncate_shared_text(_safe_args_json(tool_call_request.args), 700)}\n\n"
                    "Tool result:\n"
                    f"{_truncate_shared_text(result_text, 1800)}\n\n"
                    "Return JSON with exactly these fields:\n"
                    "- low_yield: boolean, true if the result has no clear new evidence or the route should change\n"
                    "- has_new_evidence: boolean, true only if it adds concrete reusable evidence not already in memory\n"
                    "- memory_worthy: boolean, true only if this should be written to shared memory/cache\n"
                    "- reason: short string\n"
                ),
            },
        ]
        try:
            prompt_tokens = self.model_backend.token_counter.count_tokens_from_messages(
                prompt_messages
            )
            response = self._get_model_response(
                prompt_messages,
                prompt_tokens,
                response_format=None,
                tool_schemas=[],
            )
            _ensure_output_messages(response)
            content = response.output_messages[0].content or ""
            return self._parse_tool_yield_judge_response(content, fallback)
        except Exception as exc:
            logger.warning("Tool-yield LLM judge failed; using fallback: %s", exc)
            return fallback

    async def _ajudge_tool_result_yield(
        self,
        tool_call_request: ToolCallRequest,
        tool_call_record: ToolCallingRecord,
        route_state: ToolRouteState,
        *,
        cache_hit: bool = False,
    ) -> ToolYieldDecision:
        fallback = _rule_tool_yield_decision(
            tool_call_request.tool_name,
            tool_call_record.result,
            route_state,
            cache_hit=cache_hit,
        )
        if cache_hit or _classify_tool_family(tool_call_request.tool_name) == "finalize":
            return fallback

        payload, success = _unwrap_tool_payload(tool_call_record.result)
        result_text = str(payload if payload is not None else tool_call_record.result or "").strip()
        if not result_text or success is False:
            return fallback

        task_content = ""
        additional_info = ""
        evidence_context = ""
        if self.shared_sample_memory is not None:
            task_content = self.shared_sample_memory.get_blackboard_key(
                "sample_task_content",
                "",
            )
            additional_info = self.shared_sample_memory.get_blackboard_key(
                "sample_additional_info",
                "",
            )
            evidence_context = "\n".join(
                self.shared_sample_memory.evidence_entries[-5:]
            )

        prompt_messages: List[OpenAIMessage] = [
            {
                "role": "system",
                "content": (
                    "You are a tool-result quality judge for an agentic worker. "
                    "Decide whether the latest tool result provides concrete, reusable, "
                    "new evidence for the current subtask. Be strict about novelty: "
                    "repeated, vague, failed, empty, or no-answer outputs are low-yield. "
                    "Do not solve the task. Return only JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Current overall task:\n"
                    f"{_truncate_shared_text(task_content, 700)}\n\n"
                    "Additional info:\n"
                    f"{_truncate_shared_text(additional_info, 600)}\n\n"
                    "Existing useful memory evidence:\n"
                    f"{_truncate_shared_text(evidence_context, 900)}\n\n"
                    "Recent low-yield results on this same route:\n"
                    f"{json.dumps(route_state.recent_results[-3:], ensure_ascii=False)}\n\n"
                    "Tool call:\n"
                    f"name={tool_call_request.tool_name}\n"
                    f"args={_truncate_shared_text(_safe_args_json(tool_call_request.args), 700)}\n\n"
                    "Tool result:\n"
                    f"{_truncate_shared_text(result_text, 1800)}\n\n"
                    "Return JSON with exactly these fields:\n"
                    "- low_yield: boolean, true if the result has no clear new evidence or the route should change\n"
                    "- has_new_evidence: boolean, true only if it adds concrete reusable evidence not already in memory\n"
                    "- memory_worthy: boolean, true only if this should be written to shared memory/cache\n"
                    "- reason: short string\n"
                ),
            },
        ]
        try:
            prompt_tokens = self.model_backend.token_counter.count_tokens_from_messages(
                prompt_messages
            )
            response = await self._aget_model_response(
                prompt_messages,
                prompt_tokens,
                response_format=None,
                tool_schemas=[],
            )
            _ensure_output_messages(response)
            content = response.output_messages[0].content or ""
            return self._parse_tool_yield_judge_response(content, fallback)
        except Exception as exc:
            logger.warning("Async tool-yield LLM judge failed; using fallback: %s", exc)
            return fallback

    def _maybe_remember_tool_record(
        self,
        tool_call_request: ToolCallRequest,
        tool_call_record: ToolCallingRecord,
        decision: ToolYieldDecision,
    ) -> None:
        self._store_cached_tool_call(tool_call_request, tool_call_record)
        if decision.memory_worthy:
            self._remember_tool_record(tool_call_record, tool_call_request)
            return
        self._update_search_stagnation(
            tool_call_request,
            tool_call_record,
            added_evidence=False,
        )

    def _should_interrupt_broad_search(
        self,
        tool_call_request: ToolCallRequest,
    ) -> bool:
        if self.shared_sample_memory is None:
            return False
        if tool_call_request.tool_name not in BROAD_SEARCH_TOOL_NAMES:
            return False
        if _request_has_domain_constraint(tool_call_request):
            return False
        stagnation_count = int(
            self.shared_sample_memory.get_blackboard_key(
                "search_stagnation_count", 0
            )
            or 0
        )
        return stagnation_count >= SEARCH_STAGNATION_LIMIT

    def _update_search_stagnation(
        self,
        tool_call_request: ToolCallRequest,
        tool_call_record: ToolCallingRecord,
        *,
        added_evidence: bool,
    ) -> None:
        if self.shared_sample_memory is None:
            return
        if tool_call_request.tool_name not in SEARCH_TOOL_NAMES:
            return

        query_text = self.shared_sample_memory.get_blackboard_key("last_query", "")
        result_text = str(tool_call_record.result or "")
        is_low_signal = _result_is_low_signal(result_text) or not added_evidence
        if is_low_signal:
            current = self.shared_sample_memory.increment_blackboard_counter(
                "search_stagnation_count"
            )
            if query_text:
                self.shared_sample_memory.append_blackboard_list(
                    "failed_queries",
                    query_text,
                )
            if current >= SEARCH_STAGNATION_LIMIT:
                self.shared_sample_memory.add_scratchpad(
                    "Search stagnation detected. Stop broad search and narrow the query with named entities plus official domains."
                )
            return

        self.shared_sample_memory.reset_blackboard_counter("search_stagnation_count")

    def _native_multimodal_cache_payload(
        self,
        input_message: BaseMessage,
    ) -> Dict[str, Any]:
        return {
            "agent_target": self._skill_target,
            "task": input_message.content,
            "config_model": (
                self._native_multimodal_config.model_name
                if self._native_multimodal_config is not None
                else None
            ),
        }

    def _run_native_multimodal_preflight(
        self,
        input_message: BaseMessage,
    ) -> tuple[Optional[Dict[str, Any]], Optional[ToolCallingRecord]]:
        if self._native_multimodal_config is None:
            return None, None
        if self._skill_target not in {
            "image_visual_ocr_agent",
            "audio_agent",
            "video_agent",
        }:
            return None, None

        namespace = "native_multimodal"
        payload = self._native_multimodal_cache_payload(input_message)
        backend = (
            self.shared_sample_memory.tool_cache_backend
            if self.shared_sample_memory is not None
            else None
        )
        result: Optional[Dict[str, Any]] = None
        if backend is not None and getattr(backend, "enabled", False):
            cached = backend.get(namespace, payload)
            if isinstance(cached, dict) and self._tool_result_is_cacheable(cached):
                result = cached
                self.shared_sample_memory.tool_cache_hits += 1

        if result is None:
            result = analyze_local_media_for_task(
                input_message.content,
                target=self._skill_target,
                config=self._native_multimodal_config,
            )
            if result is None:
                return None, None
            if self.shared_sample_memory is not None:
                self.shared_sample_memory.tool_cache_misses += 1
            if (
                backend is not None
                and getattr(backend, "enabled", False)
                and self._tool_result_is_cacheable(result)
            ):
                backend.set(namespace, payload, result)

        result_text = json.dumps(result, ensure_ascii=False, indent=2, default=str)
        record = self._record_tool_calling(
            "native_multimodal_preflight",
            {
                "agent_target": self._skill_target,
            },
            result_text,
            f"native_multimodal_preflight_{_stable_hash(input_message.content)[:12]}",
        )
        self._remember_tool_record(record)
        if self.shared_sample_memory is not None:
            raw_obs = result.get("raw_observation")
            if raw_obs:
                self.shared_sample_memory.append_blackboard_list(
                    "local_clues",
                    _truncate_shared_text(str(raw_obs), 140),
                )
        return result, record

    async def _arun_native_multimodal_preflight(
        self,
        input_message: BaseMessage,
    ) -> tuple[Optional[Dict[str, Any]], Optional[ToolCallingRecord]]:
        return await asyncio.to_thread(
            self._run_native_multimodal_preflight,
            input_message,
        )

    def _native_preflight_response(
        self,
        payload: Dict[str, Any],
        record: Optional[ToolCallingRecord],
    ) -> ChatAgentResponse:
        content_text = _coerce_tool_result_to_evidence_content(payload)
        content = json.dumps(
            {
                "content": content_text,
                "failed": False,
            },
            ensure_ascii=False,
        )
        message = BaseMessage.make_assistant_message(
            role_name=self.role_name,
            content=content,
        )
        self._record_final_output([message])
        return ChatAgentResponse(
            msgs=[message],
            terminated=self.terminated,
            info={
                "tool_calls": [record] if record is not None else [],
                "num_tokens": 0,
                "termination_reasons": [],
                "native_multimodal_preflight": True,
            },
        )

    def _run_web_search_preflight(
        self,
        input_message: BaseMessage,
    ) -> tuple[Optional[Any], Optional[ToolCallingRecord]]:
        """Run the primary web evidence tool directly for web workers.

        The web worker's first model turn can be expensive because it sees a
        large tool schema set. For OmniGAIA-style web subtasks, the preferred
        first action is already `web_search_evidence`, so run it directly and
        let the regular agent loop handle fallback only when it fails to return
        reusable evidence.
        """
        if self._skill_target != "web_agent":
            return None, None

        if os.environ.get("OWL_DISABLE_WEB_SEARCH_PREFLIGHT", "").lower() in {
            "1",
            "true",
            "yes",
        }:
            return None, None

        tool_name = "web_search_evidence"
        tool = self._full_internal_tools.get(tool_name) or self._internal_tools.get(
            tool_name
        )
        if tool is None:
            return None, None

        args: Dict[str, Any] = {
            "question": input_message.content,
            "max_queries": int(os.environ.get("OWL_WEB_PREFLIGHT_MAX_QUERIES", "2")),
            "max_sources": int(os.environ.get("OWL_WEB_PREFLIGHT_MAX_SOURCES", "3")),
            "max_hops": int(os.environ.get("OWL_WEB_PREFLIGHT_MAX_HOPS", "1")),
        }
        logger.info(
            "Web agent preflight calling %s for task: %s",
            tool_name,
            _truncate_shared_text(input_message.content, 160),
        )
        try:
            result = tool(**args)
        except Exception as exc:
            logger.warning("Web agent preflight failed; falling back: %s", exc)
            result = json.dumps(
                {
                    "raw_observation": "",
                    "missing_facts": ["web_search_evidence preflight failed"],
                    "evidence_status": "failed",
                    "can_finalize": False,
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                },
                ensure_ascii=False,
            )

        record = self._record_tool_calling(
            tool_name,
            args,
            result,
            f"web_search_preflight_{_stable_hash(input_message.content)[:12]}",
        )
        if _has_reusable_web_tool_result(self._skill_target, tool_name, result):
            self._remember_tool_record(record)
            logger.info("Web agent preflight returned reusable evidence.")
            return result, record

        logger.info("Web agent preflight did not return reusable evidence; falling back.")
        return None, record

    async def _arun_web_search_preflight(
        self,
        input_message: BaseMessage,
    ) -> tuple[Optional[Any], Optional[ToolCallingRecord]]:
        return await asyncio.to_thread(
            self._run_web_search_preflight,
            input_message,
        )

    def _media_tool_result_response(
        self,
        record: ToolCallingRecord,
    ) -> ChatAgentResponse:
        content_text = _coerce_tool_result_to_evidence_content(record.result)
        content = json.dumps(
            {
                "content": content_text,
                "failed": False,
            },
            ensure_ascii=False,
        )
        message = BaseMessage.make_assistant_message(
            role_name=self.role_name,
            content=content,
        )
        self._record_final_output([message])
        return ChatAgentResponse(
            msgs=[message],
            terminated=self.terminated,
            info={
                "tool_calls": [record],
                "num_tokens": 0,
                "termination_reasons": [],
                "media_tool_short_circuit": True,
            },
        )

    def _web_tool_result_response(
        self,
        record: ToolCallingRecord,
    ) -> ChatAgentResponse:
        content_text = _coerce_tool_result_to_evidence_content(record.result)
        content = json.dumps(
            {
                "content": content_text,
                "failed": False,
            },
            ensure_ascii=False,
        )
        message = BaseMessage.make_assistant_message(
            role_name=self.role_name,
            content=content,
        )
        self._record_final_output([message])
        return ChatAgentResponse(
            msgs=[message],
            terminated=self.terminated,
            info={
                "tool_calls": [record],
                "num_tokens": 0,
                "termination_reasons": [],
                "web_tool_short_circuit": True,
            },
        )

    def _reusable_tool_result_response(
        self,
        tool_call_request: ToolCallRequest,
        tool_call_record: ToolCallingRecord,
    ) -> Optional[ChatAgentResponse]:
        if _has_reusable_media_tool_result(
            self._skill_target,
            tool_call_request.tool_name,
            tool_call_record.result,
        ):
            self._store_cached_tool_call(
                tool_call_request,
                tool_call_record,
            )
            self._remember_tool_record(
                tool_call_record,
                tool_call_request,
            )
            return self._media_tool_result_response(tool_call_record)
        if _has_reusable_web_tool_result(
            self._skill_target,
            tool_call_request.tool_name,
            tool_call_record.result,
        ):
            self._store_cached_tool_call(
                tool_call_request,
                tool_call_record,
            )
            self._remember_tool_record(
                tool_call_record,
                tool_call_request,
            )
            return self._web_tool_result_response(tool_call_record)
        return None

    def _remember_tool_record(
        self,
        record: ToolCallingRecord,
        tool_call_request: Optional[ToolCallRequest] = None,
    ) -> None:
        if self.shared_sample_memory is None:
            return
        summary = self._summarize_tool_record(record)
        if not summary:
            return
        added_evidence = self.shared_sample_memory.add_evidence(summary)
        self.shared_sample_memory.tool_call_count += 1

        # Classify result type for ToolEvidenceSummary
        tool_name = record.tool_name.lower()
        if tool_name in {
            "ask_question_about_audio",
            "ask_question_about_image",
            "ask_question_about_video",
            "create_video_evidence_pack",
            "extract_video_frames",
            "create_video_contact_sheet",
            "extract_audio_segment",
        }:
            result_type = "media_path"
        elif tool_name in {
            "web_search_evidence",
            "search_web_pages",
            "search_and_fetch_pages",
            "search_web_text",
        }:
            result_type = "search_results"
        elif tool_name == "execute_code":
            result_type = "computed_value"
        else:
            result_type = "text_evidence"

        if self.shared_sample_memory.runtime_options.get("enable_evidence_memory"):
            self.shared_sample_memory.evidence_memory.add_claim(
                task_id=str(self.shared_sample_memory.context_id or ""),
                source=record.tool_name,
                modality=result_type,
                claim=summary,
                confidence=0.7 if added_evidence else 0.5,
                metadata={
                    "args": record.args,
                    "cacheable": self._is_cacheable_tool(record.tool_name),
                },
            )

        import time as _time
        self.shared_sample_memory.tool_evidence_summaries.append(
            ToolEvidenceSummary(
                tool_name=record.tool_name,
                query=str(record.args)[:120] if record.args else "",
                result_type=result_type,
                key_findings=summary[:200],
                timestamp=_time.time(),
            )
        )

        if any(
            marker in record.tool_name.lower()
            for marker in ("search", "fetch", "extract", "ask_question_about_")
        ):
            self.shared_sample_memory.add_scratchpad(
                "Latest reusable result: " + summary
            )
        if result_type in {"media_path", "text_evidence"} and any(
            marker in record.tool_name.lower()
            for marker in (
                "ask_question_about_",
                "create_video_evidence_pack",
                "extract_video_frames",
                "create_video_contact_sheet",
                "extract_audio_segment",
                "extract_document_content",
            )
        ):
            self.shared_sample_memory.append_blackboard_list(
                "local_clues",
                _truncate_shared_text(summary, 140),
            )
        if tool_call_request is not None:
            self._update_search_stagnation(
                tool_call_request,
                record,
                added_evidence=added_evidence,
            )
    
    
    @retry(
        openai.APIConnectionError,
        tries=2,
        delay=1,
        backoff=2,
        max_delay=5,
    )
    def step(
        self,
        input_message: Union[BaseMessage, str],
        response_format: Optional[Type[BaseModel]] = None,
        max_tool_calls: int = 15,
        tool_call_based_structured_output: Optional[bool] = True,
    ) -> ChatAgentResponse:
        
        if isinstance(input_message, str):
            input_message = BaseMessage.make_user_message(
                role_name="User", content=input_message
            )

        self._refresh_tool_pool_snapshot()
        self._refresh_skill_routes(input_message)
        preserve_tools: Dict[str, FunctionTool] = {}
        self._internal_tools = dict(self._full_internal_tools)

        if tool_call_based_structured_output and response_format:
            schema_json = get_pydantic_object_schema(response_format)
            func_str = json_to_function_code(schema_json)
            func_callable = func_string_to_callable(func_str)
            preserve_tools[
                self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
            ] = FunctionTool(func_callable)

        self._activate_relevant_tool_subset(
            input_message,
            preserve_tools=preserve_tools,
        )
        input_message = self._augment_input_with_shared_context(input_message)

        # Add user input to memory
        self.update_memory(input_message, OpenAIBackendRole.USER)

        tool_call_records: List[ToolCallingRecord] = []
        external_tool_call_requests: Optional[List[ToolCallRequest]] = None
        structured_output_hint_count = 0
        tool_route_states: Dict[tuple[str, str], ToolRouteState] = {}
        native_payload, native_record = self._run_native_multimodal_preflight(
            input_message
        )
        if native_record is not None:
            tool_call_records.append(native_record)
        if native_payload is not None and has_reusable_native_evidence(native_payload):
            return self._native_preflight_response(native_payload, native_record)

        web_payload, web_record = self._run_web_search_preflight(input_message)
        if web_record is not None:
            tool_call_records.append(web_record)
        if web_payload is not None and web_record is not None:
            return self._web_tool_result_response(web_record)

        while True:
            is_tool_call_limit_reached = False
            try:
                openai_messages, num_tokens = self.memory.get_context()
            except RuntimeError as e:
                return self._step_token_exceed(
                    e.args[1], tool_call_records, "max_tokens_exceeded"
                )
            full_tool_schemas = self._get_full_tool_schemas()
            openai_messages, num_tokens = self._maybe_compact_context(
                openai_messages,
                num_tokens,
                full_tool_schemas,
            )
            # Get response from model backend
            response = self._get_model_response(
                openai_messages,
                num_tokens,
                None if tool_call_based_structured_output else response_format,
                full_tool_schemas,
            )

            if self.single_iteration:
                break

            if tool_call_requests := response.tool_call_requests:
                # Process all tool calls
                for tool_call_request in tool_call_requests:
                    if tool_call_request.tool_name in self._external_tool_schemas:
                        if external_tool_call_requests is None:
                            external_tool_call_requests = []
                        external_tool_call_requests.append(tool_call_request)
                    else:
                        self._remember_request_intent(tool_call_request)
                        blocked_record = _make_blocked_tool_route_record(
                            self,
                            tool_route_states,
                            tool_call_request,
                        )
                        if blocked_record is not None:
                            tool_call_records.append(blocked_record)
                            if len(tool_call_records) > max_tool_calls:
                                is_tool_call_limit_reached = True
                                break
                            continue
                        if self._should_interrupt_broad_search(tool_call_request):
                            interruption_record = self._make_search_interruption_record(
                                tool_call_request
                            )
                            tool_call_records.append(interruption_record)
                            continue
                        cached_record = self._lookup_cached_tool_call(
                            tool_call_request
                        )
                        if cached_record is not None:
                            tool_call_records.append(cached_record)
                            cache_decision = ToolYieldDecision(
                                low_yield=True,
                                memory_worthy=False,
                                reason="cache hit with no new tool evidence",
                                evidence_signature=_extract_evidence_signature(
                                    cached_record.result
                                ),
                            )
                            _update_tool_route_state(
                                tool_route_states,
                                tool_call_request,
                                cached_record,
                                yield_decision=cache_decision,
                            )
                            self._update_hash_caches(tool_call_request)
                            self._update_search_stagnation(
                                tool_call_request,
                                cached_record,
                                added_evidence=False,
                            )
                            continue
                        self._update_hash_caches(tool_call_request)
                        duplicate_record = _find_duplicate_tool_record(
                            tool_call_records,
                            tool_call_request,
                        )
                        if duplicate_record is not None:
                            duplicate_count = _count_duplicate_tool_calls(
                                tool_call_records,
                                tool_call_request,
                            )
                            if duplicate_count >= MAX_REPEATED_TOOL_CALLS:
                                route_state = _mark_exact_duplicate_route_blocked(
                                    tool_route_states,
                                    tool_call_request,
                                    duplicate_record,
                                )
                                tool_call_records.append(
                                    _make_tool_stagnation_record(
                                        self,
                                        tool_call_request,
                                        route_state.block_reason,
                                        route_state,
                                    )
                                )
                                if len(tool_call_records) > max_tool_calls:
                                    is_tool_call_limit_reached = True
                                    break
                                continue
                            duplicate_result = (
                                "Duplicate tool call skipped. This exact request "
                                "has already been tried; do not assume the previous "
                                "result is sufficient. Change strategy if it did "
                                "not answer the subtask.\n"
                                f"Previous result: {duplicate_record.result}"
                            )
                            duplicate_tool_record = self._record_tool_calling(
                                tool_call_request.tool_name,
                                tool_call_request.args,
                                duplicate_result,
                                tool_call_request.tool_call_id,
                            )
                            tool_call_records.append(duplicate_tool_record)
                            _update_tool_route_state(
                                tool_route_states,
                                tool_call_request,
                                duplicate_tool_record,
                                cache_hit=True,
                            )
                            continue
                        _proxy_on()
                        try:
                            tool_call_record = self._execute_tool(tool_call_request)
                        finally:
                            _proxy_off()
                        tool_call_records.append(tool_call_record)
                        short_circuit_response = (
                            self._reusable_tool_result_response(
                                tool_call_request,
                                tool_call_record,
                            )
                        )
                        if short_circuit_response is not None:
                            return short_circuit_response
                        route_state = _get_tool_route_state(
                            tool_route_states,
                            tool_call_request,
                        )
                        yield_decision = self._judge_tool_result_yield(
                            tool_call_request,
                            tool_call_record,
                            route_state,
                        )
                        _update_tool_route_state(
                            tool_route_states,
                            tool_call_request,
                            tool_call_record,
                            yield_decision=yield_decision,
                        )
                        self._maybe_remember_tool_record(
                            tool_call_request,
                            tool_call_record,
                            yield_decision,
                        )
                        if len(tool_call_records) > max_tool_calls:
                            is_tool_call_limit_reached = True
                            break

                # If we found external tool calls or reached the limit, break the loop
                if external_tool_call_requests or is_tool_call_limit_reached:
                    break

                # For tool_call_based_structured_output, check if we need to
                # add the output schema after all tool calls are done but
                # before the final response
                if tool_call_based_structured_output and response_format:
                    # Determine if we need to update with structured output
                    # Check if all tool calls are not for the special
                    # structured output
                    if all(
                        record.tool_name
                        != self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records
                    ):
                        # Continue the loop to get a structured response
                        if not self.single_iteration:
                            continue

                if self.single_iteration:
                    break

                # If we're still here, continue the loop
                continue

            # If tool_call_based_structured_output and we have a response_format
            # but no tool calls were made for the structured output, we need to continue
            if (tool_call_based_structured_output and response_format and 
                not any(record.tool_name == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records) and
                not self.single_iteration):
                if structured_output_hint_count >= MAX_STRUCTURED_OUTPUT_HINTS:
                    _ensure_output_messages(response)
                    break
                # add information to inform agent that it should use tool to structure the output
                hint_message = BaseMessage.make_user_message(
                    role_name="User",
                    content=f"Please invoke the function {self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT} to structure your output."
                )
                structured_output_hint_count += 1
                self.update_memory(hint_message, OpenAIBackendRole.USER)
                continue
                
            break

        _ensure_output_messages(response)

        # If using tool_call_based_structured_output and response_format is
        # provided, update the message content with the structured result
        if tool_call_based_structured_output and response_format:
            # Go through tool calls and process any special structured output
            # calls
            for record in tool_call_records:
                if (
                    record.tool_name
                    == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                ):
                    # Update all output messages with the structured output
                    # result
                    for message in response.output_messages:
                        message.content = _serialize_structured_tool_result(
                            record.result
                        )
                    break
        # If not using tool call based structured output, format the response
        # if needed
        else:
            self._format_response_if_needed(response, response_format)
            
        self._record_final_output(response.output_messages)
        
        if is_tool_call_limit_reached:
            salvaged_answer = _extract_tool_limit_final_answer(tool_call_records)
            tool_call_msgs = []
            useful_results = _summarize_useful_tool_results(tool_call_records)
            for tool_call in tool_call_records:
                
                result = str(tool_call.result)
                # if result is too long, truncate it
                max_result_length = 4000
                if len(result) > max_result_length:
                    result = result[:max_result_length] + "..." + f" (truncated, total length: {len(result)})"
                
                tool_call_msgs.append({
                    "function": tool_call.tool_name,
                    "args": tool_call.args,
                    "result": result
                })
            debug_content = f"""
The tool call limit has been reached. Here is the tool calling history so far:
{json.dumps(tool_call_msgs, indent=2)}

Please try other ways to get the information.
"""
            _ensure_output_messages(response)
            failed = not useful_results and not salvaged_answer
            if salvaged_answer:
                response.output_messages[0].content = json.dumps(
                    {
                        "content": salvaged_answer,
                        "failed": False,
                    }
                )
            elif useful_results:
                debug_content = (
                    "Tool call limit was reached after repeated or low-yield tool usage. "
                    "Use the strongest evidence gathered so far and continue the workflow.\n"
                    + "\n".join(useful_results)
                )
                response.output_messages[0].content = f"""
{{
    "content": "{debug_content}",
    "failed": {str(failed).lower()}
}}
"""
            else:
                response.output_messages[0].content = f"""
{{
    "content": "{debug_content}",
    "failed": {str(failed).lower()}
}}
"""

            return self._convert_to_chatagent_response(
                response, tool_call_records, num_tokens, external_tool_call_requests
            )
        
        return self._convert_to_chatagent_response(
            response, tool_call_records, num_tokens, external_tool_call_requests
        )
    
    
    async def astep(
        self,
        input_message: Union[BaseMessage, str],
        response_format: Optional[Type[BaseModel]] = None,
        max_tool_calls: int = 15,
        tool_call_based_structured_output: Optional[bool] = True,
    ) -> ChatAgentResponse:
        r"""Performs a single step in the chat session by generating a response
        to the input message. This agent step can call async function calls.

        Args:
            input_message (Union[BaseMessage, str]): The input message to the
                agent. For BaseMessage input, its `role` field that specifies
                the role at backend may be either `user` or `assistant` but it
                will be set to `user` anyway since for the self agent any
                incoming message is external. For str input, the `role_name`
                would be `User`.
            response_format (Optional[Type[BaseModel]], optional): A pydantic
                model class that includes value types and field descriptions
                used to generate a structured response by LLM. This schema
                helps in defining the expected output format. (default:
                :obj:`None`)
            max_tool_calls (int, optional): Maximum number of tool calls allowed
                before interrupting the process. (default: :obj:`15`)
            tool_call_based_structured_output (Optional[bool], optional): If
                True, uses tool calls to implement structured output. This
                approach treats the output schema as a special tool. (default:
                :obj:`False`)

        Returns:
            ChatAgentResponse: A struct containing the output messages,
                a boolean indicating whether the chat session has terminated,
                and information about the chat session.
        """
        if isinstance(input_message, str):
            input_message = BaseMessage.make_user_message(
                role_name="User", content=input_message
            )

        self._refresh_tool_pool_snapshot()
        self._refresh_skill_routes(input_message)
        preserve_tools: Dict[str, FunctionTool] = {}
        self._internal_tools = dict(self._full_internal_tools)

        if tool_call_based_structured_output and response_format:
            schema_json = get_pydantic_object_schema(response_format)
            func_str = json_to_function_code(schema_json)
            func_callable = func_string_to_callable(func_str)
            preserve_tools[
                self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
            ] = FunctionTool(func_callable)

        self._activate_relevant_tool_subset(
            input_message,
            preserve_tools=preserve_tools,
        )
        input_message = self._augment_input_with_shared_context(input_message)
        self.update_memory(input_message, OpenAIBackendRole.USER)

        tool_call_records: List[ToolCallingRecord] = []
        external_tool_call_requests: Optional[List[ToolCallRequest]] = None
        structured_output_hint_count = 0
        tool_route_states: Dict[tuple[str, str], ToolRouteState] = {}
        native_payload, native_record = await self._arun_native_multimodal_preflight(
            input_message
        )
        if native_record is not None:
            tool_call_records.append(native_record)
        if native_payload is not None and has_reusable_native_evidence(native_payload):
            return self._native_preflight_response(native_payload, native_record)

        web_payload, web_record = await self._arun_web_search_preflight(
            input_message
        )
        if web_record is not None:
            tool_call_records.append(web_record)
        if web_payload is not None and web_record is not None:
            return self._web_tool_result_response(web_record)
        
        while True:
            is_tool_call_limit_reached = False
            try:
                openai_messages, num_tokens = self.memory.get_context()
            except RuntimeError as e:
                return self._step_token_exceed(
                    e.args[1], tool_call_records, "max_tokens_exceeded"
                )

            full_tool_schemas = self._get_full_tool_schemas()
            openai_messages, num_tokens = await self._maybe_acompact_context(
                openai_messages,
                num_tokens,
                full_tool_schemas,
            )

            response = await self._aget_model_response(
                openai_messages,
                num_tokens,
                None if tool_call_based_structured_output else response_format,
                full_tool_schemas,
            )

            if self.single_iteration:
                break

            if tool_call_requests := response.tool_call_requests:
                # Process all tool calls
                for tool_call_request in tool_call_requests:
                    if tool_call_request.tool_name in self._external_tool_schemas:
                        if external_tool_call_requests is None:
                            external_tool_call_requests = []
                        external_tool_call_requests.append(tool_call_request)
                    else:
                        self._remember_request_intent(tool_call_request)
                        blocked_record = _make_blocked_tool_route_record(
                            self,
                            tool_route_states,
                            tool_call_request,
                        )
                        if blocked_record is not None:
                            tool_call_records.append(blocked_record)
                            if len(tool_call_records) > max_tool_calls:
                                is_tool_call_limit_reached = True
                                break
                            continue
                        if self._should_interrupt_broad_search(tool_call_request):
                            interruption_record = self._make_search_interruption_record(
                                tool_call_request
                            )
                            tool_call_records.append(interruption_record)
                            continue
                        cached_record = self._lookup_cached_tool_call(
                            tool_call_request
                        )
                        if cached_record is not None:
                            tool_call_records.append(cached_record)
                            cache_decision = ToolYieldDecision(
                                low_yield=True,
                                memory_worthy=False,
                                reason="cache hit with no new tool evidence",
                                evidence_signature=_extract_evidence_signature(
                                    cached_record.result
                                ),
                            )
                            _update_tool_route_state(
                                tool_route_states,
                                tool_call_request,
                                cached_record,
                                yield_decision=cache_decision,
                            )
                            self._update_hash_caches(tool_call_request)
                            self._update_search_stagnation(
                                tool_call_request,
                                cached_record,
                                added_evidence=False,
                            )
                            continue
                        self._update_hash_caches(tool_call_request)
                        duplicate_record = _find_duplicate_tool_record(
                            tool_call_records,
                            tool_call_request,
                        )
                        if duplicate_record is not None:
                            duplicate_count = _count_duplicate_tool_calls(
                                tool_call_records,
                                tool_call_request,
                            )
                            if duplicate_count >= MAX_REPEATED_TOOL_CALLS:
                                route_state = _mark_exact_duplicate_route_blocked(
                                    tool_route_states,
                                    tool_call_request,
                                    duplicate_record,
                                )
                                tool_call_records.append(
                                    _make_tool_stagnation_record(
                                        self,
                                        tool_call_request,
                                        route_state.block_reason,
                                        route_state,
                                    )
                                )
                                if len(tool_call_records) > max_tool_calls:
                                    is_tool_call_limit_reached = True
                                    break
                                continue
                            duplicate_result = (
                                "Duplicate tool call skipped. This exact request "
                                "has already been tried; do not assume the previous "
                                "result is sufficient. Change strategy if it did "
                                "not answer the subtask.\n"
                                f"Previous result: {duplicate_record.result}"
                            )
                            duplicate_tool_record = self._record_tool_calling(
                                tool_call_request.tool_name,
                                tool_call_request.args,
                                duplicate_result,
                                tool_call_request.tool_call_id,
                            )
                            tool_call_records.append(duplicate_tool_record)
                            _update_tool_route_state(
                                tool_route_states,
                                tool_call_request,
                                duplicate_tool_record,
                                cache_hit=True,
                            )
                            continue
                        budget_record = self._consume_search_budget_or_record(
                            tool_call_request
                        )
                        if budget_record is not None:
                            tool_call_records.append(budget_record)
                            self._update_search_stagnation(
                                tool_call_request,
                                budget_record,
                                added_evidence=False,
                            )
                            if len(tool_call_records) > max_tool_calls:
                                is_tool_call_limit_reached = True
                                break
                            continue
                        _proxy_on()
                        try:
                            tool_call_record = await self._aexecute_tool(tool_call_request)
                        finally:
                            _proxy_off()
                        tool_call_records.append(tool_call_record)
                        short_circuit_response = (
                            self._reusable_tool_result_response(
                                tool_call_request,
                                tool_call_record,
                            )
                        )
                        if short_circuit_response is not None:
                            return short_circuit_response
                        route_state = _get_tool_route_state(
                            tool_route_states,
                            tool_call_request,
                        )
                        yield_decision = await self._ajudge_tool_result_yield(
                            tool_call_request,
                            tool_call_record,
                            route_state,
                        )
                        _update_tool_route_state(
                            tool_route_states,
                            tool_call_request,
                            tool_call_record,
                            yield_decision=yield_decision,
                        )
                        self._maybe_remember_tool_record(
                            tool_call_request,
                            tool_call_record,
                            yield_decision,
                        )
                        if len(tool_call_records) > max_tool_calls:
                            is_tool_call_limit_reached = True
                            break

                # If we found external tool calls or reached the limit, break the loop
                if external_tool_call_requests or is_tool_call_limit_reached:
                    break

                # For tool_call_based_structured_output, check if we need to
                # add the output schema after all tool calls are done but
                # before the final response
                if tool_call_based_structured_output and response_format:
                    # Determine if we need to update with structured output
                    # Check if all tool calls are not for the special
                    # structured output
                    if all(
                        record.tool_name
                        != self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records
                    ):
                        # Continue the loop to get a structured response
                        if not self.single_iteration:
                            continue

                if self.single_iteration:
                    break

                # If we're still here, continue the loop
                continue

            # If tool_call_based_structured_output and we have a response_format
            # but no tool calls were made for the structured output, we need to continue
            if (tool_call_based_structured_output and response_format and 
                not any(record.tool_name == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                        for record in tool_call_records) and
                not self.single_iteration):
                if structured_output_hint_count >= MAX_STRUCTURED_OUTPUT_HINTS:
                    _ensure_output_messages(response)
                    break
                # add information to inform agent that it should use tool to structure the output
                hint_message = BaseMessage.make_user_message(
                    role_name="User",
                    content=f"Please invoke the function {self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT} to structure your output."
                )
                structured_output_hint_count += 1
                self.update_memory(hint_message, OpenAIBackendRole.USER)
                continue
                
            break

        _ensure_output_messages(response)

        # If using tool_call_based_structured_output and response_format is
        # provided, update the message content with the structured result
        if tool_call_based_structured_output and response_format:
            # Go through tool calls and process any special structured output
            # calls
            for record in tool_call_records:
                if (
                    record.tool_name
                    == self.__class__.Constants.FUNC_NAME_FOR_STRUCTURE_OUTPUT
                ):
                    # Update all output messages with the structured output
                    # result
                    for message in response.output_messages:
                        message.content = _serialize_structured_tool_result(
                            record.result
                        )
                    break
        # If not using tool call based structured output, format the response
        # if needed
        else:
            await self._aformat_response_if_needed(response, response_format)

        self._record_final_output(response.output_messages)

        if is_tool_call_limit_reached:
            salvaged_answer = _extract_tool_limit_final_answer(tool_call_records)
            tool_call_msgs = []
            useful_results = _summarize_useful_tool_results(tool_call_records)
            for tool_call in tool_call_records:
                
                result = str(tool_call.result)
                # if result is too long, truncate it
                max_result_length = 4000
                if len(result) > max_result_length:
                    result = result[:max_result_length] + "..." + f" (truncated, total length: {len(result)})"
                
                tool_call_msgs.append({
                    "function": tool_call.tool_name,
                    "args": tool_call.args,
                    "result": result
                })
            debug_content = f"""
The tool call limit has been reached. Here is the tool calling history so far:
{json.dumps(tool_call_msgs, indent=2)}

Please try other ways to get the information.
"""         
            failed = not useful_results and not salvaged_answer
            if salvaged_answer:
                response_dict = {
                    "content": salvaged_answer,
                    "failed": False,
                }
            elif useful_results:
                debug_content = (
                    "Tool call limit was reached after repeated or low-yield tool usage. "
                    "Use the strongest evidence gathered so far and continue the workflow.\n"
                    + "\n".join(useful_results)
                )
                response_dict = {
                    "content": debug_content,
                    "failed": failed,
                }
            else:
                response_dict = {
                    "content": debug_content,
                    "failed": failed,
                }
            _ensure_output_messages(response)
            response.output_messages[0].content = json.dumps(response_dict)

            return self._convert_to_chatagent_response(
                response, tool_call_records, num_tokens, external_tool_call_requests
            )

        return self._convert_to_chatagent_response(
            response, tool_call_records, num_tokens, external_tool_call_requests
        )
