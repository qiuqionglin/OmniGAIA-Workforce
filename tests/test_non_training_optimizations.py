import tempfile
import time
import unittest
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "utils"))

from answer_normalizer import (
    is_malformed_answer_fragment,
    is_process_text,
    normalize_final_answer,
)
from budget_router import infer_runtime_budget, infer_task_difficulty
from evidence_memory import EvidenceMemory
from mcp_policy import cfg_quality_enabled, filter_tools_by_policy, server_policy
from native_multimodal import (
    NativeMultimodalConfig,
    analyze_local_media_for_task,
    extract_local_media_paths,
    has_reusable_native_evidence,
    normalize_native_result,
    should_finalize_native_result,
)
from model_api_config import ModelApiConfig
from tool_cache import ToolCache

try:
    from utils.enhanced_chat_agent import (
        _extract_hard_failed_tool_reason,
        _has_reusable_media_tool_result,
        _has_reusable_web_tool_result,
        _is_failed_tool_result,
        _serialize_structured_tool_result,
        _update_tool_route_state,
    )
except ModuleNotFoundError:
    _extract_hard_failed_tool_reason = None
    _has_reusable_media_tool_result = None
    _has_reusable_web_tool_result = None
    _is_failed_tool_result = None
    _serialize_structured_tool_result = None
    _update_tool_route_state = None

try:
    from utils.structured_output import parse_structured_output
    from camel.societies.workforce.utils import TaskResult
except ModuleNotFoundError:
    parse_structured_output = None
    TaskResult = None

try:
    from utils.mcp_support import _materialize_enabled_config
except ModuleNotFoundError:
    _materialize_enabled_config = None

try:
    from camel.agents._types import ToolCallRequest
    from camel.types.agents import ToolCallingRecord
except ModuleNotFoundError:
    ToolCallRequest = None
    ToolCallingRecord = None

try:
    from camel.models.openai_compatible_model import OpenAICompatibleModel
except ModuleNotFoundError:
    OpenAICompatibleModel = None

try:
    from camel.utils.qwen_runtime import create_qwen_client
except ModuleNotFoundError:
    create_qwen_client = None

try:
    from utils.enhanced_workforce import (
        DEFAULT_WORKER_MAX_ATTEMPTS,
        EvidenceContract,
        OwlGaiaWorkforce,
        WORKER_SUBTASK_TIMEOUT_SECONDS,
        _build_evidence_contract,
        _compress_dependency_result,
        _extract_answerer_final_answer,
        _image_visual_ocr_missing_path_result,
        _reasoning_missing_inputs_failure,
    )
except ModuleNotFoundError:
    DEFAULT_WORKER_MAX_ATTEMPTS = None
    EvidenceContract = None
    OwlGaiaWorkforce = None
    WORKER_SUBTASK_TIMEOUT_SECONDS = None
    _build_evidence_contract = None
    _compress_dependency_result = None
    _extract_answerer_final_answer = None
    _image_visual_ocr_missing_path_result = None
    _reasoning_missing_inputs_failure = None

try:
    from run_gaia_workforce_vllm_planner import (
        AUDIO_MCP_BLOCKED_TOOL_NAMES,
        AUDIO_MCP_PRIORITY_TOOL_NAMES,
        DOCUMENT_MCP_BLOCKED_TOOL_NAMES,
        DOCUMENT_MCP_PRIORITY_TOOL_NAMES,
        DEFAULT_AUDIO_AGENT_PROMPT,
        DEFAULT_DOCUMENT_TABLE_AGENT_PROMPT,
        DEFAULT_IMAGE_VISUAL_OCR_AGENT_PROMPT,
        DEFAULT_REASONING_AGENT_PROMPT,
        DEFAULT_VIDEO_AGENT_PROMPT,
        DEFAULT_WEB_AGENT_PROMPT,
        IMAGE_MCP_BLOCKED_TOOL_NAMES,
        IMAGE_MCP_PRIORITY_TOOL_NAMES,
        SUBTASK_CONTRACT_PROMPT,
        VIDEO_MCP_BLOCKED_TOOL_NAMES,
        VIDEO_MCP_PRIORITY_TOOL_NAMES,
        WEB_MCP_PRIORITY_TOOL_NAMES,
        _build_text_planning_model,
        REASONING_AGENT_TOOLS,
        run_deterministic_code_safely,
        _select_tools_by_name,
        _sort_tools_by_priority,
        validate_deterministic_code,
    )
except ModuleNotFoundError:
    AUDIO_MCP_BLOCKED_TOOL_NAMES = None
    AUDIO_MCP_PRIORITY_TOOL_NAMES = None
    DOCUMENT_MCP_BLOCKED_TOOL_NAMES = None
    DOCUMENT_MCP_PRIORITY_TOOL_NAMES = None
    DEFAULT_REASONING_AGENT_PROMPT = None
    DEFAULT_AUDIO_AGENT_PROMPT = None
    DEFAULT_DOCUMENT_TABLE_AGENT_PROMPT = None
    DEFAULT_IMAGE_VISUAL_OCR_AGENT_PROMPT = None
    DEFAULT_VIDEO_AGENT_PROMPT = None
    DEFAULT_WEB_AGENT_PROMPT = None
    SUBTASK_CONTRACT_PROMPT = None
    IMAGE_MCP_BLOCKED_TOOL_NAMES = None
    IMAGE_MCP_PRIORITY_TOOL_NAMES = None
    VIDEO_MCP_BLOCKED_TOOL_NAMES = None
    VIDEO_MCP_PRIORITY_TOOL_NAMES = None
    WEB_MCP_PRIORITY_TOOL_NAMES = None
    REASONING_AGENT_TOOLS = None
    _build_text_planning_model = None
    run_deterministic_code_safely = None
    _select_tools_by_name = None
    _sort_tools_by_priority = None
    validate_deterministic_code = None

try:
    from utils.skills import SkillManager
except ModuleNotFoundError:
    SkillManager = None

try:
    from answer_verifier import VerifierDecision, llm_verify_answer, rule_based_verify
except ModuleNotFoundError:
    VerifierDecision = None
    llm_verify_answer = None
    rule_based_verify = None

try:
    from run_omnigaia_workforce import (
        _final_answer_from_llm_only,
        _final_answer_from_verifier_decision,
        _verify_final_answer_candidate,
    )
except ModuleNotFoundError:
    _final_answer_from_llm_only = None
    _final_answer_from_verifier_decision = None
    _verify_final_answer_candidate = None

try:
    from tools.run_omnigaia_parallel import _select_batch
except ModuleNotFoundError:
    _select_batch = None

try:
    from camel.memories.context_creators.score_based import ScoreBasedContextCreator
    from camel.memories.records import ContextRecord, MemoryRecord
    from camel.messages import BaseMessage, FunctionCallingMessage
    from camel.models.base_model import BaseModelBackend
    from camel.types import OpenAIBackendRole, RoleType
except ModuleNotFoundError:
    ScoreBasedContextCreator = None
    ContextRecord = None
    MemoryRecord = None
    BaseMessage = None
    FunctionCallingMessage = None
    BaseModelBackend = None
    OpenAIBackendRole = None
    RoleType = None

try:
    from camel.toolkits.web_search_agent_toolkit import (
        WebEvidenceJudge,
        WebSearchAgentToolkit,
        WebSearchQueryPlanner,
        extract_known_facts,
        extract_required_facts,
        filter_candidate_sources,
        _normalize_query_candidates,
        _parse_brave_answers_stream_text,
        _parse_fact_and_plan_decision,
        _rank_candidate_sources,
        _source_relevance_score,
        _infer_search_stage,
        plan_search_queries,
        _stage_specific_search_queries,
    )
except ModuleNotFoundError:
    WebEvidenceJudge = None
    WebSearchAgentToolkit = None
    WebSearchQueryPlanner = None
    extract_known_facts = None
    extract_required_facts = None
    filter_candidate_sources = None
    _normalize_query_candidates = None
    _parse_brave_answers_stream_text = None
    _parse_fact_and_plan_decision = None
    _rank_candidate_sources = None
    _source_relevance_score = None
    _infer_search_stage = None
    plan_search_queries = None
    _stage_specific_search_queries = None

try:
    from camel.toolkits.image_visual_evidence_toolkit import ImageVisualEvidenceToolkit
except ModuleNotFoundError:
    ImageVisualEvidenceToolkit = None

try:
    from camel.toolkits.code_execution import CodeExecutionToolkit
except ModuleNotFoundError:
    CodeExecutionToolkit = None

try:
    from camel.toolkits.document_processing_toolkit import DocumentProcessingToolkit
except ModuleNotFoundError:
    DocumentProcessingToolkit = None

try:
    from camel.toolkits.video_analysis_toolkit import VideoAnalysisToolkit
except ModuleNotFoundError:
    VideoAnalysisToolkit = None

try:
    import script.qwen_omni_mcp_server as qwen_omni_mcp_server
except ModuleNotFoundError:
    qwen_omni_mcp_server = None

try:
    import script.omnigaia_media_mcp_server as omnigaia_media_mcp_server
except (ImportError, ModuleNotFoundError):
    omnigaia_media_mcp_server = None


class DummySample:
    level = "Hard"
    question = "What visible text appears in this image and audio pair?"
    omni_modal_input = ["image_1.jpg", "audio_1.wav"]


class ComplexSample:
    level = "Easy"
    question = (
        "Using the local video, identify the first visible product milestone, "
        "verify the official launch year from a source, compare it with a "
        "second event date, and calculate how many years passed between them."
    )
    omni_modal_input = ["video_1.mp4"]


class FakeTool:
    def __init__(self, name, priority=10000, server_name=""):
        self.name = name
        self._owl_mcp_tool_priority = priority
        self._owl_mcp_server_name = server_name
        self.openai_tool_schema = {
            "type": "function",
            "function": {
                "name": name,
                "description": name,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "image_path": {"type": "string"},
                        "question": {"type": "string"},
                    },
                    "required": ["image_path"],
                },
            },
        }

    def get_function_name(self):
        return self.name


class CallableFakeTool(FakeTool):
    def __init__(self, name, result, priority=10000, server_name=""):
        super().__init__(name, priority=priority, server_name=server_name)
        self.result = result
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.result


class DynamicFakeTool(FakeTool):
    def __init__(self, name, handler, priority=10000, server_name=""):
        super().__init__(name, priority=priority, server_name=server_name)
        self.handler = handler
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.handler(*args, **kwargs)


class FakeSearchToolkit:
    def __init__(self, results=None, results_by_query=None):
        self.results = list(results or [])
        self.results_by_query = dict(results_by_query or {})
        self.calls = []

    def search_brave(self, **kwargs):
        self.calls.append(kwargs)
        query = kwargs.get("q") or kwargs.get("query") or ""
        results = self.results_by_query.get(query, self.results)
        return {"results": list(results)}


class FakeDocumentToolkit:
    def __init__(self, text=""):
        self.text = text
        self.calls = []

    def _extract_webpage_content_with_trafilatura(self, url):
        self.calls.append(("trafilatura", url))
        return self.text

    def _extract_webpage_content_with_jina_reader(self, url):
        self.calls.append(("jina", url))
        return self.text

    def extract_document_content(self, url, query=None):
        self.calls.append(("extract", url, query))
        return True, self.text


class URLDocumentToolkit(FakeDocumentToolkit):
    def __init__(self, text_by_url):
        super().__init__(text="")
        self.text_by_url = dict(text_by_url)

    def _text_for_url(self, url):
        return self.text_by_url.get(url, "")

    def _extract_webpage_content_with_trafilatura(self, url):
        self.calls.append(("trafilatura", url))
        return self._text_for_url(url)

    def _extract_webpage_content_with_jina_reader(self, url):
        self.calls.append(("jina", url))
        return self._text_for_url(url)

    def extract_document_content(self, url, query=None):
        self.calls.append(("extract", url, query))
        return True, self._text_for_url(url)


class FakeBrowserToolkit:
    def __init__(self, text):
        self.text = text
        self.calls = []

    def browse_url(self, task_prompt, start_url, round_limit=3):
        self.calls.append((task_prompt, start_url, round_limit))
        return self.text


class FakeEvidenceJudge:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.decision


class FakeTargetFactExtractor:
    def __init__(self, decision):
        self.decision = decision
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.decision


class FakeSourceSummarizer:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "answer_summary": "candidate clue only",
            "candidate_facts": [],
            "anchor_matches": [],
            "missing_anchors": [],
            "conflict": False,
            "reasoning": "unused in active flow",
        }


class FailingEvidenceJudge:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        raise RuntimeError("judge backend unavailable")


class FakeQueryPlanner:
    def __init__(self, queries):
        self.queries = queries
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return {"queries": self.queries}


class SequencedQueryPlanner:
    def __init__(self, query_batches):
        self.query_batches = list(query_batches)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        index = min(len(self.calls) - 1, len(self.query_batches) - 1)
        return {"queries": self.query_batches[index]}


class NonTrainingOptimizationTests(unittest.TestCase):
    def test_answer_normalizer(self):
        self.assertEqual(
            normalize_final_answer("Final answer: 102,924 times"),
            "102924 times",
        )
        self.assertEqual(
            normalize_final_answer('{"final_answer": "2 years"}'),
            "2 years",
        )
        self.assertEqual(normalize_final_answer("The answer is Paris."), "Paris")
        self.assertEqual(normalize_final_answer("{"), "")
        self.assertTrue(is_process_text("I need to search for this information"))
        self.assertTrue(is_malformed_answer_fragment("{"))
        self.assertTrue(is_malformed_answer_fragment("I don"))
        self.assertFalse(is_malformed_answer_fragment("Paris"))

    @unittest.skipIf(
        _serialize_structured_tool_result is None or parse_structured_output is None or TaskResult is None,
        "structured output dependencies are unavailable",
    )
    def test_structured_tool_result_is_valid_json(self):
        raw = _serialize_structured_tool_result(
            {"content": "ok", "failed": False}
        )

        self.assertEqual(json.loads(raw), {"content": "ok", "failed": False})
        self.assertNotIn("'content'", raw)
        parsed = parse_structured_output(raw, TaskResult)
        self.assertEqual(parsed.content, "ok")
        self.assertFalse(parsed.failed)

    @unittest.skipIf(
        parse_structured_output is None or TaskResult is None,
        "structured output dependencies are unavailable",
    )
    def test_structured_output_parser_skips_nonmatching_objects(self):
        raw = (
            "debug: {'debug': 'not the task result'}\n"
            'result: {"content": "usable", "failed": false}\n'
            "extra: {'other': True}"
        )

        parsed = parse_structured_output(raw, TaskResult)
        self.assertEqual(parsed.content, "usable")
        self.assertFalse(parsed.failed)

    @unittest.skipIf(
        parse_structured_output is None or TaskResult is None,
        "structured output dependencies are unavailable",
    )
    def test_structured_output_parser_does_not_accept_python_repr(self):
        raw = "{'content': 'legacy', 'failed': False}"

        parsed = parse_structured_output(raw, TaskResult)
        self.assertEqual(parsed.content, raw)
        self.assertFalse(parsed.failed)

    @unittest.skipIf(
        _extract_answerer_final_answer is None,
        "enhanced workforce dependencies are unavailable",
    )
    def test_answerer_final_answer_extraction_is_not_recursive(self):
        self.assertEqual(
            _extract_answerer_final_answer('{"final_answer": "Paris"}'),
            "Paris",
        )
        self.assertEqual(
            _extract_answerer_final_answer('{"content": {"answer": "Paris"}}'),
            "",
        )
        self.assertEqual(_extract_answerer_final_answer("{"), "")

    @unittest.skipIf(rule_based_verify is None, "pydantic is not installed")
    def test_rule_verifier(self):
        decision = rule_based_verify(
            question="Where?",
            raw_answer="I need to search first",
            normalized_answer="I need to search first",
            evidence_summary="some evidence",
        )
        self.assertFalse(decision.can_emit)
        self.assertEqual(decision.invalid_reason, "process_text_leakage")

        ok = rule_based_verify(
            question="Where?",
            raw_answer="Paris",
            normalized_answer="Paris",
            evidence_summary="Paris is supported",
        )
        self.assertTrue(ok.can_emit)

        unknown = rule_based_verify(
            question="How many?",
            raw_answer="unknown",
            normalized_answer="unknown",
            evidence_summary="The sample size was not found.",
        )
        self.assertFalse(unknown.can_emit)
        self.assertEqual(unknown.invalid_reason, "non_answer")

        malformed = rule_based_verify(
            question="How many?",
            raw_answer="{",
            normalized_answer="{",
            evidence_summary="Some evidence exists.",
        )
        self.assertFalse(malformed.can_emit)
        self.assertEqual(malformed.invalid_reason, "malformed_answer_fragment")

        partial_process = rule_based_verify(
            question="How many?",
            raw_answer="I don",
            normalized_answer="I don",
            evidence_summary="Some evidence exists.",
        )
        self.assertFalse(partial_process.can_emit)
        self.assertEqual(partial_process.invalid_reason, "malformed_answer_fragment")

    @unittest.skipIf(llm_verify_answer is None, "pydantic is not installed")
    def test_llm_verifier_uses_4096_completion_tokens(self):
        class FakeVerifierResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "can_emit": True,
                                        "confidence": 0.9,
                                        "invalid_reason": "",
                                        "missing_evidence": [],
                                        "repair_action": "none",
                                    }
                                )
                            }
                        }
                    ]
                }

        captured = {}

        def fake_post(url, headers, json, timeout):
            captured["url"] = url
            captured["json"] = json
            return FakeVerifierResponse()

        with patch("answer_verifier.requests.post", side_effect=fake_post):
            decision = llm_verify_answer(
                question="Where?",
                normalized_answer="Paris",
                evidence_summary="The evidence states Paris.",
                api_base_url="https://api.example/v1",
                api_key="key",
                model_name="judge",
            )

        self.assertTrue(decision.can_emit)
        self.assertEqual(captured["json"]["max_tokens"], 4096)
        self.assertEqual(captured["url"], "https://api.example/v1/chat/completions")

    @unittest.skipIf(llm_verify_answer is None, "pydantic is not installed")
    def test_llm_verifier_coerces_common_association_payloads(self):
        class FakeVerifierResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "supported": "yes",
                                        "confidence": "high",
                                        "repair_action": "accept",
                                    }
                                )
                            }
                        }
                    ]
                }

        with patch("answer_verifier.requests.post", return_value=FakeVerifierResponse()):
            decision = llm_verify_answer(
                question="Where?",
                normalized_answer="Paris",
                evidence_summary="The evidence states Paris.",
                api_base_url="https://api.example/v1",
                api_key="key",
                model_name="judge",
            )

        self.assertTrue(decision.can_emit)
        self.assertEqual(decision.normalized_answer, "Paris")
        self.assertEqual(decision.repair_action, "none")
        self.assertGreaterEqual(decision.confidence, 0.89)

    @unittest.skipIf(
        _verify_final_answer_candidate is None or VerifierDecision is None,
        "run verifier dependencies are unavailable",
    )
    def test_llm_verifier_mode_bypasses_rule_decision(self):
        args = SimpleNamespace(
            verifier_mode="llm",
            eval_api_base_url="https://api.example/v1",
            eval_api_key="key",
            eval_model_name="judge",
            api_base_url="",
            api_key="",
            model_name="solver",
            eval_timeout=1,
            max_verify_rounds=1,
        )
        llm_decision = VerifierDecision(
            can_emit=True,
            normalized_answer="Paris",
            confidence=0.9,
            invalid_reason="",
            missing_evidence=[],
            repair_action="none",
        )
        with patch(
            "run_omnigaia_workforce.rule_based_verify",
            side_effect=AssertionError("rule verifier should not run in LLM mode"),
        ) as rule_verify, patch(
            "run_omnigaia_workforce.llm_verify_answer",
            return_value=llm_decision,
        ) as llm_verify:
            decision = _verify_final_answer_candidate(
                question="Where?",
                raw_answer="Paris",
                normalized_answer="Paris",
                evidence_summary="The evidence states Paris.",
                args=args,
            )

        self.assertTrue(decision.can_emit)
        self.assertEqual(decision.normalized_answer, "Paris")
        rule_verify.assert_not_called()
        llm_verify.assert_called_once()

    @unittest.skipIf(
        _verify_final_answer_candidate is None or VerifierDecision is None,
        "run verifier dependencies are unavailable",
    )
    def test_llm_verifier_rejects_malformed_before_llm_call(self):
        args = SimpleNamespace(
            verifier_mode="llm",
            eval_api_base_url="https://api.example/v1",
            eval_api_key="key",
            eval_model_name="judge",
            api_base_url="",
            api_key="",
            model_name="solver",
            eval_timeout=1,
            max_verify_rounds=1,
        )
        with patch(
            "run_omnigaia_workforce.llm_verify_answer",
            side_effect=AssertionError("malformed candidate should not call LLM"),
        ):
            decision = _verify_final_answer_candidate(
                question="How many?",
                raw_answer="{",
                normalized_answer="{",
                evidence_summary="Some evidence exists.",
                args=args,
            )

        self.assertFalse(decision.can_emit)
        self.assertEqual(decision.invalid_reason, "malformed_answer_fragment")

    @unittest.skipIf(
        _final_answer_from_verifier_decision is None or VerifierDecision is None,
        "run verifier dependencies are unavailable",
    )
    def test_rejected_verifier_keeps_candidate_answer_for_evaluation(self):
        decision = VerifierDecision(
            can_emit=False,
            normalized_answer="20",
            confidence=0.0,
            invalid_reason="candidate_answer_not_supported_by_evidence",
            missing_evidence=["missing support"],
            repair_action="gather_more_evidence",
        )

        final_answer, valid_run, final_answer_validated, invalid_reason = (
            _final_answer_from_verifier_decision(decision)
        )

        self.assertEqual(final_answer, "20")
        self.assertTrue(valid_run)
        self.assertFalse(final_answer_validated)
        self.assertEqual(invalid_reason, "candidate_answer_not_supported_by_evidence")

    @unittest.skipIf(
        _final_answer_from_verifier_decision is None or VerifierDecision is None,
        "run verifier dependencies are unavailable",
    )
    def test_unparseable_llm_verifier_does_not_blank_candidate_answer(self):
        decision = VerifierDecision(
            can_emit=False,
            normalized_answer="790",
            confidence=0.2,
            invalid_reason="llm_verifier_unparseable",
            missing_evidence=[],
            repair_action="gather_more_evidence",
        )

        final_answer, valid_run, final_answer_validated, invalid_reason = (
            _final_answer_from_verifier_decision(decision)
        )

        self.assertEqual(final_answer, "790")
        self.assertTrue(valid_run)
        self.assertFalse(final_answer_validated)
        self.assertEqual(invalid_reason, "")

    @unittest.skipIf(
        _final_answer_from_llm_only is None,
        "run answer emission dependencies are unavailable",
    )
    def test_llm_only_final_answer_is_saved_without_verifier_rejection(self):
        final_answer, valid_run, final_answer_validated, invalid_reason, decision = (
            _final_answer_from_llm_only(
                raw_answer="Final answer: 102,924 times",
                question="How many times?",
            )
        )

        self.assertEqual(final_answer, "102924 times")
        self.assertTrue(valid_run)
        self.assertFalse(final_answer_validated)
        self.assertEqual(invalid_reason, "")
        self.assertFalse(decision["answer_verifier_enabled"])

    @unittest.skipIf(_select_batch is None, "parallel runner dependencies are unavailable")
    def test_omnigaia120_batch_slicing_returns_thirty_per_batch(self):
        eval_config = {
            "indices": list(range(120)),
            "selection": [{"id": f"id-{idx}"} for idx in range(120)],
        }

        for batch_id in range(1, 5):
            indices, selection, start, end = _select_batch(
                eval_config,
                batch_id=batch_id,
                batch_size=30,
            )
            self.assertEqual(len(indices), 30)
            self.assertEqual(len(selection), 30)
            self.assertEqual(start, (batch_id - 1) * 30)
            self.assertEqual(end, batch_id * 30)
            self.assertEqual(indices[0], start)
            self.assertEqual(selection[0]["id"], f"id-{start}")

    @unittest.skipIf(BaseModelBackend is None, "camel model dependencies are unavailable")
    def test_model_preprocess_groups_tool_calls_before_intervening_messages(self):
        messages = [
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "fetch", "arguments": "{}"},
                    }
                ],
            },
            {"role": "assistant", "content": "synthetic final output"},
            {"role": "tool", "tool_call_id": "call_1", "content": "tool result"},
        ]

        processed = BaseModelBackend.preprocess_messages(None, messages)

        self.assertEqual(processed[1]["role"], "assistant")
        self.assertEqual(processed[1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(processed[2]["role"], "tool")
        self.assertEqual(processed[2]["tool_call_id"], "call_1")
        self.assertEqual(processed[3]["content"], "synthetic final output")

    @unittest.skipIf(BaseModelBackend is None, "camel model dependencies are unavailable")
    def test_model_preprocess_converts_orphan_tool_call_to_plain_context(self):
        messages = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "fetch", "arguments": "{}"},
                    }
                ],
            }
        ]

        processed = BaseModelBackend.preprocess_messages(None, messages)

        self.assertFalse(any("tool_calls" in message for message in processed))
        self.assertEqual(processed[0]["role"], "user")
        self.assertIn("matching tool result was no longer present", processed[0]["content"])

    @unittest.skipIf(
        ScoreBasedContextCreator is None or FunctionCallingMessage is None,
        "camel memory dependencies are unavailable",
    )
    def test_context_creator_keeps_complete_tool_call_group_when_truncating(self):
        class SimpleTokenCounter:
            def count_tokens_from_messages(self, messages):
                total = 0
                for message in messages:
                    content = str(message.get("content", ""))
                    total += 3 if "large unrelated context" in content else 1
                return total

        def record(message, role, score, timestamp):
            memory_record = MemoryRecord(
                message=message,
                role_at_backend=role,
                timestamp=timestamp,
            )
            return ContextRecord(
                memory_record=memory_record,
                score=score,
                timestamp=timestamp,
            )

        tool_call = FunctionCallingMessage(
            role_name="assistant",
            role_type=RoleType.ASSISTANT,
            meta_dict=None,
            content="",
            func_name="fetch",
            args={},
            tool_call_id="call_1",
        )
        tool_result = FunctionCallingMessage(
            role_name="assistant",
            role_type=RoleType.ASSISTANT,
            meta_dict=None,
            content="",
            func_name="fetch",
            result="tool result",
            tool_call_id="call_1",
        )
        filler = BaseMessage.make_user_message(
            "user",
            "large unrelated context that should be truncated first",
        )
        records = [
            record(tool_call, OpenAIBackendRole.ASSISTANT, 1.0, 1.0),
            record(filler, OpenAIBackendRole.USER, 0.9, 2.0),
            record(tool_result, OpenAIBackendRole.FUNCTION, 0.1, 3.0),
        ]

        creator = ScoreBasedContextCreator(SimpleTokenCounter(), token_limit=2)
        messages, total_tokens = creator.create_context(records)

        self.assertEqual(total_tokens, 2)
        self.assertEqual([message["role"] for message in messages], ["assistant", "tool"])
        self.assertEqual(messages[0]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(messages[1]["tool_call_id"], "call_1")

    def test_budget_router(self):
        budget = infer_runtime_budget(DummySample())
        self.assertEqual(budget["inferred_difficulty"], "medium")
        self.assertEqual(budget["difficulty_source"], "agent_heuristic")
        self.assertNotIn("benchmark_level_label", budget)
        self.assertEqual(budget["web_tool_calls"], 6)
        self.assertIn("image_visual_ocr_agent", budget["enabled_skills"])
        self.assertIn("audio_agent", budget["enabled_skills"])

    def test_budget_router_ignores_benchmark_level_for_difficulty(self):
        self.assertEqual(infer_task_difficulty(DummySample()), "medium")
        self.assertEqual(infer_task_difficulty(ComplexSample()), "hard")
        budget = infer_runtime_budget(ComplexSample())
        self.assertNotIn("benchmark_level_label", budget)
        self.assertEqual(budget["inferred_difficulty"], "hard")
        self.assertEqual(budget["web_tool_calls"], 8)

    def test_tool_cache(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = ToolCache(root=tmpdir, enabled=True, ttl_seconds=60)
            payload = {"tool": "search", "arguments": {"q": "owl"}}
            self.assertIsNone(cache.get("web_search", payload))
            self.assertEqual(cache.misses, 1)
            cache.set("web_search", payload, {"value": 1})
            self.assertEqual(cache.get("web_search", payload), {"value": 1})
            self.assertEqual(cache.hits, 1)

            expired = ToolCache(root=tmpdir, enabled=True, ttl_seconds=0)
            time.sleep(0.01)
            self.assertIsNone(expired.get("web_search", payload))
            self.assertEqual(expired.misses, 1)

    def test_failed_tool_results_are_not_reusable_evidence(self):
        if _is_failed_tool_result is None:
            self.skipTest("enhanced chat agent dependencies are unavailable")

        failed = (
            "MCP tool 'extract_audio_segment' returned an error payload.\n"
            "ToolError: Error executing tool extract_audio_segment: "
            "[Errno 2] No such file or directory: 'ffprobe'"
        )
        self.assertTrue(_is_failed_tool_result(failed))
        self.assertTrue(_is_failed_tool_result((False, {"error": "boom"})))
        self.assertTrue(_is_failed_tool_result("Search strategy halted because recent web lookups were low-yield."))
        self.assertTrue(
            _is_failed_tool_result(
                '{"failures":["BadRequestError: Error code: 400 - {\'error\': {\'type\': \'invalid_request_error\', '
                '\'message\': \'String value length (28049408) exceeds the maximum allowed (28000000)\'}}"]}'
            )
        )
        self.assertFalse(
            _is_failed_tool_result(
                '{"semantic":"The video shows 79%.","can_finalize":true,"failures":["RateLimitError: 429 burst"]}'
            )
        )
        self.assertFalse(
            _is_failed_tool_result(
                "Extracted audio segment from /tmp/video.mp4.\n"
                "Use ask_question_about_audio on: /tmp/clip.wav"
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = ToolCache(root=tmpdir, enabled=True, ttl_seconds=60)
            payload = {"tool": "extract_audio_segment", "arguments": {"media_path": "x"}}
            cache.set("media", payload, failed)
            self.assertEqual(cache.get("media", payload), failed)
            cache.delete("media", payload)
            self.assertIsNone(cache.get("media", payload))

    def test_hard_failed_video_tool_route_is_blocked_immediately(self):
        if (
            _update_tool_route_state is None
            or ToolCallRequest is None
            or ToolCallingRecord is None
        ):
            self.skipTest("enhanced chat agent route dependencies are unavailable")

        route_states = {}
        tool_request = ToolCallRequest(
            tool_name="qwen_omni_video_evidence",
            args={
                "video_path": "/tmp/video.mp4",
                "question": "What percentage appears?",
            },
            tool_call_id="call_1",
        )
        tool_record = ToolCallingRecord(
            tool_name="qwen_omni_video_evidence",
            args=tool_request.args,
            result=(
                '{"failures":["BadRequestError: Error code: 400 - {\'error\': '
                '{\'type\': \'invalid_request_error\', \'message\': '
                '\'String value length (28049408) exceeds the maximum allowed '
                "(28000000)'}}\"]}"
            ),
            tool_call_id="call_1",
        )

        _update_tool_route_state(route_states, tool_request, tool_record)

        state = next(iter(route_states.values()))
        self.assertTrue(state.blocked)
        self.assertIn("hard failure", state.block_reason)
        self.assertIsNotNone(_extract_hard_failed_tool_reason(tool_record.result))

    def test_native_multimodal_path_and_status_helpers(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image = Path(tmpdir) / "screen.jpg"
            audio = Path(tmpdir) / "clip.wav"
            video = Path(tmpdir) / "movie.mp4"
            image.write_bytes(b"fake")
            audio.write_bytes(b"fake")
            video.write_bytes(b"fake")
            task = f"Inspect {image} and transcribe {audio}; ignore {video}"
            self.assertEqual(
                extract_local_media_paths(task, "image_visual_ocr_agent"),
                [str(image.resolve())],
            )
            self.assertEqual(
                extract_local_media_paths(task, "audio_agent"),
                [str(audio.resolve())],
            )
            markdown_task = f"Inspect `{image}` and transcribe `{audio}`."
            self.assertEqual(
                extract_local_media_paths(markdown_task, "image_visual_ocr_agent"),
                [str(image.resolve())],
            )
            self.assertEqual(
                extract_local_media_paths(markdown_task, "audio_agent"),
                [str(audio.resolve())],
            )

        final_payload = normalize_native_result(
            {
                "evidence_status": "final",
                "facts": {"visible_text": "79%"},
                "confidence": "high",
                "can_finalize": True,
            },
            target="image_visual_ocr_agent",
            paths=["/tmp/x.jpg"],
        )
        self.assertTrue(should_finalize_native_result(final_payload))
        partial_payload = normalize_native_result(
            {
                "facts": ["candidate clue"],
                "missing_facts": ["exact date"],
                "confidence": "low",
            },
            target="image_visual_ocr_agent",
            paths=["/tmp/x.jpg"],
        )
        self.assertFalse(should_finalize_native_result(partial_payload))
        self.assertEqual(partial_payload["evidence_status"], "partial")
        self.assertTrue(has_reusable_native_evidence(partial_payload))

        skipped_payload = normalize_native_result(
            {
                "evidence_status": "partial",
                "facts": [],
                "missing_facts": [
                    "native multimodal skipped oversized local media; use MCP extraction fallback"
                ],
                "confidence": "low",
                "can_finalize": False,
            },
            target="video_agent",
            paths=["/tmp/movie.mp4"],
        )
        self.assertFalse(should_finalize_native_result(skipped_payload))
        self.assertFalse(has_reusable_native_evidence(skipped_payload))

    def test_native_multimodal_preserves_full_media_lists(self):
        payload = {
            "evidence_status": "partial",
            "facts": [f"fact-{idx}" for idx in range(25)],
            "raw_observations": [f"observation-{idx}" for idx in range(25)],
            "candidate_entities": [f"entity-{idx}" for idx in range(25)],
            "visible_text": [f"visible-{idx}" for idx in range(25)],
            "all_visible_text": [f"all-visible-{idx}" for idx in range(25)],
            "transcript": [f"transcript-{idx}" for idx in range(25)],
            "full_or_segmented_transcript": [
                f"full-transcript-{idx}" for idx in range(25)
            ],
            "timestamps": [f"00:{idx:02d}" for idx in range(25)],
            "uncertain_clues": [f"uncertain-{idx}" for idx in range(25)],
            "missing_facts": [f"missing-{idx}" for idx in range(12)],
            "evidence_refs": [f"/tmp/media-{idx}.jpg" for idx in range(12)],
            "confidence": "medium",
            "can_finalize": False,
        }

        normalized = normalize_native_result(
            payload,
            target="image_visual_ocr_agent",
            paths=["/tmp/source.jpg"],
        )

        self.assertEqual(len(normalized["facts"]), 25)
        self.assertIn("fact-24", normalized["facts"])
        self.assertEqual(len(normalized["all_visible_text"]), 25)
        self.assertIn("all-visible-24", normalized["all_visible_text"])
        self.assertEqual(len(normalized["full_or_segmented_transcript"]), 25)
        self.assertIn(
            "full-transcript-24", normalized["full_or_segmented_transcript"]
        )
        self.assertEqual(len(normalized["uncertain_clues"]), 25)
        self.assertTrue(has_reusable_native_evidence(normalized))

    def test_analyze_local_media_mock_preserves_full_native_response(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image = Path(tmpdir) / "screen.jpg"
            image.write_bytes(b"fake-image")
            payload = {
                "evidence_status": "final",
                "facts": [f"fact-{idx}" for idx in range(22)],
                "visible_text": [f"text-{idx}" for idx in range(22)],
                "all_visible_text": [f"all-text-{idx}" for idx in range(22)],
                "transcript": [f"transcript-{idx}" for idx in range(22)],
                "full_or_segmented_transcript": [
                    f"full-transcript-{idx}" for idx in range(22)
                ],
                "timestamps": [f"00:{idx:02d}" for idx in range(22)],
                "confidence": "high",
                "can_finalize": True,
            }
            response = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=json.dumps(payload))
                    )
                ]
            )
            fake_client = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=lambda **kwargs: response
                    )
                )
            )

            with patch("native_multimodal.create_qwen_client", return_value=fake_client), patch(
                "native_multimodal.file_to_data_url",
                return_value="data:image/jpeg;base64,ZmFrZQ==",
            ):
                result = analyze_local_media_for_task(
                    f"Inspect all text in {image}",
                    target="image_visual_ocr_agent",
                    config=NativeMultimodalConfig(max_bytes=1024 * 1024),
                )

        self.assertIsNotNone(result)
        self.assertEqual(len(result["facts"]), 22)
        self.assertIn("fact-21", result["facts"])
        self.assertEqual(len(result["all_visible_text"]), 22)
        self.assertIn("full-transcript-21", result["full_or_segmented_transcript"])

    def test_media_tool_result_short_circuit_detection(self):
        if _has_reusable_media_tool_result is None:
            self.skipTest("enhanced chat agent dependencies are unavailable")

        self.assertTrue(
            _has_reusable_media_tool_result(
                "image_visual_ocr_agent",
                "ask_question_about_image",
                "79% DON'T HAVE A MOBILE OPTIMIZED SITE",
            )
        )
        self.assertTrue(
            _has_reusable_media_tool_result(
                "video_agent",
                "extract_video_frames",
                "Saved frame to /tmp/frame_137.jpg",
            )
        )
        self.assertTrue(
            _has_reusable_media_tool_result(
                "video_agent",
                "qwen_omni_video_evidence",
                json.dumps(
                    {
                        "evidence_status": "partial",
                        "facts": ["The frame shows 79%."],
                        "missing_facts": ["sample size"],
                        "can_finalize": False,
                    }
                ),
            )
        )
        self.assertFalse(
            _has_reusable_media_tool_result(
                "image_visual_ocr_agent",
                "ask_question_about_image",
                "",
            )
        )
        self.assertFalse(
            _has_reusable_media_tool_result(
                "video_agent",
                "qwen_omni_video_evidence",
                json.dumps(
                    {
                        "evidence_status": "failed",
                        "failures": ["insufficient_quota"],
                        "can_finalize": False,
                    }
                ),
            )
        )
        self.assertFalse(
            _has_reusable_media_tool_result(
                "web_agent",
                "ask_question_about_image",
                "79% DON'T HAVE A MOBILE OPTIMIZED SITE",
            )
        )

    def test_web_tool_result_short_circuit_detection(self):
        if _has_reusable_web_tool_result is None:
            self.skipTest("enhanced chat agent dependencies are unavailable")

        web_payload = {
            "queries": ["official methodology sample size"],
            "sources": [
                {
                    "title": "Official sample methodology",
                    "url": "https://agency.gov/report",
                    "snippet": "The report documents the sample size.",
                }
            ],
            "evidence": [
                {
                    "url": "https://agency.gov/report",
                    "title": "Official sample methodology",
                    "quote_or_summary": "The methodology analyzed 100 advertisers.",
                }
            ],
            "suggested_answer": "Use the cited evidence snippets.",
            "failures": ["Brave search failed but MCP fallback succeeded"],
        }
        self.assertTrue(
            _has_reusable_web_tool_result(
                "web_agent",
                "web_search_evidence",
                json.dumps(web_payload),
            )
        )
        self.assertTrue(
            _has_reusable_web_tool_result(
                "web_agent",
                "fetch_url_text",
                "Fetched text snapshot for https://agency.gov/report\n"
                "Saved to: /tmp/report.txt\n"
                "Title: Official sample methodology\n"
                "Preview: The methodology analyzed 100 advertisers.",
            )
        )
        self.assertFalse(
            _has_reusable_web_tool_result(
                "image_visual_ocr_agent",
                "fetch_url_text",
                "Fetched text snapshot for https://agency.gov/report",
            )
        )
        self.assertFalse(
            _has_reusable_web_tool_result(
                "web_agent",
                "web_search_evidence",
                json.dumps(
                    {
                        "queries": ["official methodology sample size"],
                        "sources": [],
                        "evidence": [],
                        "suggested_answer": "No reliable web evidence was extracted.",
                        "failures": [],
                    }
                ),
            )
        )
        for bad_result in (
            "",
            "Search strategy halted because recent web lookups were low-yield.",
            "MCP tool 'fetch' returned an error payload. Failed to fetch https://r.jina.ai/http://example.com: ConnectTimeout('')",
            '{"failed": true, "error": "quota"}',
        ):
            self.assertFalse(
                _has_reusable_web_tool_result(
                    "web_agent",
                    "fetch_url_text",
                    bad_result,
                )
            )

    def test_openai_compatible_model_uses_direct_http_clients(self):
        if OpenAICompatibleModel is None:
            self.skipTest("openai-compatible model backend is unavailable")

        captured = {}

        class DummyOpenAI:
            def __init__(self, **kwargs):
                captured["sync"] = kwargs

        class DummyAsyncOpenAI:
            def __init__(self, **kwargs):
                captured["async"] = kwargs

        with patch("camel.models.openai_compatible_model.OpenAI", DummyOpenAI), patch(
            "camel.models.openai_compatible_model.AsyncOpenAI",
            DummyAsyncOpenAI,
        ):
            OpenAICompatibleModel(
                model_type="deepseek-v4-flash",
                model_config_dict={"temperature": 0},
                api_key="test-key",
                url="https://api.deepseek.com",
                timeout=12,
            )

        self.assertEqual(captured["sync"]["max_retries"], 0)
        self.assertEqual(captured["async"]["max_retries"], 0)
        self.assertIsInstance(captured["sync"]["http_client"], httpx.Client)
        self.assertIsInstance(captured["async"]["http_client"], httpx.AsyncClient)
        self.assertFalse(captured["sync"]["http_client"]._trust_env)
        self.assertFalse(captured["async"]["http_client"]._trust_env)

    def test_create_qwen_client_uses_direct_http_client(self):
        if create_qwen_client is None:
            self.skipTest("qwen runtime is unavailable")

        captured = {}

        class DummyOpenAI:
            def __init__(self, **kwargs):
                captured.update(kwargs)

        with patch("openai.OpenAI", DummyOpenAI):
            client = create_qwen_client(
                model_name="qwen3-omni-flash",
                api_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
                api_key="test-key",
                timeout=15,
            )

        self.assertIsInstance(client, DummyOpenAI)
        self.assertEqual(captured["max_retries"], 0)
        self.assertIsInstance(captured["http_client"], httpx.Client)
        self.assertFalse(captured["http_client"]._trust_env)

    def test_api_connection_error_retry_is_bounded_in_source(self):
        source = (
            ROOT / "utils" / "enhanced_chat_agent.py"
        ).read_text(encoding="utf-8")
        self.assertGreaterEqual(source.count("tries=2"), 2)

    @unittest.skipIf(_build_text_planning_model is None, "planner module dependencies are not installed")
    def test_multimodal_workers_use_planner_text_model(self):
        import run_gaia_workforce_vllm_planner as planner_module

        calls = []

        def fake_build_role_model(
            agent_role,
            *,
            model_api_config,
            model_name,
            api_base_url,
            api_key,
            port,
            max_tokens,
            context_window,
            timeout,
        ):
            calls.append(agent_role)
            return agent_role

        with patch.object(
            planner_module,
            "_build_role_model",
            side_effect=fake_build_role_model,
        ):
            video_model = _build_text_planning_model(
                "video_agent",
                model_api_config=object(),
                model_name="unused",
                api_base_url="https://example.com",
                api_key="key",
                port=25001,
                max_tokens=4096,
                context_window=20000,
                timeout=120,
            )
            image_model = _build_text_planning_model(
                "image_visual_ocr_agent",
                model_api_config=object(),
                model_name="unused",
                api_base_url="https://example.com",
                api_key="key",
                port=25001,
                max_tokens=4096,
                context_window=20000,
                timeout=120,
            )
            audio_model = _build_text_planning_model(
                "audio_agent",
                model_api_config=object(),
                model_name="unused",
                api_base_url="https://example.com",
                api_key="key",
                port=25001,
                max_tokens=4096,
                context_window=20000,
                timeout=120,
            )
            web_model = _build_text_planning_model(
                "web_agent",
                model_api_config=object(),
                model_name="unused",
                api_base_url="https://example.com",
                api_key="key",
                port=25001,
                max_tokens=4096,
                context_window=20000,
                timeout=120,
            )

        self.assertEqual(video_model, "planner")
        self.assertEqual(image_model, "planner")
        self.assertEqual(audio_model, "planner")
        self.assertEqual(web_model, "web_agent")
        self.assertEqual(calls, ["planner", "planner", "planner", "web_agent"])

    def test_example_config_routes_media_agents_to_qwen(self):
        cfg = json.loads(
            (ROOT / "config_base" / "model_api_config.example.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(cfg["agents"]["image_visual_ocr_agent"], "qwen_main")
        self.assertEqual(cfg["agents"]["audio_agent"], "qwen_main")
        self.assertEqual(cfg["agents"]["video_agent"], "qwen_main")

    def test_partial_evidence_contract_does_not_become_failed_blocker(self):
        if _build_evidence_contract is None:
            self.skipTest("enhanced workforce dependencies are unavailable")
        raw_fetch = (
            "Fetched text snapshot for https://example.com/page\n"
            "Saved to: /tmp/page.txt\n"
            "Title: Example\n"
            "Network fetch succeeded.\n"
            "Preview: useful candidate page text"
        )
        contract = _build_evidence_contract("Web Research Agent", raw_fetch)
        self.assertEqual(contract.evidence_status, "partial")
        self.assertFalse(contract.can_finalize)
        self.assertFalse(contract.failure_reason)

        structured = {
            "evidence_status": "partial",
            "facts": {"candidate_url": "https://example.com"},
            "missing_facts": ["launch date"],
            "evidence_refs": ["https://example.com"],
            "confidence": "medium",
            "can_finalize": False,
        }
        contract = _build_evidence_contract("Web Research Agent", json.dumps(structured))
        self.assertEqual(contract.evidence_status, "partial")
        self.assertFalse(contract.can_finalize)
        self.assertIn("candidate_url", contract.raw_observation)
        self.assertIn("https://example.com", contract.raw_observation)

    def test_media_evidence_contract_keeps_full_payload(self):
        if _build_evidence_contract is None:
            self.skipTest("enhanced workforce dependencies are unavailable")
        payload = {
            "evidence_status": "partial",
            "facts": [f"fact-{idx}" for idx in range(24)],
            "raw_observations": [f"observation-{idx}" for idx in range(24)],
            "candidate_entities": [{"name": f"entity-{idx}"} for idx in range(24)],
            "visible_text": [f"visible-{idx}" for idx in range(24)],
            "all_visible_text": [f"all-visible-{idx}" for idx in range(24)],
            "transcript": [f"transcript-{idx}" for idx in range(24)],
            "full_or_segmented_transcript": [
                f"full-transcript-{idx}" for idx in range(24)
            ],
            "timestamps": [f"00:{idx:02d}" for idx in range(24)],
            "uncertain_clues": [f"uncertain-{idx}" for idx in range(24)],
            "missing_facts": [f"missing-{idx}" for idx in range(10)],
            "evidence_refs": [f"/tmp/frame-{idx}.jpg" for idx in range(10)],
            "confidence": "medium",
            "can_finalize": False,
        }

        contract = _build_evidence_contract(
            "Image / Visual OCR Agent",
            json.dumps(payload),
        )

        self.assertIn("fact-23", contract.raw_observation)
        self.assertIn("raw_observations: observation-23", contract.raw_observation)
        self.assertIn("candidate_entities.name: entity-23", contract.raw_observation)
        self.assertIn("all_visible_text: all-visible-23", contract.raw_observation)
        self.assertIn("full_or_segmented_transcript: full-transcript-23", contract.raw_observation)
        self.assertIn("uncertain_clues: uncertain-23", contract.raw_observation)
        self.assertIn("missing-9", contract.missing_facts)
        self.assertIn("/tmp/frame-9.jpg", contract.raw_observation)

    def test_image_missing_path_result_reuses_all_prior_visual_clues(self):
        if _image_visual_ocr_missing_path_result is None:
            self.skipTest("enhanced workforce dependencies are unavailable")
        prior = SimpleNamespace(
            result=json.dumps(
                {
                    "facts": [f"fact-{idx}" for idx in range(20)],
                    "visible_text": [f"visible-{idx}" for idx in range(20)],
                    "timestamps": [f"00:{idx:02d}" for idx in range(20)],
                    "missing_facts": [f"missing-{idx}" for idx in range(10)],
                    "evidence_refs": [f"/tmp/frame-{idx}.jpg" for idx in range(10)],
                }
            )
        )

        result = _image_visual_ocr_missing_path_result(
            "Inspect the prior visual evidence",
            "",
            [prior],
        )
        payload = json.loads(result.content)

        self.assertEqual(
            set(payload),
            {
                "raw_observation",
                "missing_facts",
                "evidence_status",
                "can_finalize",
                "failure_reason",
            },
        )
        self.assertIn("visible-19", payload["raw_observation"])
        self.assertIn("fact-19", payload["raw_observation"])
        self.assertIn("00:19", payload["raw_observation"])
        self.assertIn("missing-9", payload["missing_facts"])
        self.assertIn("/tmp/frame-9.jpg", payload["raw_observation"])

    def test_final_answer_prompt_keeps_media_facts_after_first_eight(self):
        if OwlGaiaWorkforce is None or EvidenceContract is None:
            self.skipTest("enhanced workforce dependencies are unavailable")

        class FakeAnswerer:
            def __init__(self):
                self.prompt = ""

            def reset(self):
                return None

            def step(self, prompt, response_format=None):
                self.prompt = prompt
                return SimpleNamespace(
                    msg=SimpleNamespace(
                        parsed=SimpleNamespace(final_answer="answer"),
                        content="",
                    )
                )

        answerer = FakeAnswerer()
        fake_workforce = SimpleNamespace(answerer_agent=answerer)
        media_contract = EvidenceContract(
            agent_role="Audio Agent",
            raw_observation="\n".join(f"audio-fact-{idx}" for idx in range(20)),
            missing_facts=[f"audio-missing-{idx}" for idx in range(8)],
            can_finalize=True,
            evidence_status="final",
        )
        fake_workforce._refresh_evidence_graph = lambda task: [media_contract]
        task = SimpleNamespace(content="What is the spoken phrase?", subtasks=[])

        answer = OwlGaiaWorkforce.get_workforce_final_answer(fake_workforce, task)

        self.assertEqual(answer, "answer")
        self.assertIn("audio-fact-19", answerer.prompt)
        self.assertIn("audio-missing-7", answerer.prompt)

    def test_final_answer_prompt_uses_only_reasoning_structured_output(self):
        if OwlGaiaWorkforce is None or EvidenceContract is None:
            self.skipTest("enhanced workforce dependencies are unavailable")

        class FakeAnswerer:
            def __init__(self):
                self.prompt = ""

            def reset(self):
                return None

            def step(self, prompt, response_format=None):
                self.prompt = prompt
                return SimpleNamespace(
                    msg=SimpleNamespace(
                        parsed=SimpleNamespace(final_answer="1923"),
                        content="",
                    )
                )

        answerer = FakeAnswerer()
        fake_workforce = SimpleNamespace(answerer_agent=answerer)
        contracts = [
            EvidenceContract(
                agent_role="Image / Visual OCR Agent",
                raw_observation="image raw observation that should not reach answerer",
                evidence_status="final",
                can_finalize=True,
            ),
            EvidenceContract(
                agent_role="Web Research Agent",
                raw_observation="web raw observation that should not reach answerer",
                evidence_status="final",
                can_finalize=True,
            ),
            EvidenceContract(
                agent_role="Reasoning Coding Agent",
                raw_observation="Rounded to nearest whole number: 1923 km",
                missing_facts=[],
                evidence_status="final",
                can_finalize=True,
                failure_reason="",
            ),
        ]
        fake_workforce._refresh_evidence_graph = lambda task: contracts
        task = SimpleNamespace(
            content="Round the distance to the nearest whole number.",
            subtasks=[],
        )

        answer = OwlGaiaWorkforce.get_workforce_final_answer(fake_workforce, task)

        self.assertEqual(answer, "1923")
        self.assertIn('"raw_observation": "Rounded to nearest whole number: 1923 km"', answerer.prompt)
        self.assertIn('"missing_facts": []', answerer.prompt)
        self.assertIn('"evidence_status": "final"', answerer.prompt)
        self.assertIn('"can_finalize": true', answerer.prompt)
        self.assertIn('"failure_reason": ""', answerer.prompt)
        self.assertNotIn("image raw observation", answerer.prompt)
        self.assertNotIn("web raw observation", answerer.prompt)
        self.assertNotIn("Evidence node", answerer.prompt)

    def test_planner_keeps_image_and_audio_as_separate_subtasks(self):
        planner_prompt = (ROOT / "skills" / "planner.md").read_text(
            encoding="utf-8"
        )

        self.assertIn("both local image/visual evidence and local audio evidence", planner_prompt)
        self.assertIn("separate Image / Visual OCR and Audio subtasks", planner_prompt)

    def test_reasoning_missing_inputs_short_circuits_date_calculation(self):
        if _reasoning_missing_inputs_failure is None:
            self.skipTest("enhanced workforce dependencies are unavailable")
        task = (
            "Use the Reasoning Coding Agent to compute the number of months "
            "between the protest date and the campaign launch date, rounded to "
            "the nearest whole number."
        )
        missing_deps = """
Dependency task 2.0: inspect image
Dependency result summary:
{"facts": ["Large anti-cuts protest in London"], "missing_facts": ["Exact date of the protest shown in the image."]}

Dependency task 2.1: transcribe audio
Dependency result summary:
{"facts": ["Audio discusses The Rolling Jubilee"], "missing_facts": ["Exact official launch date of The Rolling Jubilee campaign."]}
"""
        failure = _reasoning_missing_inputs_failure(task, missing_deps)
        self.assertIsNotNone(failure)
        self.assertIn("Web Research Agent", failure)

        ready_deps = """
Dependency task 2.0: find protest date
Dependency result summary:
The 2011 London anti-cuts protest was held on March 26, 2011.

Dependency task 2.1: find launch date
Dependency result summary:
On November 15, 2012 Strike Debt launched the Rolling Jubilee initiative.
"""
        self.assertIsNone(_reasoning_missing_inputs_failure(task, ready_deps))

    def test_dependency_result_compression_keeps_sample_size_hint(self):
        if _compress_dependency_result is None:
            self.skipTest("enhanced workforce dependencies are unavailable")

        payload = {
            "facts": {"sample_size": 1000, "percentage": 79},
            "answer_hint": "sample_size=1000, percentage=79",
            "research_summary": {"selected_answer": {"sample_size": 1000}},
            "filler": ["noise"] * 120,
        }
        compressed = _compress_dependency_result(json.dumps(payload, indent=2), max_chars=120)
        self.assertIn("sample_size", compressed)
        self.assertIn("1000", compressed)

    def test_image_ocr_short_circuits_without_frame_path(self):
        if _image_visual_ocr_missing_path_result is None:
            self.skipTest("enhanced workforce dependencies are unavailable")

        dependencies = [
            SimpleNamespace(
                result=json.dumps(
                    {
                        "evidence_status": "partial",
                        "facts": [
                            "At timestamp 137s, the video displays text stating '79% DON'T HAVE A MOBILE OPTIMIZED SITE'."
                        ],
                        "visible_text": [
                            "79% DON'T HAVE A MOBILE OPTIMIZED SITE",
                        ],
                        "timestamps": ["02:16", "137s"],
                        "evidence_refs": [
                            "data/OmniGAIA/videos/5n0utlJewr4.mp4"
                        ],
                        "confidence": "high",
                        "can_finalize": False,
                    }
                )
            )
        ]
        result = _image_visual_ocr_missing_path_result(
            "Subtask 2: Image / Visual OCR Agent - Using the frame(s) from Subtask 1, read all visible text on the screen.",
            "Dependency result summary:\n{\"visible_text\": [\"79% DON'T HAVE A MOBILE OPTIMIZED SITE\"]}",
            dependencies,
        )
        self.assertIsNotNone(result)
        payload = json.loads(result.content)
        self.assertEqual(payload["evidence_status"], "partial")
        self.assertEqual(payload["percentage"], 79)
        self.assertIn("79% DON'T HAVE A MOBILE OPTIMIZED SITE", payload["visible_text"])
        self.assertIn(
            "Missing local image or frame path",
            " ".join(payload["missing_facts"]),
        )

    @unittest.skipIf(CodeExecutionToolkit is None, "code execution toolkit unavailable")
    def test_subprocess_code_execution_handles_empty_python(self):
        output = CodeExecutionToolkit(sandbox="subprocess", verbose=False).execute_code("")
        self.assertIn("Executed the code below", output)
        self.assertIn("Executed Results", output)

    def test_reasoning_code_validator_blocks_network_imports(self):
        if validate_deterministic_code is None:
            self.skipTest("reasoning code validator is unavailable")

        blocked_cases = [
            "import requests\nrequests.get('https://example.com')",
            "import httpx as h\nh.get('https://example.com')",
            "from urllib import request\nrequest.urlopen('https://example.com')",
            "import aiohttp\nprint(aiohttp.ClientSession)",
            "import socket\nsocket.socket()",
            "mod = __import__('requests')",
            "import importlib\nimportlib.import_module('requests')",
        ]
        for code in blocked_cases:
            with self.subTest(code=code):
                reason = validate_deterministic_code(code)
                self.assertIsNotNone(reason)

    def test_reasoning_code_validator_blocks_process_env_writes_and_metadata(self):
        if validate_deterministic_code is None:
            self.skipTest("reasoning code validator is unavailable")

        blocked_cases = [
            "import subprocess\nsubprocess.run(['echo', 'x'])",
            "import os\nos.system('echo x')",
            "import os\nprint(os.environ.get('OPENAI_API_KEY'))",
            "open('/tmp/owl_reasoning_should_not_write.txt', 'w').write('x')",
            "from pathlib import Path\nPath('/tmp/owl_reasoning_should_not_write.txt').write_text('x')",
            "import os\nprint(os.listdir('data/OmniGAIA'))",
            "print(open('data/OmniGAIA/test_metadata/foo.json').read())",
        ]
        for code in blocked_cases:
            with self.subTest(code=code):
                reason = validate_deterministic_code(code)
                self.assertIsNotNone(reason)

    def test_reasoning_code_runner_allows_offline_deterministic_work(self):
        if run_deterministic_code_safely is None:
            self.skipTest("reasoning code runner is unavailable")

        date_output = run_deterministic_code_safely(
            "from datetime import date\n"
            "print((date(2026, 5, 6) - date(2026, 5, 1)).days)"
        )
        self.assertIn("> Executed Results:\n5", date_output)

        url_text_output = run_deterministic_code_safely(
            "import re\n"
            "text = 'Evidence page: https://example.com/report with 42%.'\n"
            "print(re.findall(r'https?://\\\\S+', text)[0])\n"
            "print(re.findall(r'\\\\d+%', text)[0])"
        )
        self.assertIn("https://example.com/report", url_text_output)
        self.assertIn("42%", url_text_output)

    def test_reasoning_code_runner_allows_inline_pandas_numpy(self):
        if run_deterministic_code_safely is None:
            self.skipTest("reasoning code runner is unavailable")
        if importlib.util.find_spec("pandas") is None or importlib.util.find_spec("numpy") is None:
            self.skipTest("pandas/numpy are unavailable")

        output = run_deterministic_code_safely(
            "import numpy as np\n"
            "import pandas as pd\n"
            "df = pd.DataFrame({'value': [3, 1, 2]})\n"
            "print(int(np.sum(df['value'])))\n"
            "print(df.sort_values('value')['value'].tolist())"
        )
        self.assertIn("> Executed Results:\n6", output)
        self.assertIn("[1, 2, 3]", output)

    def test_reasoning_agent_is_configured_without_tools(self):
        if REASONING_AGENT_TOOLS is None or DEFAULT_REASONING_AGENT_PROMPT is None:
            self.skipTest("planner dependencies are unavailable")

        self.assertEqual(list(REASONING_AGENT_TOOLS), [])
        self.assertIn("configured without tools", DEFAULT_REASONING_AGENT_PROMPT)
        self.assertIn("do not request or call any tool", DEFAULT_REASONING_AGENT_PROMPT)
        self.assertNotIn("execute_deterministic_code", DEFAULT_REASONING_AGENT_PROMPT)
        source = (ROOT / "run_gaia_workforce_vllm_planner.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("tools=list(REASONING_AGENT_TOOLS)", source)

    def test_reasoning_skill_routing_avoids_media_extraction(self):
        if SkillManager is None:
            self.skipTest("SkillManager is unavailable")

        manager = SkillManager.from_path(str(ROOT / "skills"))
        routes = manager.route_task_skills(
            "Inspect the provided image /tmp/frame.jpg and perform OCR on the visible text.",
            targets=["image_visual_ocr_agent", "reasoning_coding_agent"],
        )
        self.assertIn("image_visual_ocr_agent", routes["image_visual_ocr_agent"])
        self.assertEqual(routes["reasoning_coding_agent"], [])

    def test_reasoning_skill_routing_accepts_complete_calculation(self):
        if SkillManager is None:
            self.skipTest("SkillManager is unavailable")

        manager = SkillManager.from_path(str(ROOT / "skills"))
        routes = manager.route_task_skills(
            "Calculate the number of days between March 26, 2011 and November 15, 2012.",
            targets=["reasoning_coding_agent", "web_agent"],
        )
        self.assertIn("reasoning_coding_agent", routes["reasoning_coding_agent"])
        self.assertEqual(routes["web_agent"], [])

    def test_mcp_quality_policy_and_tool_filters(self):
        low_policy = server_policy({"quality": "low"})
        self.assertEqual(low_policy["quality"], "low")
        self.assertFalse(cfg_quality_enabled({"quality": "low"}))
        self.assertTrue(
            cfg_quality_enabled({"quality": "low", "allow_low_quality": True})
        )

        policy = server_policy(
            {
                "quality": "high",
                "tool_allowlist": ["search_and_fetch_pages", "fetch_url_text"],
                "tool_blocklist": ["fetch_url_text"],
                "tool_priority": ["search_and_fetch_pages"],
            }
        )
        filtered = filter_tools_by_policy(
            [
                FakeTool("search_and_fetch_pages"),
                FakeTool("fetch_url_text"),
                FakeTool("browse_url"),
            ],
            policy,
        )
        self.assertEqual([tool.get_function_name() for tool in filtered], ["search_and_fetch_pages"])
        self.assertEqual(policy["tool_priority_index"]["search_and_fetch_pages"], 0)

    def test_web_mcp_runtime_config_injects_proxy_env(self):
        if _materialize_enabled_config is None:
            self.skipTest("mcp support dependencies are unavailable")

        source_config = {
            "mcpServers": {
                "fetch_local": {
                    "enabled": True,
                    "agent_roles": ["web"],
                    "command": "python",
                    "args": ["-m", "mcp_server_fetch"],
                    "env": {
                        "HTTP_PROXY": "",
                        "HTTPS_PROXY": "",
                        "NO_PROXY": "internal.test",
                    },
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "mcp.json"
            config_path.write_text(json.dumps(source_config), encoding="utf-8")
            env = {
                "OWL_MCP_RUNTIME_CONFIG_DIR": tmpdir,
                "OWL_PROXY": "http://127.0.0.1:7897",
                "OWL_HTTP_PROXY": "http://127.0.0.1:7897",
                "OWL_HTTPS_PROXY": "http://127.0.0.1:7897",
            }
            with patch.dict(os.environ, env, clear=False):
                runtime_path = _materialize_enabled_config(config_path, role="web")

            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            runtime_env = runtime["mcpServers"]["fetch_local"]["env"]
        self.assertEqual(runtime_env["HTTP_PROXY"], "http://127.0.0.1:7897")
        self.assertEqual(runtime_env["http_proxy"], "http://127.0.0.1:7897")
        self.assertEqual(runtime_env["HTTPS_PROXY"], "http://127.0.0.1:7897")
        self.assertEqual(runtime_env["https_proxy"], "http://127.0.0.1:7897")
        self.assertIn("internal.test", runtime_env["NO_PROXY"])
        self.assertIn("localhost", runtime_env["NO_PROXY"])
        self.assertIn("127.0.0.1", runtime_env["NO_PROXY"])
        self.assertEqual(runtime_env["NO_PROXY"], runtime_env["no_proxy"])

    def test_non_web_mcp_runtime_config_does_not_inject_proxy_env(self):
        if _materialize_enabled_config is None:
            self.skipTest("mcp support dependencies are unavailable")

        source_config = {
            "mcpServers": {
                "document_fetch": {
                    "enabled": True,
                    "agent_roles": ["document"],
                    "command": "python",
                    "args": ["-m", "mcp_server_fetch"],
                    "env": {
                        "HTTP_PROXY": "",
                        "HTTPS_PROXY": "",
                    },
                }
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            config_path = Path(tmpdir) / "mcp.json"
            config_path.write_text(json.dumps(source_config), encoding="utf-8")
            env = {
                "OWL_MCP_RUNTIME_CONFIG_DIR": tmpdir,
                "OWL_PROXY": "http://127.0.0.1:7897",
            }
            with patch.dict(os.environ, env, clear=False):
                runtime_path = _materialize_enabled_config(
                    config_path,
                    role="document",
                )

            runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
            runtime_env = runtime["mcpServers"]["document_fetch"]["env"]
        self.assertEqual(runtime_env["HTTP_PROXY"], "")
        self.assertEqual(runtime_env["HTTPS_PROXY"], "")
        self.assertNotIn("http_proxy", runtime_env)

    def test_mcp_tools_keep_runtime_config_path_for_reconnect(self):
        source = (ROOT / "utils" / "mcp_support.py").read_text(encoding="utf-8")
        self.assertIn(
            'setattr(tool, "_owl_mcp_config_path", str(server_config_path))',
            source,
        )

    def test_model_api_config_can_apply_brave_api_key(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        old_firecrawl_key = os.environ.pop("FIRECRAWL_API_KEY", None)
        old_qwen_env = {
            key: os.environ.pop(key, None)
            for key in (
                "OWL_QWEN_MODEL_NAME",
                "OWL_QWEN_API_BASE_URL",
                "OWL_QWEN_API_KEY",
                "OWL_QWEN_TIMEOUT",
            )
        }
        try:
            payload = {
                "default_provider": "main",
                "media_provider": "main",
                "web": {
                    "brave_api_key": "YOUR_BRAVE_API_KEY",
                    "firecrawl_api_key": "YOUR_FIRECRAWL_API_KEY",
                },
                "providers": {
                    "main": {
                        "platform": "openai-compatible-model",
                        "model": "test-model",
                        "api_base_url": "http://example.test/v1",
                        "api_key": "model-key",
                    }
                },
            }
            config = ModelApiConfig.from_mapping(payload, path=Path("test.json"))
            config.apply_runtime_environment()
            self.assertIsNone(os.environ.get("BRAVE_API_KEY"))
            self.assertIsNone(os.environ.get("FIRECRAWL_API_KEY"))
            self.assertEqual(os.environ.get("OWL_QWEN_MODEL_NAME"), "test-model")
            self.assertEqual(os.environ.get("OWL_QWEN_API_BASE_URL"), "http://example.test/v1")
            self.assertEqual(os.environ.get("OWL_QWEN_API_KEY"), "model-key")
            self.assertFalse(config.redacted_summary()["web"]["has_brave_api_key"])
            self.assertFalse(config.redacted_summary()["web"]["has_firecrawl_api_key"])

            payload["web"]["brave_api_key"] = "brave-key"
            payload["web"]["firecrawl_api_key"] = "firecrawl-key"
            config = ModelApiConfig.from_mapping(payload, path=Path("test.json"))
            config.apply_runtime_environment()
            self.assertEqual(os.environ.get("BRAVE_API_KEY"), "brave-key")
            self.assertEqual(os.environ.get("FIRECRAWL_API_KEY"), "firecrawl-key")
            self.assertTrue(config.redacted_summary()["web"]["has_brave_api_key"])
            self.assertTrue(config.redacted_summary()["web"]["has_firecrawl_api_key"])

            os.environ["BRAVE_API_KEY"] = "existing-key"
            os.environ["FIRECRAWL_API_KEY"] = "existing-firecrawl-key"
            payload["web"]["brave_api_key"] = "new-key"
            payload["web"]["firecrawl_api_key"] = "new-firecrawl-key"
            config = ModelApiConfig.from_mapping(payload, path=Path("test.json"))
            config.apply_runtime_environment()
            self.assertEqual(os.environ.get("BRAVE_API_KEY"), "existing-key")
            self.assertEqual(os.environ.get("FIRECRAWL_API_KEY"), "existing-firecrawl-key")
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key
            else:
                os.environ.pop("BRAVE_API_KEY", None)
            if old_firecrawl_key is not None:
                os.environ["FIRECRAWL_API_KEY"] = old_firecrawl_key
            else:
                os.environ.pop("FIRECRAWL_API_KEY", None)
            for key, value in old_qwen_env.items():
                if value is not None:
                    os.environ[key] = value
                else:
                    os.environ.pop(key, None)

    @unittest.skipIf(plan_search_queries is None, "web search toolkit dependencies are not installed")
    def test_web_search_query_planner_keeps_distinctive_clues(self):
        queries = plan_search_queries(
            'Find the methodology for "top advertisers" 61% mobile optimized study in 2015',
            max_queries=3,
        )
        self.assertLessEqual(len(queries), 3)
        self.assertTrue(any('"top advertisers"' in query for query in queries))
        self.assertTrue(any("61" in query or "2015" in query for query in queries))

    def test_mcp_query_relaxation_has_no_domain_specific_rewrites(self):
        try:
            from script.omnigaia_media_mcp_server import _relax_query
        except ModuleNotFoundError as exc:
            self.skipTest(str(exc))

        variants = _relax_query("79% top advertisers mobile-optimized website")
        rendered = "\n".join(variants)
        self.assertNotIn("top 1000 advertisers", rendered)
        self.assertFalse(any(query.startswith("MediaPost ") for query in variants))
        self.assertFalse(any(query.startswith("AdAge ") for query in variants))
        self.assertIn("79% top advertisers mobile optimized website", variants)

    @unittest.skipIf(extract_required_facts is None, "web search toolkit dependencies are not installed")
    def test_web_required_fact_extraction_detects_sample_size_lookup(self):
        question = (
            "Given P = 79%, find the total sample size, the number of "
            "advertisers analyzed in the study methodology, and return it as "
            "a plain integer."
        )
        required = extract_required_facts(question)
        known = extract_known_facts(question)
        self.assertEqual(known["percentage"], 79)
        self.assertEqual(required[0]["name"], "sample_size")
        self.assertEqual(required[0]["type"], "integer")
        self.assertIn("Opened page text", required[0]["evidence_requirement"])

    @unittest.skipIf(extract_required_facts is None, "web search toolkit dependencies are not installed")
    def test_web_required_fact_extraction_detects_generic_exact_date_lookup(self):
        question = (
            "Using visual clues from the image (UNITE, NO CUTS, London Eye), "
            "search for exact date of large anti-cuts protest in London. "
            "Return exact date and source URL/citation."
        )
        required = extract_required_facts(question)
        self.assertEqual(len(required), 1)
        self.assertEqual(required[0]["type"], "date")
        self.assertIn("date", required[0]["name"])
        self.assertIn("london", required[0]["anchors"])
        self.assertIn("protest", required[0]["anchors"])

    @unittest.skipIf(extract_required_facts is None, "web search toolkit dependencies are not installed")
    def test_web_required_fact_extraction_accepts_explicit_required_fact_contract(self):
        question = "\n".join(
            [
                "Known: P = 79%",
                "Need: N = total sample size",
                "Type: integer",
                "Evidence requirement: opened page content must support this number.",
            ]
        )
        required = extract_required_facts(question)
        known = extract_known_facts(question)
        self.assertEqual(known["percentage"], 79)
        self.assertEqual(required[0]["name"], "sample_size")
        self.assertEqual(required[0]["type"], "integer")
        self.assertEqual(required[0]["description"], "total sample size")
        self.assertEqual(required[0]["anchors"], ["79"])

    @unittest.skipIf(filter_candidate_sources is None, "web search toolkit dependencies are not installed")
    def test_web_source_filter_dedupes_without_domain_allow_or_deny_lists(self):
        sources = filter_candidate_sources(
            [
                {
                    "title": "Coupon page",
                    "url": "https://example.com/coupon?utm_source=x",
                    "snippet": "promo code",
                },
                {
                    "title": "Official report methodology",
                    "url": "https://agency.gov/report#section",
                    "snippet": "The study methodology and sample size are documented here.",
                },
                {
                    "title": "Official report duplicate",
                    "url": "https://agency.gov/report",
                    "snippet": "duplicate",
                },
            ],
            max_sources=2,
            require_official=True,
        )
        self.assertEqual(len(sources), 2)
        self.assertEqual(sources[0]["url"], "https://agency.gov/report")
        self.assertEqual(sources[1]["url"], "https://example.com/coupon")

    @unittest.skipIf(
        _parse_brave_answers_stream_text is None,
        "web search toolkit dependencies are not installed",
    )
    def test_brave_answers_stream_parser_extracts_answer_citations_and_usage(self):
        citation = {
            "url": "https://nasa.gov/artemis-i",
            "title": "NASA Artemis I",
            "snippet": "NASA states Artemis I launched on November 16, 2022.",
        }
        stream = "\n".join(
            [
                'data: {"choices":[{"delta":{"content":"Artemis I launched on "}}]}',
                (
                    "data: "
                    + json.dumps(
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "content": (
                                            "November 16, 2022."
                                            f"<citation>{json.dumps(citation)}</citation>"
                                        )
                                    }
                                }
                            ]
                        }
                    )
                ),
                'data: {"choices":[{"delta":{"content":"<usage>{\\"prompt_tokens\\":3}</usage>"}}]}',
                "data: [DONE]",
            ]
        )

        parsed = _parse_brave_answers_stream_text(stream, query="Artemis I launch date")

        self.assertEqual(parsed["answer"], "Artemis I launched on November 16, 2022.")
        self.assertEqual(parsed["usage"]["prompt_tokens"], 3)
        self.assertEqual(parsed["citations"][0]["url"], "https://nasa.gov/artemis-i")
        self.assertEqual(parsed["citations"][0]["queries"], ["Artemis I launch date"])

    @unittest.skipIf(
        _rank_candidate_sources is None or _source_relevance_score is None,
        "web search toolkit dependencies are not installed",
    )
    def test_source_score_uses_task_signals_not_domain_lists(self):
        question = "Find the exact Artemis I launch date from an official source."
        required = extract_required_facts(question)
        nasa_source = {
            "url": "https://www.nasa.gov/artemis-i",
            "title": "NASA Artemis I official launch date",
            "snippet": "Artemis I launched on November 16, 2022.",
            "citation_count": 1,
            "queries": ["Artemis I launch date"],
        }
        reddit_source = {
            "url": "https://www.reddit.com/r/space/comments/artemis",
            "title": "NASA Artemis I official launch date",
            "snippet": "Artemis I launched on November 16, 2022.",
            "citation_count": 1,
            "queries": ["Artemis I launch date"],
        }

        self.assertEqual(
            _source_relevance_score(nasa_source, question, required),
            _source_relevance_score(reddit_source, question, required),
        )
        repeated_source = dict(
            reddit_source,
            citation_count=3,
            queries=["Artemis I launch date", "NASA Artemis date", "Artemis I when"],
        )
        self.assertGreater(
            _source_relevance_score(repeated_source, question, required),
            _source_relevance_score(reddit_source, question, required),
        )
        conflict_source = dict(nasa_source, summary_conflict=True)
        self.assertEqual(
            _source_relevance_score(conflict_source, question, required),
            _source_relevance_score(nasa_source, question, required) - 4,
        )

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_opened_page_without_target_fact_does_not_create_found_fact(self):
        toolkit = WebSearchAgentToolkit(FakeSearchToolkit(), FakeDocumentToolkit())
        question = (
            "P = 79%. Find the total sample size for the top advertisers "
            "mobile optimized website methodology."
        )
        required = extract_required_facts(question)
        facts = {}
        evidence = []
        page_record = {"url": "https://example.org/roundup", "title": "Roundup"}

        toolkit._append_heuristic_fact_evidence(
            page_text=(
                "This opened page discusses mobile marketing strategy and mentions "
                "websites, but it never states the advertiser count for the 79 "
                "percent methodology. The content is long enough to be readable."
            ),
            question=question,
            required_facts=required,
            source={"url": "https://example.org/roundup", "title": "Roundup"},
            page_record=page_record,
            facts=facts,
            evidence=evidence,
        )

        self.assertEqual(facts, {})
        self.assertEqual(evidence, [])

    @unittest.skipIf(
        _parse_fact_and_plan_decision is None,
        "web search toolkit dependencies are not installed",
    )
    def test_fact_plan_parser_skips_nonmatching_object_before_valid_json(self):
        raw = (
            'debug: {"debug": true}\n'
            'result: {"known_facts": {"brand": "NAYA"}, '
            '"target_facts": [{"name": "source_city", "anchors": ["NAYA"]}], '
            '"research_plan": [{"step_goal": "find source city"}]}'
        )

        decision = _parse_fact_and_plan_decision(raw)
        self.assertEqual(decision["known_facts"]["brand"], "NAYA")
        self.assertEqual(decision["target_facts"][0]["name"], "source_city")

    @unittest.skipIf(
        _parse_fact_and_plan_decision is None,
        "web search toolkit dependencies are not installed",
    )
    def test_fact_plan_parse_failure_keeps_error_position_context(self):
        marker = "UNESCAPED_QUOTE_CONTEXT"
        bad_response = (
            '{"known_facts": {}, "target_facts": [], "research_plan": [], '
            '"anchors": [], "reasoning": "'
            + ("x" * 1500)
            + marker
            + ' " broken"}'
        )
        self.assertNotIn(marker, bad_response[:200])

        decision = _parse_fact_and_plan_decision(bad_response)
        reasoning = decision["reasoning"]

        self.assertIn("JSONDecodeError", reasoning)
        self.assertIn("pos", reasoning)
        self.assertIn("response_length", reasoning)
        self.assertIn(marker, reasoning)

    @unittest.skipIf(
        _normalize_query_candidates is None,
        "web search toolkit dependencies are not installed",
    )
    def test_query_parser_skips_nonmatching_object_before_query_json(self):
        raw = 'debug {"debug": true}\nfinal {"queries": ["NAYA Mirabel source"]}'

        self.assertEqual(
            _normalize_query_candidates(raw, max_queries=2),
            ["NAYA Mirabel source"],
        )

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_search_evidence_requires_brave_and_ignores_mcp_without_key(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            query_planner = FakeQueryPlanner(["sample size"])
            target_fact_extractor = FakeTargetFactExtractor(
                {
                    "target_facts": [
                        {
                            "name": "sample_size",
                            "type": "integer",
                            "description": "total sample size",
                            "anchors": ["61 percent", "advertisers"],
                            "evidence_requirement": "opened page text must state the sample size",
                        }
                    ],
                    "anchors": ["61 percent", "advertisers"],
                    "known_facts": {},
                    "reasoning": "test fixture",
                }
            )
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Official sample methodology",
                        "   URL: https://agency.gov/report",
                        "   Snippet: Methodology page with advertiser sample size.",
                    ]
                ),
            )
            mcp_fetch = CallableFakeTool(
                "fetch_url_text",
                "Fetched text snapshot for https://agency.gov/report\n"
                "Title: Official sample methodology\n"
                "Preview: The methodology analyzed 100 top advertisers and 61 percent lacked mobile optimized sites.",
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=""),
                mcp_tools=[mcp_search, mcp_fetch],
                query_planner=query_planner,
                target_fact_extractor=target_fact_extractor,
            )
            payload = json.loads(
                toolkit.web_search_evidence(
                    "What sample size produced the 61 percent statistic?",
                    max_queries=1,
                    max_hops=1,
                )
            )
            self.assertTrue(target_fact_extractor.calls)
            self.assertTrue(query_planner.calls)
            self.assertFalse(mcp_search.calls)
            self.assertFalse(mcp_fetch.calls)
            self.assertEqual(
                set(payload),
                {
                    "raw_observation",
                    "missing_facts",
                    "evidence_status",
                    "can_finalize",
                    "failure_reason",
                },
            )
            self.assertFalse(payload["can_finalize"])
            self.assertIn("sample_size", payload["missing_facts"])
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_search_evidence_active_flow_uses_target_query_judge_not_summarizer(self):
        old_key = os.environ.get("BRAVE_API_KEY")
        try:
            llm_query = '79% "top advertisers" "mobile optimized site" sample size'
            source_url = "https://google.example/mobile-study"
            query_planner = FakeQueryPlanner([llm_query])
            target_fact_extractor = FakeTargetFactExtractor(
                {
                    "target_facts": [
                        {
                            "name": "sample_size",
                            "type": "integer",
                            "description": "total number of advertisers analyzed",
                            "anchors": ["79 percent", "top advertisers", "mobile optimized"],
                            "evidence_requirement": "opened page text must state the number of advertisers analyzed",
                        }
                    ],
                    "anchors": ["79 percent", "top advertisers", "mobile optimized"],
                    "known_facts": {},
                    "reasoning": "test fixture",
                }
            )
            search_toolkit = FakeSearchToolkit(
                results_by_query={
                    llm_query: [
                        {
                            "title": "Google mobile ads methodology",
                            "url": source_url,
                            "description": "Candidate source for the 79 percent top advertisers statistic.",
                        }
                    ]
                }
            )
            page_text = (
                "Google Mobile Ads methodology says the team looked at top "
                "1,000 advertisers and found 79 percent did not have mobile "
                "optimized sites. This opened page text is long enough to "
                "support the requested sample size integer."
            )
            judge = FakeEvidenceJudge(
                {
                    "facts": {"sample_size": 1000},
                    "evidence": [
                        {
                            "supports_fact": "sample_size",
                            "value": 1000,
                            "quote_or_summary": "looked at top 1,000 advertisers and found 79 percent did not have mobile optimized sites",
                            "anchor_coverage": ["79 percent", "top advertisers"],
                            "reasoning": "The opened page supports the requested target fact.",
                        }
                    ],
                    "missing_facts": [],
                    "can_finalize": True,
                    "confidence": "high",
                }
            )
            source_summarizer = FakeSourceSummarizer()
            toolkit = WebSearchAgentToolkit(
                search_toolkit,
                FakeDocumentToolkit(text=page_text),
                query_planner=query_planner,
                target_fact_extractor=target_fact_extractor,
                evidence_judge=judge,
                source_summarizer=source_summarizer,
            )
            with patch.dict(
                os.environ,
                {"BRAVE_API_KEY": "brave-key", "FIRECRAWL_API_KEY": "firecrawl-key"},
            ), patch.object(toolkit, "_read_with_firecrawl", return_value=page_text) as read:
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "What study found that 79% of top advertisers don't have a "
                        "mobile-optimized website? I need the total sample size.",
                        max_queries=1,
                    )
                )

            self.assertTrue(target_fact_extractor.calls)
            self.assertTrue(query_planner.calls)
            self.assertEqual(search_toolkit.calls[0]["q"], llm_query)
            read.assert_called_once_with(source_url)
            self.assertTrue(judge.calls)
            self.assertFalse(source_summarizer.calls)
            self.assertEqual(query_planner.calls[0]["search_stage"], "exact_match")
            self.assertEqual(
                query_planner.calls[0]["research_state"]["target_facts"],
                ["sample_size"],
            )
            self.assertEqual(
                query_planner.calls[0]["research_state"]["missing_facts"],
                ["sample_size"],
            )
            self.assertEqual(
                set(payload),
                {
                    "raw_observation",
                    "missing_facts",
                    "evidence_status",
                    "can_finalize",
                    "failure_reason",
                },
            )
            self.assertEqual(payload["evidence_status"], "final")
            self.assertTrue(payload["can_finalize"])
            self.assertIn("sample_size", payload["raw_observation"])
            self.assertIn("1000", payload["raw_observation"])
            self.assertNotIn(llm_query, payload["raw_observation"])
            self.assertNotIn(source_url, payload["raw_observation"])
        finally:
            if old_key is None:
                os.environ.pop("BRAVE_API_KEY", None)
            else:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_fact_plan_replan_waits_for_remaining_planned_steps(self):
        class FakeFactPlanExtractor:
            def __init__(self):
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs.get("missing_facts"):
                    return {
                        "target_facts": kwargs.get("target_facts") or [],
                        "research_plan": [
                            {
                                "step_goal": "unwanted duplicate replan step",
                                "search_terms": ["duplicate query"],
                                "prerequisite": None,
                                "target_fact_names": list(kwargs.get("missing_facts") or []),
                            }
                        ],
                    }
                return {
                    "target_facts": [
                        {
                            "name": "source_city",
                            "type": "string",
                            "description": "NAYA source city",
                            "anchors": ["NAYA"],
                            "evidence_requirement": "opened page must name the source city",
                        },
                        {
                            "name": "source_lat",
                            "type": "scalar",
                            "description": "latitude of the source city",
                            "anchors": ["Mirabel"],
                            "evidence_requirement": "opened page must provide latitude",
                        },
                        {
                            "name": "source_lon",
                            "type": "scalar",
                            "description": "longitude of the source city",
                            "anchors": ["Mirabel"],
                            "evidence_requirement": "opened page must provide longitude",
                        },
                        {
                            "name": "community_lat",
                            "type": "scalar",
                            "description": "latitude of Norway House",
                            "anchors": ["Norway House"],
                            "evidence_requirement": "opened page must provide latitude",
                        },
                        {
                            "name": "community_lon",
                            "type": "scalar",
                            "description": "longitude of Norway House",
                            "anchors": ["Norway House"],
                            "evidence_requirement": "opened page must provide longitude",
                        },
                    ],
                    "anchors": ["NAYA", "Norway House"],
                    "research_plan": [
                        {
                            "step_goal": "Find NAYA source city",
                            "search_terms": ["NAYA source city"],
                            "prerequisite": None,
                            "target_fact_names": ["source_city"],
                        },
                        {
                            "step_goal": "Find Mirabel coordinates",
                            "search_terms": ["Mirabel coordinates"],
                            "prerequisite": "Find NAYA source city",
                            "target_fact_names": ["source_lat", "source_lon"],
                        },
                        {
                            "step_goal": "Find Norway House coordinates",
                            "search_terms": ["Norway House coordinates"],
                            "prerequisite": None,
                            "target_fact_names": ["community_lat", "community_lon"],
                        },
                    ],
                }

        class URLRoutingJudge:
            def __init__(self):
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                url = kwargs["source"]["url"]
                if url.endswith("/naya-source"):
                    return {
                        "facts": {"source_city": "Mirabel"},
                        "evidence": [
                            {
                                "supports_fact": "source_city",
                                "value": "Mirabel",
                                "quote_or_summary": "NAYA water source is Mirabel.",
                            }
                        ],
                        "missing_facts": [],
                        "can_finalize": True,
                        "confidence": "high",
                    }
                if url.endswith("/mirabel-coordinates"):
                    return {
                        "facts": {"source_lat": 45.65, "source_lon": -74.0833},
                        "evidence": [
                            {
                                "supports_fact": "source_lat",
                                "value": 45.65,
                                "quote_or_summary": "Mirabel latitude is 45.65.",
                            },
                            {
                                "supports_fact": "source_lon",
                                "value": -74.0833,
                                "quote_or_summary": "Mirabel longitude is -74.0833.",
                            },
                        ],
                        "missing_facts": [],
                        "can_finalize": True,
                        "confidence": "high",
                    }
                return {
                    "facts": {"community_lat": 53.99, "community_lon": -97.815},
                    "evidence": [
                        {
                            "supports_fact": "community_lat",
                            "value": 53.99,
                            "quote_or_summary": "Norway House latitude is 53.99.",
                        },
                        {
                            "supports_fact": "community_lon",
                            "value": -97.815,
                            "quote_or_summary": "Norway House longitude is -97.815.",
                        },
                    ],
                    "missing_facts": [],
                    "can_finalize": True,
                    "confidence": "high",
                }

        source_texts = {
            "https://example.test/naya-source": (
                "This opened source page describes NAYA bottled water and states "
                "that the water source city is Mirabel, Quebec. The page text is "
                "long enough to be treated as meaningful opened-page evidence."
            ),
            "https://example.test/mirabel-coordinates": (
                "This opened coordinate page states that Mirabel has latitude "
                "45.65 and longitude -74.0833. The page text is long enough to "
                "be treated as meaningful opened-page evidence."
            ),
            "https://example.test/norway-house-coordinates": (
                "This opened coordinate page states that Norway House has "
                "latitude 53.99 and longitude -97.815. The page text is long "
                "enough to be treated as meaningful opened-page evidence."
            ),
        }
        search_toolkit = FakeSearchToolkit(
            results_by_query={
                "NAYA source city": [
                    {
                        "title": "NAYA source",
                        "url": "https://example.test/naya-source",
                        "description": "NAYA water source is Mirabel.",
                    }
                ],
                "Mirabel coordinates": [
                    {
                        "title": "Mirabel coordinates",
                        "url": "https://example.test/mirabel-coordinates",
                        "description": "Mirabel latitude longitude.",
                    }
                ],
                "Norway House coordinates": [
                    {
                        "title": "Norway House coordinates",
                        "url": "https://example.test/norway-house-coordinates",
                        "description": "Norway House latitude longitude.",
                    }
                ],
            }
        )
        fact_plan = FakeFactPlanExtractor()
        judge = URLRoutingJudge()
        toolkit = WebSearchAgentToolkit(
            search_toolkit,
            FakeDocumentToolkit(),
            evidence_judge=judge,
            fact_plan_extractor=fact_plan,
        )

        with patch.dict(
            os.environ,
            {"BRAVE_API_KEY": "brave-key", "FIRECRAWL_API_KEY": "firecrawl-key"},
        ), patch.object(
            toolkit,
            "_read_with_firecrawl",
            side_effect=lambda url: source_texts[url],
        ):
            payload = json.loads(
                toolkit.web_search_evidence(
                    "Find NAYA source city and coordinates for it plus Norway House.",
                    max_queries=1,
                    max_sources=1,
                )
            )

        self.assertEqual(len(fact_plan.calls), 1)
        self.assertEqual(
            [call["q"] for call in search_toolkit.calls],
            ["NAYA source city", "Mirabel coordinates", "Norway House coordinates"],
        )
        self.assertEqual(payload["missing_facts"], [])
        self.assertEqual(payload["evidence_status"], "final")
        self.assertIn("source_city", payload["raw_observation"])
        self.assertIn("community_lon", payload["raw_observation"])

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_fact_plan_substitutes_suffix_placeholder_from_found_fact(self):
        class PlaceholderFactPlanExtractor:
            def __call__(self, **kwargs):
                return {
                    "target_facts": [
                        {
                            "name": "naya_source_city",
                            "type": "string",
                            "description": "NAYA source city",
                            "anchors": ["NAYA"],
                            "evidence_requirement": "opened page must name the source city",
                        },
                        {
                            "name": "source_city_coordinates",
                            "type": "string",
                            "description": "coordinates for the source city",
                            "anchors": ["Mirabel"],
                            "evidence_requirement": "opened page must provide coordinates",
                        },
                    ],
                    "anchors": ["NAYA"],
                    "research_plan": [
                        {
                            "step_goal": "Find NAYA source city",
                            "search_terms": ["NAYA water source city"],
                            "prerequisite": None,
                            "target_fact_names": ["naya_source_city"],
                        },
                        {
                            "step_goal": "Find coordinates for source city",
                            "search_terms": ["[source_city] coordinates"],
                            "prerequisite": "Find NAYA source city",
                            "target_fact_names": ["source_city_coordinates"],
                        },
                    ],
                }

        class PlaceholderJudge:
            def __call__(self, **kwargs):
                url = kwargs["source"]["url"]
                if url.endswith("/naya-source"):
                    return {
                        "facts": {"naya_source_city": "Mirabel"},
                        "evidence": [
                            {
                                "supports_fact": "naya_source_city",
                                "value": "Mirabel",
                                "quote_or_summary": "NAYA water source city is Mirabel.",
                            }
                        ],
                        "missing_facts": [],
                        "can_finalize": True,
                        "confidence": "high",
                    }
                return {
                    "facts": {"source_city_coordinates": "45.65, -74.0833"},
                    "evidence": [
                        {
                            "supports_fact": "source_city_coordinates",
                            "value": "45.65, -74.0833",
                            "quote_or_summary": "Mirabel coordinates are 45.65, -74.0833.",
                        }
                    ],
                    "missing_facts": [],
                    "can_finalize": True,
                    "confidence": "high",
                }

        source_texts = {
            "https://example.test/naya-source": (
                "This opened source page states that NAYA water source city is "
                "Mirabel. It describes the bottled water brand, the spring source, "
                "and the production context in enough detail for the page text to "
                "be treated as meaningful opened-page evidence by the web reader."
            ),
            "https://example.test/mirabel-coordinates": (
                "This opened coordinate page states that Mirabel coordinates are "
                "45.65, -74.0833. It includes location details, latitude, longitude, "
                "and surrounding regional context in enough detail for meaningful "
                "opened-page evidence."
            ),
        }
        search_toolkit = FakeSearchToolkit(
            results_by_query={
                "NAYA water source city": [
                    {
                        "title": "NAYA source city",
                        "url": "https://example.test/naya-source",
                        "description": "NAYA source city is Mirabel.",
                    }
                ],
                "Mirabel coordinates": [
                    {
                        "title": "Mirabel coordinates",
                        "url": "https://example.test/mirabel-coordinates",
                        "description": "Mirabel latitude longitude.",
                    }
                ],
            }
        )
        toolkit = WebSearchAgentToolkit(
            search_toolkit,
            FakeDocumentToolkit(),
            evidence_judge=PlaceholderJudge(),
            fact_plan_extractor=PlaceholderFactPlanExtractor(),
        )

        with patch.dict(
            os.environ,
            {"BRAVE_API_KEY": "brave-key", "FIRECRAWL_API_KEY": "firecrawl-key"},
        ), patch.object(
            toolkit,
            "_read_with_firecrawl",
            side_effect=lambda url: source_texts[url],
        ):
            payload = json.loads(
                toolkit.web_search_evidence(
                    "Find NAYA source city and coordinates.",
                    max_queries=1,
                    max_sources=1,
                )
            )

        self.assertEqual(
            [call["q"] for call in search_toolkit.calls],
            ["NAYA water source city", "Mirabel coordinates"],
        )
        self.assertEqual(payload["missing_facts"], [])
        self.assertIn("source_city_coordinates", payload["raw_observation"])

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_fact_plan_second_hop_generates_new_queries(self):
        class OneStepFactPlanExtractor:
            def __call__(self, **kwargs):
                return {
                    "target_facts": [
                        {
                            "name": "naya_source_city",
                            "type": "string",
                            "description": "NAYA source city",
                            "anchors": ["NAYA"],
                            "evidence_requirement": "opened page must name the source city",
                        }
                    ],
                    "anchors": ["NAYA"],
                    "research_plan": [
                        {
                            "step_goal": "Find NAYA source city",
                            "search_terms": ["NAYA water source city"],
                            "prerequisite": None,
                            "target_fact_names": ["naya_source_city"],
                        }
                    ],
                }

        class SecondHopQueryPlanner:
            def __init__(self):
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs.get("hop") > 1:
                    return ["NAYA water source city", "NAYA spring origin city"]
                return ["NAYA water source city"]

        class SourceCityJudge:
            def __call__(self, **kwargs):
                return {
                    "facts": {"naya_source_city": "Mirabel"},
                    "evidence": [
                        {
                            "supports_fact": "naya_source_city",
                            "value": "Mirabel",
                            "quote_or_summary": "NAYA spring origin city is Mirabel.",
                        }
                    ],
                    "missing_facts": [],
                    "can_finalize": True,
                    "confidence": "high",
                }

        search_toolkit = FakeSearchToolkit(
            results_by_query={
                "NAYA water source city": [],
                "NAYA spring origin city": [
                    {
                        "title": "NAYA spring origin",
                        "url": "https://example.test/naya-origin",
                        "description": "NAYA spring origin city is Mirabel.",
                    }
                ],
            }
        )
        query_planner = SecondHopQueryPlanner()
        toolkit = WebSearchAgentToolkit(
            search_toolkit,
            FakeDocumentToolkit(),
            evidence_judge=SourceCityJudge(),
            fact_plan_extractor=OneStepFactPlanExtractor(),
            query_planner=query_planner,
        )

        with patch.dict(
            os.environ,
            {"BRAVE_API_KEY": "brave-key", "FIRECRAWL_API_KEY": "firecrawl-key"},
        ), patch.object(
            toolkit,
            "_read_with_firecrawl",
            return_value=(
                "This opened page explains that the NAYA spring origin city is "
                "Mirabel. It includes enough page context about the water source, "
                "brand, and location to count as meaningful opened-page evidence."
            ),
        ):
            payload = json.loads(
                toolkit.web_search_evidence(
                    "Find NAYA source city.",
                    max_queries=1,
                    max_sources=1,
                )
            )

        self.assertEqual(
            [call["q"] for call in search_toolkit.calls],
            ["NAYA water source city", "NAYA spring origin city"],
        )
        hop_two_calls = [call for call in query_planner.calls if call.get("hop") == 2]
        self.assertTrue(hop_two_calls)
        self.assertIn("NAYA water source city", hop_two_calls[0]["previous_queries"])
        self.assertEqual(payload["missing_facts"], [])
        self.assertIn("naya_source_city", payload["raw_observation"])

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_fact_plan_runs_independent_steps_before_replan(self):
        class PartialFactPlanExtractor:
            def __init__(self):
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                if kwargs.get("missing_facts"):
                    return {
                        "target_facts": kwargs.get("target_facts") or [],
                        "research_plan": [
                            {
                                "step_goal": "Find missing source city",
                                "search_terms": ["NAYA source city recovery"],
                                "prerequisite": None,
                                "target_fact_names": ["source_city"],
                            }
                        ],
                    }
                return {
                    "target_facts": [
                        {
                            "name": "source_city",
                            "type": "string",
                            "description": "source city not covered by current plan",
                            "anchors": ["NAYA"],
                            "evidence_requirement": "opened page must name the city",
                        },
                        {
                            "name": "community_lat",
                            "type": "scalar",
                            "description": "latitude of Norway House",
                            "anchors": ["Norway House"],
                            "evidence_requirement": "opened page must provide latitude",
                        },
                        {
                            "name": "community_lon",
                            "type": "scalar",
                            "description": "longitude of Norway House",
                            "anchors": ["Norway House"],
                            "evidence_requirement": "opened page must provide longitude",
                        },
                    ],
                    "anchors": ["NAYA", "Norway House"],
                    "research_plan": [
                        {
                            "step_goal": "Broken source-city step",
                            "search_terms": ["NAYA missing page"],
                            "prerequisite": None,
                            "target_fact_names": ["source_city"],
                        },
                        {
                            "step_goal": "Find Norway House coordinates",
                            "search_terms": ["Norway House coordinates"],
                            "prerequisite": None,
                            "target_fact_names": ["community_lat", "community_lon"],
                        },
                    ],
                }

        class CommunityOnlyJudge:
            def __init__(self):
                self.calls = []

            def __call__(self, **kwargs):
                self.calls.append(kwargs)
                url = kwargs["source"]["url"]
                if url.endswith("/norway-house-coordinates"):
                    return {
                        "facts": {"community_lat": 53.99, "community_lon": -97.815},
                        "evidence": [
                            {
                                "supports_fact": "community_lat",
                                "value": 53.99,
                                "quote_or_summary": "Norway House latitude is 53.99.",
                            },
                            {
                                "supports_fact": "community_lon",
                                "value": -97.815,
                                "quote_or_summary": "Norway House longitude is -97.815.",
                            },
                        ],
                        "missing_facts": [],
                        "can_finalize": True,
                        "confidence": "high",
                    }
                return {
                    "facts": {},
                    "evidence": [],
                    "missing_facts": ["source_city"],
                    "can_finalize": False,
                    "confidence": "low",
                }

        source_texts = {
            "https://example.test/naya-missing": (
                "This opened source page discusses bottled water but does not "
                "state the NAYA source city. It is long enough to be meaningful."
            ),
            "https://example.test/norway-house-coordinates": (
                "This opened coordinate page states that Norway House has "
                "latitude 53.99 and longitude -97.815. It is long enough to be "
                "treated as meaningful opened-page evidence."
            ),
            "https://example.test/source-city-recovery": (
                "This opened recovery page states that the NAYA source city is "
                "Mirabel. It is long enough to be meaningful evidence."
            ),
        }
        search_toolkit = FakeSearchToolkit(
            results_by_query={
                "NAYA missing page": [
                    {
                        "title": "NAYA missing page",
                        "url": "https://example.test/naya-missing",
                        "description": "No source city here.",
                    }
                ],
                "Norway House coordinates": [
                    {
                        "title": "Norway House coordinates",
                        "url": "https://example.test/norway-house-coordinates",
                        "description": "Norway House latitude longitude.",
                    }
                ],
                "NAYA source city recovery": [
                    {
                        "title": "NAYA source city recovery",
                        "url": "https://example.test/source-city-recovery",
                        "description": "NAYA source city is Mirabel.",
                    }
                ],
            }
        )
        fact_plan = PartialFactPlanExtractor()
        toolkit = WebSearchAgentToolkit(
            search_toolkit,
            FakeDocumentToolkit(),
            evidence_judge=CommunityOnlyJudge(),
            fact_plan_extractor=fact_plan,
        )

        with patch.dict(
            os.environ,
            {"BRAVE_API_KEY": "brave-key", "FIRECRAWL_API_KEY": "firecrawl-key"},
        ), patch.object(
            toolkit,
            "_read_with_firecrawl",
            side_effect=lambda url: source_texts[url],
        ):
            payload = json.loads(
                toolkit.web_search_evidence(
                    "Find NAYA source city and Norway House coordinates.",
                    max_queries=1,
                    max_sources=1,
                )
            )

        self.assertGreaterEqual(len(fact_plan.calls), 2)
        searched_queries = [call["q"] for call in search_toolkit.calls]
        self.assertEqual(searched_queries[0], "NAYA missing page")
        self.assertIn("Norway House coordinates", searched_queries)
        self.assertIn("NAYA source city recovery", searched_queries)
        self.assertLess(
            searched_queries.index("Norway House coordinates"),
            searched_queries.index("NAYA source city recovery"),
        )
        self.assertEqual(payload["evidence_status"], "partial")
        self.assertEqual(payload["missing_facts"], ["source_city"])
        self.assertIn("community_lat", payload["raw_observation"])

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_extracts_page_supported_sample_size(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Google mobile ads methodology",
                        "   URL: https://google.example/mobile-study",
                        "   Snippet: Candidate source for the 79 percent top advertisers statistic.",
                    ]
                ),
            )
            page_text = (
                "Google Mobile Ads methodology notes that Kari Wilson said the "
                "team looked at top 1,000 advertisers and found that 79 percent "
                "did not have mobile optimized sites. This opened page text is "
                "long enough to be accepted as source content and directly "
                "supports the requested sample size integer."
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=page_text),
                mcp_tools=[mcp_search],
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology."
                    )
            )
            self.assertEqual(payload["facts"]["sample_size"], 1000)
            self.assertEqual(payload["missing_facts"], [])
            self.assertTrue(payload["can_finalize"])
            self.assertTrue(payload["can_answer"])
            self.assertFalse(payload["should_continue_search"])
            self.assertEqual(payload["decision"]["status"], "finalize")
            self.assertFalse(payload["conflicts"])
            self.assertNotIn("evidence_graph", payload)
            self.assertNotIn("research_state", payload)
            self.assertNotIn("hops", payload)
            self.assertEqual(payload["target_facts"], ["sample_size"])
            self.assertEqual(payload["sources"][0]["url"], "https://google.example/mobile-study")
            self.assertEqual(payload["sample_size"], 1000)
            self.assertIn("sample_size=1000", payload["answer_hint"])
            self.assertEqual(payload["evidence"][0]["source_text_type"], "opened_page_text")
            self.assertEqual(payload["evidence"][0]["supports_fact"], "sample_size")
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_search_methodology_stage_promotes_sample_size_queries(self):
        self.assertEqual(
            _infer_search_stage(
                hop=2,
                source_clues=["Google Mobile Ads methodology"],
                required_facts=[
                    {
                        "name": "sample_size",
                        "type": "integer",
                        "description": "total sample size",
                    }
                ],
            ),
            "methodology_sample",
        )

        queries = _stage_specific_search_queries(
            question=(
                "What study found that 79% of top advertisers don't have a "
                "mobile-optimized website? I need the total sample size."
            ),
            known_facts={"percentage": 79},
            required_facts=[
                {
                    "name": "sample_size",
                    "type": "integer",
                    "description": "total sample size",
                }
            ],
            source_clues=["Google Mobile Ads methodology"],
            search_stage="methodology_sample",
        )
        rendered = "\n".join(queries)
        self.assertNotIn("1,000", rendered)
        self.assertNotIn("top 1,000", rendered)
        self.assertIn("79%", rendered)
        self.assertIn("sample size", rendered)
        self.assertIn("top advertisers", rendered)
        self.assertIn('"Google Mobile Ads methodology"', rendered)

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_uses_agent_judge_for_required_facts(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Google mobile ads methodology",
                        "   URL: https://google.example/mobile-study",
                        "   Snippet: Candidate source for the 79 percent top advertisers statistic.",
                    ]
                ),
            )
            page_text = (
                "Google Mobile Ads methodology says the team analyzed top "
                "1,000 advertisers and found 79 percent lacked mobile "
                "optimized sites. This opened page text is long enough for "
                "the judge to inspect."
            )
            judge = FakeEvidenceJudge(
                {
                    "facts": {"sample_size": 1000},
                    "evidence": [
                        {
                            "supports_fact": "sample_size",
                            "value": 1000,
                            "quote_or_summary": "analyzed top 1,000 advertisers and found 79 percent lacked mobile optimized sites",
                            "anchor_coverage": ["79", "advertisers", "mobile optimized"],
                            "reasoning": "The page matches the planner statistic and population.",
                        }
                    ],
                    "missing_facts": [],
                    "can_finalize": True,
                    "confidence": "high",
                }
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=page_text),
                mcp_tools=[mcp_search],
                evidence_judge=judge,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology."
                    )
                )
            self.assertTrue(judge.calls)
            self.assertEqual(payload["evidence_mode"], "agent_judge")
            self.assertEqual(payload["facts"]["sample_size"], 1000)
            self.assertTrue(payload["can_finalize"])
            self.assertEqual(payload["evidence"][0]["evidence_judge"], "web_evidence_judge")
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_accepts_json_string_from_judge(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Google mobile ads methodology",
                        "   URL: https://google.example/mobile-study",
                        "   Snippet: Candidate source for the 79 percent top advertisers statistic.",
                    ]
                ),
            )
            judge = FakeEvidenceJudge(
                json.dumps(
                    {
                        "facts": {"sample_size": 1000},
                        "evidence": [
                            {
                                "supports_fact": "sample_size",
                                "value": 1000,
                                "quote_or_summary": "opened page text says the methodology analyzed 1,000 advertisers",
                                "anchor_coverage": ["79", "advertisers"],
                                "reasoning": "The opened page supports the requested sample size.",
                            }
                        ],
                        "missing_facts": [],
                        "can_finalize": True,
                        "confidence": "high",
                    }
                )
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(
                    text=(
                        "The methodology analyzed 1,000 advertisers and found "
                        "79 percent lacked mobile optimized sites. This text is "
                        "long enough for page reading and includes enough opened "
                        "page context for the evidence judge prefilter to inspect "
                        "the relevant statistic, population, and methodology."
                    )
                ),
                mcp_tools=[mcp_search],
                evidence_judge=judge,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology."
                    )
                )
            self.assertTrue(judge.calls)
            self.assertEqual(payload["facts"]["sample_size"], 1000)
            self.assertEqual(payload["evidence"][0]["evidence_judge"], "web_evidence_judge")
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_uses_heuristic_fallback_when_judge_fails(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Google mobile ads methodology",
                        "   URL: https://google.example/mobile-study",
                        "   Snippet: Candidate source for the 79 percent top advertisers mobile optimized website statistic.",
                    ]
                ),
            )
            page_text = (
                "Google Mobile Ads methodology says the team looked at top "
                "1,000 advertisers and found 79 percent did not have mobile "
                "optimized sites. This opened page text is long enough to "
                "support the requested sample size integer."
            )
            judge = FailingEvidenceJudge()
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=page_text),
                mcp_tools=[mcp_search],
                evidence_judge=judge,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology."
                    )
                )
            self.assertTrue(judge.calls)
            self.assertEqual(payload["facts"]["sample_size"], 1000)
            self.assertTrue(any("evidence_judge failed" in item for item in payload["failures"]))
            self.assertEqual(payload["evidence"][0]["evidence_judge"], "heuristic_fallback")
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_uses_source_clue_for_second_hop(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            first_query = '"79%" "top advertisers" mobile optimized'
            second_query = 'Google "79%" "top advertisers" sample size'
            query_planner = SequencedQueryPlanner([[first_query], [second_query]])

            def search_handler(**kwargs):
                query = kwargs.get("query", "")
                if query == first_query:
                    return "\n".join(
                        [
                            f"Strict top search results for query: {query}",
                            "1. Mobile marketing roundup",
                            "   URL: https://example.org/roundup",
                            "   Snippet: According to Google, 79 percent of top advertisers did not have mobile optimized websites.",
                            "2. Norway mobile commerce",
                            "   URL: https://example.org/norway",
                            "   Snippet: According to PostNord, Norway shoppers often use mobile commerce websites.",
                        ]
                    )
                if query == second_query:
                    return "\n".join(
                        [
                            f"Strict top search results for query: {query}",
                            "1. Google mobile ads methodology",
                            "   URL: https://google.example/mobile-study",
                            "   Snippet: Google methodology page for the 79 percent top advertisers statistic.",
                        ]
                    )
                return "Strict top search results for query: none"

            mcp_search = DynamicFakeTool("search_web_pages_strict", search_handler)
            document_toolkit = URLDocumentToolkit(
                {
                    "https://example.org/roundup": (
                        "This opened page repeats the 79 percent mobile optimized "
                        "website statistic and says it came according to Google, "
                        "but it does not state the number of advertisers analyzed. "
                        "The text is intentionally long enough for page extraction."
                    ),
                    "https://example.org/norway": (
                        "This opened page is about Norway mobile commerce trends "
                        "according to PostNord, and it is intentionally long "
                        "enough to be readable while remaining unrelated."
                    ),
                    "https://google.example/mobile-study": (
                        "Google Mobile Ads methodology says the team analyzed top "
                        "1,000 advertisers and found 79 percent did not have mobile "
                        "optimized websites. This opened page text is long enough "
                        "to support the requested sample size integer."
                    ),
                }
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                document_toolkit,
                mcp_tools=[mcp_search],
                query_planner=query_planner,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology.",
                        max_queries=1,
                        max_hops=2,
                    )
                )

            self.assertEqual(payload["facts"]["sample_size"], 1000)
            self.assertEqual(payload["missing_facts"], [])
            self.assertEqual(payload["queries"], [first_query, second_query])
            self.assertNotIn("PostNord", payload["source_clues"])
            self.assertIn("Google", query_planner.calls[1]["source_clues"])
            self.assertNotIn("PostNord", query_planner.calls[1]["source_clues"])
            self.assertIn("sample_size", query_planner.calls[1]["missing_facts"])
            self.assertEqual(
                query_planner.calls[1]["research_state"]["target_facts"],
                ["sample_size"],
            )
            self.assertEqual(
                [call[1]["query"] for call in mcp_search.calls],
                [first_query, second_query],
            )
            self.assertEqual(
                payload["inspected_urls"],
                [
                    "https://example.org/roundup",
                    "https://google.example/mobile-study",
                ],
            )
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_tracks_conflicts_and_disambiguation_stage(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            first_query = '"79%" top advertisers sample size'
            second_query = 'disambiguate 79% top advertisers sample size'
            query_planner = SequencedQueryPlanner([[first_query], [second_query]])

            def search_handler(**kwargs):
                query = kwargs.get("query", "")
                if query == first_query:
                    return "\n".join(
                        [
                            f"Strict top search results for query: {query}",
                            "1. Google mobile ads methodology",
                            "   URL: https://example.org/google-1000",
                            "   Snippet: Candidate source for the 79 percent top advertisers statistic.",
                            "2. Alternate mobile ads methodology",
                            "   URL: https://example.org/google-900",
                            "   Snippet: Candidate source for the 79 percent top advertisers statistic with a conflicting sample size.",
                        ]
                    )
                if query == second_query:
                    return "\n".join(
                        [
                            f"Strict top search results for query: {query}",
                            "1. Disambiguation note",
                            "   URL: https://example.org/disambiguation",
                            "   Snippet: Candidate source for resolving the conflict.",
                        ]
                    )
                return "Strict top search results for query: none"

            mcp_search = DynamicFakeTool("search_web_pages_strict", search_handler)
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                URLDocumentToolkit(
                    {
                        "https://example.org/google-1000": (
                            "Google Mobile Ads methodology says the team looked at "
                            "top 1,000 advertisers and found 79 percent did not "
                            "have mobile optimized sites. This page is long enough "
                            "to support the sample size evidence."
                        ),
                        "https://example.org/google-900": (
                            "Google Mobile Ads methodology says the team looked at "
                            "top 900 advertisers and found 79 percent did not have "
                            "mobile optimized sites. This page is long enough to "
                            "support the conflicting sample size evidence."
                        ),
                        "https://example.org/disambiguation": (
                            "This page summarizes the sample size discrepancy and is "
                            "long enough to be readable, but it does not settle the "
                            "conflict yet."
                        ),
                    }
                ),
                mcp_tools=[mcp_search],
                query_planner=query_planner,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology.",
                        max_queries=1,
                        max_hops=3,
                    )
                )

            self.assertEqual(payload["facts"]["sample_size"], 1000)
            self.assertTrue(payload["conflicts"])
            self.assertEqual(payload["conflicts"][0]["fact"], "sample_size")
            self.assertFalse(payload["can_finalize"])
            self.assertFalse(payload["can_answer"])
            self.assertFalse(payload["should_continue_search"])
            self.assertEqual(payload["decision"]["status"], "budget_exhausted")
            self.assertEqual(query_planner.calls[0]["search_stage"], "exact_match")
            self.assertEqual(query_planner.calls[1]["search_stage"], "disambiguation")
            self.assertTrue(query_planner.calls[1]["research_state"]["contradictions"])
            self.assertNotIn("evidence_graph", payload)
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_limits_opened_urls_per_hop(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            query_planner = FakeQueryPlanner(["sample size methodology"])
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size methodology",
                        "1. Candidate one",
                        "   URL: https://example.org/one",
                        "   Snippet: Candidate source for the 79 percent top advertisers mobile statistic.",
                        "2. Candidate two",
                        "   URL: https://example.org/two",
                        "   Snippet: Candidate source for the 79 percent top advertisers mobile statistic.",
                        "3. Candidate three",
                        "   URL: https://example.org/three",
                        "   Snippet: Candidate source for the 79 percent top advertisers mobile statistic.",
                        "4. Candidate four",
                        "   URL: https://example.org/four",
                        "   Snippet: Candidate source for the 79 percent top advertisers mobile statistic.",
                    ]
                ),
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                URLDocumentToolkit(
                    {
                        "https://example.org/one": "unrelated readable page " * 12,
                        "https://example.org/two": "unrelated readable page " * 12,
                        "https://example.org/three": "unrelated readable page " * 12,
                        "https://example.org/four": "unrelated readable page " * 12,
                    }
                ),
                mcp_tools=[mcp_search],
                query_planner=query_planner,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size for the top advertisers "
                        "mobile optimized website methodology.",
                        max_hops=1,
                    )
                )

            self.assertEqual(len(payload["inspected_urls"]), 4)
            self.assertNotIn("hops", payload)
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_skips_judge_without_anchor_overlap(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Unrelated methodology",
                        "   URL: https://example.org/unrelated",
                        "   Snippet: A survey methodology page with a sample size.",
                        "2. Google mobile ads methodology",
                        "   URL: https://google.example/mobile-study",
                        "   Snippet: Google methodology page for the 79 percent top advertisers statistic.",
                    ]
                ),
            )
            judge = FakeEvidenceJudge(
                {
                    "facts": {"sample_size": 1000},
                    "evidence": [
                        {
                            "supports_fact": "sample_size",
                            "value": 1000,
                            "quote_or_summary": "analyzed top 1,000 advertisers and found 79 percent lacked mobile optimized sites",
                        }
                    ],
                    "missing_facts": [],
                    "can_finalize": True,
                    "confidence": "high",
                }
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                URLDocumentToolkit(
                    {
                        "https://example.org/unrelated": (
                            "This unrelated survey methodology has a sample size "
                            "of 900 consumers and describes retail preferences. "
                            "It is readable but does not share the task anchors."
                        ),
                        "https://google.example/mobile-study": (
                            "Google Mobile Ads methodology says the team analyzed "
                            "top 1,000 advertisers and found 79 percent lacked "
                            "mobile optimized sites. This opened page text is "
                            "long enough for the judge to inspect."
                        ),
                    }
                ),
                mcp_tools=[mcp_search],
                evidence_judge=judge,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology.",
                        max_hops=1,
                    )
                )

            self.assertEqual(len(judge.calls), 1)
            self.assertEqual(
                judge.calls[0]["source"]["url"],
                "https://google.example/mobile-study",
            )
            self.assertNotIn("https://example.org/unrelated", payload["inspected_urls"])
            self.assertEqual(payload["facts"]["sample_size"], 1000)
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_respects_agent_judge_rejection(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Related advertising paper",
                        "   URL: https://example.org/related-paper",
                        "   Snippet: Candidate source for the 79 percent top advertisers mobile optimized website statistic.",
                    ]
                ),
            )
            page_text = (
                "The paper says the sample size required is 10,224 impressions "
                "for a related mobile advertising experiment, but this is not "
                "the requested top advertisers mobile optimized website study. "
                "It mentions the requested anchors only to explain that the "
                "opened page is about a different experiment and lacks the "
                "specific 79 percent statistic from the task."
            )
            judge = FakeEvidenceJudge(
                {
                    "facts": {},
                    "evidence": [],
                    "missing_facts": ["sample_size"],
                    "can_finalize": False,
                    "confidence": "low",
                    "rejection_reason": "Wrong study and wrong measured population.",
                }
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=page_text),
                mcp_tools=[mcp_search],
                evidence_judge=judge,
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology."
                    )
                )
            self.assertTrue(judge.calls)
            self.assertEqual(payload["evidence_mode"], "agent_judge")
            self.assertEqual(payload["facts"], {})
            self.assertIn("sample_size", payload["missing_facts"])
            self.assertFalse(payload["can_finalize"])
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_extracts_page_supported_exact_date(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: anti-cuts protest date",
                        "1. TUC protest chronology",
                        "   URL: https://example.org/protest-date",
                        "   Snippet: Candidate source for anti-cuts protest in London.",
                    ]
                ),
            )
            page_text = (
                "The March for the Alternative was a large anti-cuts protest "
                "in London on 26 March 2011. UNITE members joined the protest, "
                "and the page context is long enough to be accepted as opened "
                "page evidence for the exact date requested by the planner."
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=page_text),
                mcp_tools=[mcp_search],
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "Using visual clues from the image (UNITE, NO CUTS, London Eye), "
                        "search for exact date of large anti-cuts protest in London. "
                        "Return exact date and source URL/citation."
                    )
                )
            fact_name = payload["required_facts"][0]["name"]
            self.assertEqual(payload["facts"][fact_name], "26 March 2011")
            self.assertEqual(payload["missing_facts"], [])
            self.assertTrue(payload["can_finalize"])
            self.assertEqual(payload["evidence"][0]["supports_fact"], fact_name)
            self.assertIn("london", payload["evidence"][0]["anchor_matches"])
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_rejects_scalar_without_planner_anchor_context(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Related mobile advertising paper",
                        "   URL: https://example.org/mobile-ad-paper",
                        "   Snippet: The snippet is only a candidate and not opened-page evidence.",
                    ]
                ),
            )
            page_text = (
                "Optimizing mobile in-app advertising effectiveness states "
                "that the sample size required is 10,224 impressions. This "
                "opened page is about a related advertising topic, but it does "
                "not cover the cited percentage, top advertisers, or the requested "
                "mobile optimized website study."
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=page_text),
                mcp_tools=[mcp_search],
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology."
                    )
                )
            self.assertEqual(payload["facts"], {})
            self.assertIn("sample_size", payload["missing_facts"])
            self.assertFalse(payload["can_finalize"])
            self.assertEqual(payload["evidence"], [])
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    @unittest.skip("obsolete MCP fallback fixture; active web_search_evidence uses Brave plus Firecrawl")
    def test_web_search_evidence_does_not_treat_search_snippet_as_scalar_evidence(self):
        old_key = os.environ.pop("BRAVE_API_KEY", None)
        try:
            mcp_search = CallableFakeTool(
                "search_web_pages_strict",
                "\n".join(
                    [
                        "Strict top search results for query: sample size",
                        "1. Unverified marketing roundup",
                        "   URL: https://example.org/roundup",
                        "   Snippet: Search result says top 1,000 advertisers and 79 percent, but this is only a candidate snippet.",
                    ]
                ),
            )
            page_text = (
                "This opened page is a generic mobile marketing roundup. It "
                "mentions optimized websites and advertising strategy, but it "
                "does not state the study methodology or the number of "
                "advertisers analyzed for the requested statistic."
            )
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                FakeDocumentToolkit(text=page_text),
                mcp_tools=[mcp_search],
            )
            with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
                payload = json.loads(
                    toolkit.web_search_evidence(
                        "P = 79%. Find the total sample size, number of advertisers analyzed, "
                        "for the top advertisers mobile optimized website study methodology."
                    )
                )
            self.assertEqual(payload["facts"], {})
            self.assertIn("sample_size", payload["missing_facts"])
            self.assertFalse(payload["can_finalize"])
            self.assertEqual(payload["evidence"], [])
            self.assertEqual(payload["candidate_sources"][0]["url"], "https://example.org/roundup")
        finally:
            if old_key is not None:
                os.environ["BRAVE_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_page_reader_does_not_use_browser_fallback(self):
        browser = FakeBrowserToolkit(
            "The rendered page states the official launch date was March 5, 2020. "
            "This sentence is intentionally long enough to be treated as useful evidence "
            "for the web search evidence reader fallback path."
        )
        toolkit = WebSearchAgentToolkit(
            FakeSearchToolkit(),
            FakeDocumentToolkit(text="short"),
            browser_toolkit=browser,
            mcp_tools=[
                CallableFakeTool(
                    "fetch_url_text",
                    "short",
                )
            ],
        )
        failures = []
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
            text = toolkit._read_page("https://example.org/js-page", "official launch date", failures)
        self.assertEqual(text, "")
        self.assertFalse(browser.calls)
        self.assertTrue(any("FIRECRAWL_API_KEY is not configured" in failure for failure in failures))

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_page_reader_does_not_use_local_extractors_or_jina(self):
        document_toolkit = FakeDocumentToolkit(
            text=(
                "Local extractor returned enough relevant webpage text about the "
                "official launch date and methodology. This text is long enough "
                "to be treated as meaningful content before Jina is attempted."
            )
        )
        toolkit = WebSearchAgentToolkit(
            FakeSearchToolkit(),
            document_toolkit,
            mcp_tools=[CallableFakeTool("fetch_url_text", "short")],
        )
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
            text = toolkit._read_page("https://example.org/page", "official launch date", [])
        self.assertEqual(text, "")
        self.assertNotIn(("trafilatura", "https://example.org/page"), document_toolkit.calls)
        self.assertNotIn(("jina", "https://example.org/page"), document_toolkit.calls)

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_page_reader_does_not_use_standard_fetch_mcp(self):
        fetch_url_text = CallableFakeTool("fetch_url_text", "short")
        standard_fetch = CallableFakeTool(
            "fetch",
            (
                "Standard Fetch MCP returned enough markdown webpage content about "
                "the official source, methodology, and publication date to be used "
                "as evidence before falling through to local extractors or browser "
                "fallback. This response is intentionally long enough to pass the "
                "meaningful-text threshold."
            ),
        )
        document_toolkit = FakeDocumentToolkit(text="jina should not be used")
        toolkit = WebSearchAgentToolkit(
            FakeSearchToolkit(),
            document_toolkit,
            mcp_tools=[fetch_url_text, standard_fetch],
        )
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
            text = toolkit._read_page("https://example.org/page", "official source", [])
        self.assertEqual(text, "")
        self.assertFalse(fetch_url_text.calls)
        self.assertFalse(standard_fetch.calls)
        self.assertNotIn(("trafilatura", "https://example.org/page"), document_toolkit.calls)

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_page_reader_does_not_use_fetch_url_text_fallback(self):
        fetch_url_text = CallableFakeTool(
            "fetch_url_text",
            (
                "Final fetch_url_text fallback returned enough page text about "
                "the official source, methodology, and date after Firecrawl, "
                "Fetch MCP, local extractors, Jina, and browser readers failed "
                "or returned insufficient content."
            ),
        )
        toolkit = WebSearchAgentToolkit(
            FakeSearchToolkit(),
            FakeDocumentToolkit(text="short"),
            browser_toolkit=FakeBrowserToolkit("short"),
            mcp_tools=[CallableFakeTool("fetch", "short"), fetch_url_text],
        )
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": ""}):
            text = toolkit._read_page("https://example.org/page", "official source", [])
        self.assertEqual(text, "")
        self.assertFalse(fetch_url_text.calls)

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_page_reader_uses_firecrawl_when_configured(self):
        class EmptyLocalDocumentToolkit(FakeDocumentToolkit):
            def _extract_webpage_content_with_trafilatura(self, url):
                self.calls.append(("trafilatura", url))
                return ""

        class FakeFirecrawlResponse:
            def raise_for_status(self):
                return None

            def json(self):
                return {
                    "data": {
                        "markdown": (
                            "Firecrawl markdown contains enough page content about "
                            "the official source and methodology to be accepted. "
                            "It includes a direct source title, concrete page text, "
                            "and enough surrounding context for extraction without "
                            "falling through to Jina or browser fallback."
                        )
                    }
                }

        old_key = os.environ.get("FIRECRAWL_API_KEY")
        os.environ["FIRECRAWL_API_KEY"] = "firecrawl-key"
        document_toolkit = EmptyLocalDocumentToolkit(text="jina should not be used")
        try:
            toolkit = WebSearchAgentToolkit(
                FakeSearchToolkit(),
                document_toolkit,
                mcp_tools=[CallableFakeTool("fetch_url_text", "short")],
            )
            with patch(
                "camel.toolkits.web_search_agent_toolkit.requests.post",
                return_value=FakeFirecrawlResponse(),
            ) as post:
                text = toolkit._read_page("https://example.org/page", "official source", [])
            self.assertIn("Firecrawl markdown", text)
            self.assertTrue(post.called)
            self.assertNotIn(("trafilatura", "https://example.org/page"), document_toolkit.calls)
            self.assertNotIn(("jina", "https://example.org/page"), document_toolkit.calls)
        finally:
            if old_key is None:
                os.environ.pop("FIRECRAWL_API_KEY", None)
            else:
                os.environ["FIRECRAWL_API_KEY"] = old_key

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_web_page_reader_does_not_fallback_after_firecrawl_402(self):
        class PaymentRequiredResponse:
            def raise_for_status(self):
                response = requests.Response()
                response.status_code = 402
                raise requests.HTTPError("402 Client Error", response=response)

            def json(self):
                return {}

        document_toolkit = FakeDocumentToolkit(
            text=(
                "Local fallback should be used after Firecrawl reports "
                "quota or billing failure. This text is intentionally long "
                "enough to count as meaningful evidence from another reader."
            )
        )
        toolkit = WebSearchAgentToolkit(
            FakeSearchToolkit(),
            document_toolkit,
            mcp_tools=[],
        )
        failures = []
        with patch.dict(os.environ, {"FIRECRAWL_API_KEY": "firecrawl-key"}), patch(
            "camel.toolkits.web_search_agent_toolkit.requests.post",
            return_value=PaymentRequiredResponse(),
        ):
            text = toolkit._read_page(
                "https://example.org/page",
                "official source",
                failures,
            )

        self.assertEqual(text, "")
        self.assertTrue(any("HTTP 402 Payment Required" in failure for failure in failures))
        self.assertNotIn(("trafilatura", "https://example.org/page"), document_toolkit.calls)

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_brave_search_retries_ssl_eof_before_success(self):
        class FlakyBraveSearchToolkit:
            def __init__(self):
                self.calls = 0

            def search_brave(self, **kwargs):
                self.calls += 1
                if self.calls < 3:
                    raise requests.exceptions.SSLError(
                        "SSLEOFError unexpected_eof_while_reading"
                    )
                return {
                    "results": [
                        {
                            "title": "Official",
                            "url": "https://example.org",
                            "description": "useful source",
                        }
                    ]
                }

        search_toolkit = FlakyBraveSearchToolkit()
        toolkit = WebSearchAgentToolkit(search_toolkit, FakeDocumentToolkit())
        with patch.dict(os.environ, {"BRAVE_API_KEY": "brave-key"}), patch(
            "camel.toolkits.web_search_agent_toolkit.time.sleep"
        ) as sleep:
            results = toolkit._search_brave("official source", 5)

        self.assertEqual(search_toolkit.calls, 3)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["url"], "https://example.org")
        self.assertEqual(sleep.call_count, 2)

    @unittest.skipIf(WebSearchAgentToolkit is None, "web search toolkit dependencies are not installed")
    def test_brave_search_reports_proxy_hint_after_ssl_retries(self):
        class FailingBraveSearchToolkit:
            def search_brave(self, **kwargs):
                raise requests.exceptions.SSLError(
                    "SSLEOFError unexpected_eof_while_reading"
                )

        toolkit = WebSearchAgentToolkit(FailingBraveSearchToolkit(), FakeDocumentToolkit())
        with patch.dict(os.environ, {"BRAVE_API_KEY": "brave-key"}), patch(
            "camel.toolkits.web_search_agent_toolkit.time.sleep"
        ):
            with self.assertRaises(RuntimeError) as context:
                toolkit._search_brave("official source", 5)

        message = str(context.exception)
        self.assertIn("Check proxy/TLS connectivity", message)
        self.assertIn("HTTP_PROXY=", message)

    def test_skills_stay_loadable_with_key_guidance(self):
        skills_dir = ROOT / "skills"
        skill_text = {
            path.name: path.read_text(encoding="utf-8")
            for path in skills_dir.glob("*.md")
            if path.name != "README.md"
        }
        self.assertIn("web_search_evidence", skill_text["web_agent.md"])
        self.assertIn("sample sizes", skill_text["web_agent.md"])
        self.assertIn("binding contract", skill_text["common.md"])
        self.assertIn("Make every subtask a clear contract", skill_text["planner.md"])
        self.assertIn("Preserve the planner subtask", skill_text["coordinator.md"])
        self.assertIn("Use only facts that satisfy the planner", skill_text["answerer.md"])
        for path in [
            "image_visual_ocr_agent.md",
            "audio_agent.md",
            "video_agent.md",
            "document_table_agent.md",
            "reasoning_coding_agent.md",
        ]:
            self.assertIn("assigned planner subtask", skill_text[path])
        self.assertIn("planner subtask is a binding contract", skill_text["web_agent.md"])
        self.assertIn("do not write the final answer", skill_text["web_agent.md"])
        self.assertIn("binding contract", SUBTASK_CONTRACT_PROMPT)
        for prompt in [
            DEFAULT_WEB_AGENT_PROMPT,
            DEFAULT_IMAGE_VISUAL_OCR_AGENT_PROMPT,
            DEFAULT_AUDIO_AGENT_PROMPT,
            DEFAULT_VIDEO_AGENT_PROMPT,
            DEFAULT_DOCUMENT_TABLE_AGENT_PROMPT,
            DEFAULT_REASONING_AGENT_PROMPT,
        ]:
            self.assertIn("binding contract", prompt)
            self.assertIn("can_finalize=false", prompt)
            self.assertIn("raw_observation", prompt)
            self.assertIn("evidence_status", prompt)
        self.assertIn("missing_facts", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("stop broad search", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("target_facts", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("target_facts", skill_text["web_agent.md"])
        self.assertIn("LLM page extractor", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("LLM page extractor", skill_text["web_agent.md"])
        self.assertIn("up to 5 focused Brave Web Search queries", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("up to 5 focused Brave Web Search queries", skill_text["web_agent.md"])
        self.assertIn("Firecrawl-only page reading", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("Firecrawl-only page reading", skill_text["web_agent.md"])
        for obsolete_text in [
            "short LLM summaries",
            "1-3 queries",
            "MCP search",
            "Fetch MCP",
            "fetch_url_text",
            "browser tools",
            "found_facts",
            "evidence_refs",
            "can_answer",
        ]:
            self.assertNotIn(obsolete_text, DEFAULT_WEB_AGENT_PROMPT)
            self.assertNotIn(obsolete_text, skill_text["web_agent.md"])
        self.assertIn("planner subtask is a binding contract", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("Do not substitute", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("source tracing", DEFAULT_WEB_AGENT_PROMPT)
        self.assertIn("source tracing", skill_text["web_agent.md"])
        self.assertIn("configured without tools", DEFAULT_REASONING_AGENT_PROMPT)
        self.assertIn("raw_observation", DEFAULT_REASONING_AGENT_PROMPT)
        self.assertIn("environment variables", DEFAULT_REASONING_AGENT_PROMPT)
        self.assertIn("can_finalize=false", DEFAULT_REASONING_AGENT_PROMPT)
        self.assertIn("Never invent", skill_text["common.md"])
        self.assertIn("Local media", skill_text["planner.md"])
        self.assertIn("Web Research", skill_text["coordinator.md"])
        self.assertIn("image_visual_evidence", skill_text["image_visual_ocr_agent.md"])
        self.assertIn("qwen_omni_image_evidence", skill_text["image_visual_ocr_agent.md"])
        self.assertIn("qwen_omni_audio_evidence", skill_text["audio_agent.md"])
        self.assertNotIn("create_video_evidence_pack", DEFAULT_VIDEO_AGENT_PROMPT)
        self.assertIn("Do not use create_video_evidence_pack", skill_text["video_agent.md"])
        self.assertIn("qwen_omni_video_evidence", skill_text["video_agent.md"])
        self.assertIn("convert_to_markdown", skill_text["document_table_agent.md"])
        self.assertIn("without tools", skill_text["reasoning_coding_agent.md"])
        self.assertIn("subprocess", skill_text["reasoning_coding_agent.md"])

    @unittest.skipIf(ImageVisualEvidenceToolkit is None, "image visual toolkit dependencies are not installed")
    def test_image_visual_evidence_falls_through_visual_chain(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as image_file:
            image_file.write(b"fake image bytes for existence check")
            image_file.flush()
            imagesorcery = CallableFakeTool(
                "imagesorcery_ocr",
                "ImageSorcery saw blurry text",
                server_name="imagesorcery_local",
            )
            paddle = CallableFakeTool(
                "paddleocr_read",
                "PaddleOCR text: NO CUTS",
                server_name="paddleocr_local",
            )
            ollama = CallableFakeTool(
                "analyze_image_with_ollama",
                "Ollama semantic: protest signs in London",
                server_name="ollama_vision_local",
            )
            toolkit = ImageVisualEvidenceToolkit(
                mcp_tools=[imagesorcery, paddle, ollama],
                qwen_provider=None,
                deepseek_provider=None,
            )
            payload = json.loads(
                toolkit.image_visual_evidence(
                    image_file.name,
                    "What visible protest text appears?",
                )
            )
        self.assertIn("ImageSorcery saw blurry text", " ".join(payload["ocr_text"]))
        self.assertIn("PaddleOCR text", " ".join(payload["ocr_text"]))
        self.assertIn("Ollama semantic", payload["semantic"])
        self.assertNotIn("qwen_native_preflight", payload)
        self.assertTrue(imagesorcery.calls)
        self.assertTrue(paddle.calls)
        self.assertTrue(ollama.calls)

    @unittest.skipIf(_select_tools_by_name is None, "planner dependencies are not installed")
    def test_image_tool_selection_prefers_high_level_and_visual_mcp_servers(self):
        tools = [
            FakeTool("qwen_omni_image_evidence", server_name="qwen_omni_local"),
            FakeTool("image_visual_evidence"),
            FakeTool("qwen_native_multimodal_preflight"),
            FakeTool("search_web_pages"),
            FakeTool("extract_audio_segment"),
            FakeTool("paddle_predict", server_name="paddleocr_local"),
            FakeTool("imagesorcery_crop", server_name="imagesorcery_local"),
            FakeTool("analyze_image_with_ollama", server_name="ollama_vision_local"),
        ]
        image_tools = _select_tools_by_name(
            tools,
            ("image", "ocr", "photo", "picture", "screenshot", "visual", "paddle", "imagesorcery", "ollama"),
            exclude_keywords=("audio", "video"),
            allow_names=IMAGE_MCP_PRIORITY_TOOL_NAMES,
            block_names=IMAGE_MCP_BLOCKED_TOOL_NAMES,
            priority_names=IMAGE_MCP_PRIORITY_TOOL_NAMES,
        )
        self.assertEqual(_tool_names := [tool.get_function_name() for tool in image_tools], [
            "qwen_omni_image_evidence",
            "image_visual_evidence",
            "qwen_native_multimodal_preflight",
            "analyze_image_with_ollama",
            "imagesorcery_crop",
            "paddle_predict",
        ])
        self.assertNotIn("search_web_pages", _tool_names)

    @unittest.skipIf(_select_tools_by_name is None, "planner dependencies are not installed")
    def test_audio_video_tool_selection_prefers_qwen_omni_mcp(self):
        tools = [
            FakeTool("qwen_omni_audio_evidence", server_name="qwen_omni_local"),
            FakeTool("qwen_omni_video_evidence", server_name="qwen_omni_local"),
            FakeTool("create_video_evidence_pack"),
            FakeTool("extract_audio_segment"),
            FakeTool("extract_video_frames"),
            FakeTool("search_web_pages"),
        ]
        audio_tools = _select_tools_by_name(
            tools,
            ("audio", "clip", "segment", "sound", "speech", "transcript"),
            exclude_keywords=("frame", "image", "ocr", "screenshot"),
            allow_names=AUDIO_MCP_PRIORITY_TOOL_NAMES,
            block_names=AUDIO_MCP_BLOCKED_TOOL_NAMES,
            priority_names=AUDIO_MCP_PRIORITY_TOOL_NAMES,
        )
        video_tools = _select_tools_by_name(
            tools,
            ("contact", "frame", "video"),
            exclude_keywords=("search", "url"),
            allow_names=VIDEO_MCP_PRIORITY_TOOL_NAMES,
            block_names=VIDEO_MCP_BLOCKED_TOOL_NAMES,
            priority_names=VIDEO_MCP_PRIORITY_TOOL_NAMES,
        )
        self.assertEqual(
            [tool.get_function_name() for tool in audio_tools][:2],
            ["qwen_omni_audio_evidence", "extract_audio_segment"],
        )
        self.assertEqual(
            [tool.get_function_name() for tool in video_tools][:2],
            ["create_video_evidence_pack", "extract_video_frames"],
        )
        video_tool_names = [tool.get_function_name() for tool in video_tools]
        self.assertLess(
            video_tool_names.index("create_video_evidence_pack"),
            video_tool_names.index("qwen_omni_video_evidence"),
        )

    @unittest.skipIf(omnigaia_media_mcp_server is None, "media MCP dependencies are not installed")
    def test_create_video_evidence_pack_materializes_explicit_window(self):
        contact_calls = []
        dense_calls = []
        audio_calls = []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            video_path = tmp_path / "source.mp4"
            video_path.write_bytes(b"fake video bytes")

            def fake_contact(path, start_sec, end_sec, num_frames, columns):
                contact_calls.append((path, start_sec, end_sec, num_frames, columns))
                return {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": 120.0,
                    "contact_sheet_path": str(tmp_path / "sheet.jpg"),
                    "manifest_path": str(tmp_path / "sheet.json"),
                    "frames": [
                        {
                            "timestamp_sec": start_sec,
                            "path": str(tmp_path / "frame.jpg"),
                        }
                    ],
                }

            def fake_dense(path, start_sec, end_sec, interval_sec, max_frames):
                dense_calls.append((path, start_sec, end_sec, interval_sec, max_frames))
                return {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "interval_sec": interval_sec,
                    "manifest_path": str(tmp_path / "dense" / "manifest.json"),
                    "frames": [
                        {
                            "timestamp_sec": start_sec,
                            "path": str(tmp_path / "dense.jpg"),
                        }
                    ],
                }

            def fake_audio(path, start_sec, end_sec):
                audio_calls.append((path, start_sec, end_sec))
                return {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": 120.0,
                    "clip_path": str(tmp_path / "clip.wav"),
                    "manifest_path": str(tmp_path / "clip.json"),
                }

            with patch.object(omnigaia_media_mcp_server, "OUTPUT_DIR", tmp_path), \
                patch.object(omnigaia_media_mcp_server, "_probe_duration_seconds", return_value=120.0), \
                patch.object(omnigaia_media_mcp_server, "_create_video_contact_sheet_artifact", side_effect=fake_contact), \
                patch.object(omnigaia_media_mcp_server, "_extract_dense_video_frame_artifact", side_effect=fake_dense), \
                patch.object(omnigaia_media_mcp_server, "_extract_audio_segment_artifact", side_effect=fake_audio):
                payload = json.loads(
                    omnigaia_media_mcp_server.create_video_evidence_pack(
                        str(video_path),
                        "Inspect the box around the timestamp.",
                        start_sec=50,
                        end_sec=55,
                        window_padding_sec=4,
                        dense_interval_sec=0.5,
                        max_dense_frames=8,
                    )
                )

        self.assertFalse(payload["can_finalize"])
        self.assertEqual(len(payload["candidate_windows"]), 1)
        self.assertEqual(payload["candidate_windows"][0]["source"], "explicit_arguments")
        self.assertAlmostEqual(payload["candidate_windows"][0]["start_sec"], 46.0)
        self.assertAlmostEqual(payload["candidate_windows"][0]["end_sec"], 59.0)
        self.assertEqual(contact_calls[0][1:3], (46.0, 59.0))
        self.assertEqual(dense_calls[0][1:5], (46.0, 59.0, 0.5, 8))
        self.assertEqual(audio_calls[0][1:3], (46.0, 59.0))
        self.assertEqual(payload["audio_clip_path"], str(Path(tmpdir) / "clip.wav"))
        self.assertEqual(payload["dense_frame_manifests"][0]["frame_count"], 1)
        self.assertIn(payload["manifest_path"], payload["evidence_refs"])

    @unittest.skipIf(omnigaia_media_mcp_server is None, "media MCP dependencies are not installed")
    def test_create_video_evidence_pack_coarse_scan_without_window(self):
        contact_calls = []
        dense_calls = []
        audio_calls = []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            video_path = tmp_path / "source.mp4"
            video_path.write_bytes(b"fake video bytes")

            def fake_contact(path, start_sec, end_sec, num_frames, columns):
                contact_calls.append((path, start_sec, end_sec, num_frames, columns))
                return {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": 120.0,
                    "contact_sheet_path": str(tmp_path / "sheet.jpg"),
                    "manifest_path": str(tmp_path / "sheet.json"),
                    "frames": [
                        {
                            "timestamp_sec": 0.0,
                            "path": str(tmp_path / "frame.jpg"),
                        }
                    ],
                }

            def fake_dense(*args, **kwargs):
                dense_calls.append((args, kwargs))
                raise AssertionError("dense frames need a candidate window first")

            def fake_audio(path, start_sec, end_sec):
                audio_calls.append((path, start_sec, end_sec))
                return {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "duration_sec": 120.0,
                    "clip_path": str(tmp_path / "clip.wav"),
                    "manifest_path": str(tmp_path / "clip.json"),
                }

            with patch.object(omnigaia_media_mcp_server, "OUTPUT_DIR", tmp_path), \
                patch.object(omnigaia_media_mcp_server, "_probe_duration_seconds", return_value=120.0), \
                patch.object(omnigaia_media_mcp_server, "_create_video_contact_sheet_artifact", side_effect=fake_contact), \
                patch.object(omnigaia_media_mcp_server, "_extract_dense_video_frame_artifact", side_effect=fake_dense), \
                patch.object(omnigaia_media_mcp_server, "_extract_audio_segment_artifact", side_effect=fake_audio):
                first_payload = json.loads(
                    omnigaia_media_mcp_server.create_video_evidence_pack(
                        str(video_path),
                        "Find the relevant scene.",
                    )
                )
                second_payload = json.loads(
                    omnigaia_media_mcp_server.create_video_evidence_pack(
                        str(video_path),
                        "Find the relevant scene.",
                    )
                )

        self.assertFalse(first_payload["can_finalize"])
        self.assertEqual(first_payload["candidate_windows"], [])
        self.assertEqual(first_payload["dense_frame_manifests"], [])
        self.assertEqual(dense_calls, [])
        self.assertIn("candidate_windows", " ".join(first_payload["missing_facts"]))
        self.assertAlmostEqual(contact_calls[0][1], 0.0)
        self.assertAlmostEqual(contact_calls[0][2], 119.75)
        self.assertEqual(audio_calls[0][1:3], (0.0, 119.75))
        self.assertEqual(first_payload["manifest_path"], second_payload["manifest_path"])
        self.assertIn(first_payload["coarse_contact_sheet_path"], first_payload["evidence_refs"])

    @unittest.skipIf(VideoAnalysisToolkit is None, "video toolkit dependencies are not installed")
    def test_native_video_question_does_not_use_fallback_chain(self):
        toolkit = object.__new__(VideoAnalysisToolkit)
        calls = []

        def fake_collect(video_path, question):
            calls.append(("collect", video_path, question))
            return {
                "semantic": "native answer",
                "can_finalize": True,
                "confidence": "medium",
                "evidence_refs": [video_path],
                "failures": [],
            }

        toolkit.collect_native_video_evidence = fake_collect

        answer = toolkit.ask_question_about_video_native(
            "/tmp/source-video.mp4",
            "What is shown in the whole video?",
        )

        self.assertEqual(answer, "native answer")
        self.assertEqual(
            calls,
            [
                (
                    "collect",
                    "/tmp/source-video.mp4",
                    "What is shown in the whole video?",
                ),
            ],
        )

    @unittest.skipIf(qwen_omni_mcp_server is None, "qwen omni MCP dependencies are not installed")
    def test_qwen_omni_video_evidence_calls_native_video_only(self):
        class FakeVideoToolkit:
            def __init__(self):
                self.calls = []

            def collect_native_video_evidence(self, video_path, question):
                self.calls.append((video_path, question))
                return {
                    "modality": "video",
                    "semantic": "native video evidence",
                    "evidence_refs": [video_path, "/tmp/manifest.json"],
                    "confidence": "medium",
                    "failures": [],
                    "can_finalize": True,
                }

            def ask_question_about_video(self, *_args, **_kwargs):
                raise AssertionError("fallback video method should not be called")

        fake_toolkit = FakeVideoToolkit()
        with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
            video_file.write(b"fake video bytes")
            video_file.flush()
            with patch.object(qwen_omni_mcp_server, "_VIDEO_TOOLKIT", fake_toolkit):
                payload = json.loads(
                    qwen_omni_mcp_server.qwen_omni_video_evidence(
                        video_file.name,
                        "Analyze the whole video directly.",
                    )
                )

        self.assertEqual(payload["semantic"], "native video evidence")
        self.assertTrue(payload["can_finalize"])
        self.assertIn("/tmp/manifest.json", payload["evidence_refs"])
        self.assertEqual(
            fake_toolkit.calls,
            [(str(Path(video_file.name).resolve()), "Analyze the whole video directly.")],
        )

    @unittest.skipIf(VideoAnalysisToolkit is None, "video toolkit dependencies are not installed")
    def test_large_video_native_evidence_is_segmented_and_summarized(self):
        toolkit = object.__new__(VideoAnalysisToolkit)
        toolkit.runtime_config = SimpleNamespace(timeout=30, model_name="qwen-test")
        source_calls = []

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            source_video = tmp_path / "source.mp4"
            clip_1 = tmp_path / "clip_1.mp4"
            clip_2 = tmp_path / "clip_2.mp4"
            artifact_dir = tmp_path / "artifacts"
            source_video.write_bytes(b"source-video")
            clip_1.write_bytes(b"clip-one")
            clip_2.write_bytes(b"clip-two")
            artifact_dir.mkdir()

            toolkit.video_downloader_toolkit = SimpleNamespace(
                _download_directory=tmp_path
            )
            toolkit._ensure_local_video = lambda video_path: str(source_video)
            toolkit._video_file_fits_native_payload = (
                lambda file_path, mime_type="video/mp4": file_path != str(source_video)
            )
            toolkit._native_video_artifact_dir = lambda _path: artifact_dir
            toolkit._split_native_video_segments = lambda _path, _dir: [
                {
                    "segment_index": 1,
                    "segment_count": 2,
                    "start_sec": 0.0,
                    "end_sec": 30.0,
                    "duration_sec": 30.0,
                    "clip_path": str(clip_1),
                    "file_size_bytes": clip_1.stat().st_size,
                },
                {
                    "segment_index": 2,
                    "segment_count": 2,
                    "start_sec": 30.0,
                    "end_sec": 60.0,
                    "duration_sec": 30.0,
                    "clip_path": str(clip_2),
                    "file_size_bytes": clip_2.stat().st_size,
                },
            ]

            def fake_native(video_path, question):
                source_calls.append((video_path, question))
                if video_path == str(clip_1):
                    return "segment one says 79 percent"
                if video_path == str(clip_2):
                    return "segment two confirms mobile website context"
                raise AssertionError(f"unexpected video path: {video_path}")

            toolkit._ask_with_native_video = fake_native
            toolkit._summarize_native_video_segments = (
                lambda question, segment_answers: "merged summary answer"
            )

            payload = toolkit.collect_native_video_evidence(
                str(source_video),
                "What percentage is shown in the video?",
            )

            self.assertEqual(payload["semantic"], "merged summary answer")
            self.assertTrue(payload["can_finalize"])
            self.assertIn(str(source_video), payload["evidence_refs"])
            self.assertIn(str(clip_1), payload["evidence_refs"])
            self.assertIn(str(clip_2), payload["evidence_refs"])
            manifest_paths = [
                path
                for path in payload["evidence_refs"]
                if path.endswith("manifest.json")
            ]
            self.assertEqual(len(manifest_paths), 1)
            self.assertTrue(Path(manifest_paths[0]).exists())
            self.assertEqual(len(source_calls), 2)

    @unittest.skipIf(_select_tools_by_name is None, "planner dependencies are not installed")
    def test_document_tool_selection_prefers_markitdown_and_allows_scanned_docs(self):
        tools = [
            FakeTool("convert_to_markdown", server_name="markitdown_local"),
            FakeTool("read_file", server_name="filesystem"),
            FakeTool("read_pdf", server_name="pdf_local"),
            FakeTool("extract_excel_content"),
            FakeTool("qwen_omni_image_evidence", server_name="qwen_omni_local"),
            FakeTool("ocr_image", server_name="paddleocr_local"),
            FakeTool("extract_video_frames"),
        ]
        document_tools = _select_tools_by_name(
            tools,
            (
                "csv",
                "directory",
                "doc",
                "document",
                "excel",
                "file",
                "filesystem",
                "json",
                "list",
                "pdf",
                "read",
                "sheet",
                "table",
                "txt",
            ),
            exclude_keywords=(
                "audio",
                "contact",
                "create",
                "edit",
                "frame",
                "media",
                "move",
                "video",
                "write",
            ),
            allow_names=DOCUMENT_MCP_PRIORITY_TOOL_NAMES,
            block_names=DOCUMENT_MCP_BLOCKED_TOOL_NAMES,
            priority_names=DOCUMENT_MCP_PRIORITY_TOOL_NAMES,
        )
        tool_names = [tool.get_function_name() for tool in document_tools]
        self.assertEqual(tool_names[:4], [
            "convert_to_markdown",
            "read_file",
            "read_pdf",
            "extract_excel_content",
        ])
        self.assertIn("qwen_omni_image_evidence", tool_names)
        self.assertIn("ocr_image", tool_names)
        self.assertNotIn("extract_video_frames", tool_names)

    def test_qwen_omni_replaces_heavy_visual_mcp_servers(self):
        cfg = json.loads((ROOT / "config_base/mcp_servers.omnigaia.json").read_text(encoding="utf-8"))
        servers = cfg["mcpServers"]
        self.assertNotIn("qwen_omni_upstream", servers)
        self.assertTrue(servers["qwen_omni_local"]["enabled"])
        for server_name in (
            "imagesorcery_local",
            "paddleocr_local",
            "ollama_vision_local",
        ):
            self.assertFalse(servers.get(server_name, {}).get("enabled", False))

    def test_visual_failure_controls_are_configured_without_breakpoint(self):
        self.assertIsNotNone(WORKER_SUBTASK_TIMEOUT_SECONDS)
        self.assertGreaterEqual(DEFAULT_WORKER_MAX_ATTEMPTS, 2)
        self.assertGreater(WORKER_SUBTASK_TIMEOUT_SECONDS["Image / Visual OCR Agent"], 0)
        workforce_text = (ROOT / "camel/societies/workforce/workforce.py").read_text(encoding="utf-8")
        self.assertNotIn("breakpoint()", workforce_text)

    @unittest.skipIf(DocumentProcessingToolkit is None, "document toolkit dependencies are not installed")
    def test_document_tool_rejects_search_result_urls(self):
        self.assertTrue(
            DocumentProcessingToolkit._is_search_result_url(
                "https://www.google.com/search?q=79%25+top+advertisers"
            )
        )
        self.assertFalse(
            DocumentProcessingToolkit._is_search_result_url(
                "https://example.org/report/top-advertisers-methodology"
            )
        )

    @unittest.skipIf(_select_tools_by_name is None, "planner dependencies are not installed")
    def test_modality_tool_selection_avoids_cross_modality_tools(self):
        tools = [
            FakeTool("extract_audio_segment"),
            FakeTool("ocr_image"),
            FakeTool("create_video_contact_sheet"),
            FakeTool("fetch_url_text"),
        ]
        audio_tools = _select_tools_by_name(
            tools,
            ("audio", "clip", "segment", "sound", "speech", "transcript"),
            exclude_keywords=("frame", "image", "ocr", "screenshot"),
            allow_names=AUDIO_MCP_PRIORITY_TOOL_NAMES,
            block_names=AUDIO_MCP_BLOCKED_TOOL_NAMES,
            priority_names=AUDIO_MCP_PRIORITY_TOOL_NAMES,
        )
        self.assertEqual(
            [tool.get_function_name() for tool in audio_tools],
            ["extract_audio_segment"],
        )

    @unittest.skipIf(_sort_tools_by_priority is None, "planner dependencies are not installed")
    def test_web_tool_priority_prefers_web_search_evidence_first(self):
        ordered = _sort_tools_by_priority(
            [
                FakeTool("web_search_evidence"),
                FakeTool("browse_url"),
                FakeTool("fetch_url_text"),
                FakeTool("fetch"),
                FakeTool("search_and_fetch_pages"),
                FakeTool("search_agents"),
            ],
            WEB_MCP_PRIORITY_TOOL_NAMES,
        )
        self.assertEqual(
            [tool.get_function_name() for tool in ordered],
            [
                "web_search_evidence",
                "search_agents",
                "search_and_fetch_pages",
                "fetch",
                "fetch_url_text",
                "browse_url",
            ],
        )

    def test_evidence_memory(self):
        memory = EvidenceMemory()
        memory.add_claim(
            task_id="1",
            source="web",
            modality="web",
            claim="Paris is the capital of France",
            confidence=0.9,
        )
        results = memory.retrieve("capital France", topk=1)
        self.assertEqual(len(results), 1)
        self.assertIn("Paris", memory.summarize("capital France"))


if __name__ == "__main__":
    unittest.main()
