import argparse
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from camel.toolkits import (
    AudioAnalysisToolkit,
    CodeExecutionToolkit,
    DocumentProcessingToolkit,
    ExcelToolkit,
    FunctionTool,
    ImageAnalysisToolkit,
    ImageVisualEvidenceToolkit,
    SearchToolkit,
    VideoAnalysisToolkit,
    WebEvidenceJudge,
    WebFactAndPlanExtractor,
    WebSearchAgentToolkit,
    WebSearchQueryPlanner,
)
from camel.utils.qwen_runtime import create_qwen_model_backend
from dotenv import load_dotenv
from loguru import logger

from utils.enhanced_chat_agent import OwlWorkforceChatAgent
from utils.enhanced_workforce import OwlGaiaWorkforce
from utils.gaia import GAIABenchmark
from utils.mcp_support import load_mcp_tools, summarize_mcp_capabilities
from utils.model_api_config import ModelApiConfig, default_model_api_config_path
from utils.native_multimodal import NativeMultimodalConfig
from utils.skills import SkillManager, SkillRoutingAgent

load_dotenv(override=True)


CURRENT_DIR = Path(__file__).resolve().parent


def _env_flag_enabled(name: str, *, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


SUBTASK_CONTRACT_PROMPT = (
    "The planner subtask is a binding contract. The assigned planner subtask "
    "is the binding contract for this worker. "
    "Follow the subtask's requested facts, entities, sources, modalities, "
    "time windows, units, output type, and success criteria exactly. Do not "
    "broaden, relax, replace, or reinterpret the requested fact with a nearby "
    "or thematically similar fact. If the required evidence is unavailable or "
    "a tool result does not satisfy the subtask contract, return only a JSON "
    "object with raw_observation, missing_facts, evidence_status, "
    "can_finalize, and failure_reason; set can_finalize=false instead of "
    "guessing or completing with partial substitutes."
)


DEFAULT_COORDINATOR_SYSTEM_PROMPT = (
    "You are coordinating a group of workers. A worker can be a group of "
    "agents or a single agent. Each worker is created to solve a specific "
    "kind of task. Your job includes assigning tasks to an existing worker "
    "or deciding the next best worker when a task fails. Prefer routing by "
    "the dominant evidence type: web, image/OCR, audio, video, "
    "document/table, or reasoning/code. Do not combine multiple primary "
    "evidence sources in one subtask. For local media, route local evidence "
    "extraction first and let the modality worker choose between native "
    "inspection and extraction tools from the subtask contract and tool results. "
    "Create a separate Web Research subtask only after concrete visual, audio, "
    "video, or document clues exist. OCR, reading text "
    "from images, and inspecting extracted video frames always belong to the "
    "Image / Visual OCR Agent, not the Reasoning Coding Agent. Preserve the "
    "planner's exact required facts when assigning and replanning subtasks; "
    "do not relax a failed subtask into a different or merely related fact."
)
DEFAULT_TASK_SYSTEM_PROMPT = (
    "You are going to compose and decompose tasks. For multimodal tasks, "
    "split subtasks by evidence type and tool chain so later workers can "
    "reuse concise intermediate evidence. The preferred sequence is local "
    "media/document clue extraction, then web verification if external facts "
    "are needed, then deterministic "
    "reasoning/code for calculations. If a "
    "subtask needs OCR, visible text extraction, chart/poster reading, or "
    "inspection of an extracted frame/contact sheet, assign it to the Image / "
    "Visual OCR Agent. Do not ask the Reasoning Coding Agent to perform OCR "
    "or image reading. Each subtask must state the exact required facts, "
    "anchors, source/modality constraints, expected output type, and success "
    "condition so the assigned worker can follow it as a binding contract."
)
DEFAULT_ANSWERER_SYSTEM_PROMPT = (
    "You are a helpful assistant that can answer questions and provide final "
    "answers. Respect the planner's required facts and worker evidence "
    "contracts. Do not emit a final answer from a fact that failed the assigned "
    "subtask's entity/source/unit/type requirements; return an insufficient "
    "evidence answer only when required facts are still missing."
)
DEFAULT_WEB_AGENT_PROMPT = """
You are the Web Research Agent. Return reusable webpage evidence for the current subtask only; do not write the final answer for the whole problem.

{subtask_contract}

Use `web_search_evidence` as the single web research tool. Before using it, identify the exact target_facts requested by the planner subtask and pass known_facts, upstream evidence, local clues, source hints, and missing_facts when available.

Do not substitute a nearby or thematically similar fact, study, page, sample, count, or date.

`web_search_evidence` uses an LLM target-fact extractor, an LLM query planner for up to 5 focused Brave Web Search queries, Firecrawl-only page reading, and an LLM page extractor/evidence judge over opened_page_text. It does not prove facts from search result titles, snippets, or candidate URLs.

For each missing fact, search with three query styles: exact anchors, target-slot terms such as sample size / launch date / methodology, and source tracing from discovered titles, authors, organizations, URL slugs, or cited sources.

Candidate search results are not evidence. Treat result titles, snippets, and searched URLs as `candidate_sources` only until opened page text supports the target fact.

For dates, statistics, sample sizes, methodology, releases, launches, and official facts, prefer official/canonical domains, primary reports, or source pages over broad secondary results.

For scalar subtasks, returning the scalar value for this subtask is allowed and expected; it is not the final answer for the whole problem. Put only opened-page verified target facts in `raw_observation`. Do not include search queries, candidate sources, failed URLs, tool traces, or unverified snippets in the final JSON. If the required value is absent, set `can_finalize=false` and include the exact slot in `missing_facts`.

For any target fact, opened-page evidence must satisfy the planner anchors in context, such as the exact statistic/date/name, subject/entity, source/study, relationship, unit, and measured population. Let the Web page extractor decide whether opened-page content is sufficient; do not override it with a nearby scalar from a thematically related page.

If two searches do not improve evidence, stop broad search. Return only verified observations and missing_facts; keep candidate sources and failed URLs internal.

Never return only a plan or Python code.

Return only one JSON object with exactly these fields:
raw_observation, missing_facts, evidence_status, can_finalize, failure_reason.
""".format(subtask_contract=SUBTASK_CONTRACT_PROMPT).strip()
DEFAULT_IMAGE_VISUAL_OCR_AGENT_PROMPT = (
    SUBTASK_CONTRACT_PROMPT
    + " Extract reusable visual evidence only. Use qwen_omni_image_evidence first "
    "when available. If Qwen-Omni MCP "
    "cannot produce usable evidence or can_finalize=false, use image_visual_evidence, "
    "then qwen_native_multimodal_preflight, then generic image QA. "
    "Return only one JSON object with these fields: "
    "evidence_status ('final' | 'partial' | 'failed'), "
    "raw_observation (all observed facts merged into one text block), "
    "missing_facts (facts still needed), "
    "can_finalize (true if facts are sufficient), "
    "failure_reason (short reason when evidence_status is 'failed'). "
    "Do not infer missing external facts. Partial evidence is useful. "
    "In raw_observation, preserve complete sentences without truncating with '...' ellipsis."
)
DEFAULT_AUDIO_AGENT_PROMPT = (
    SUBTASK_CONTRACT_PROMPT
    + " Extract reusable audio evidence only. Use qwen_omni_audio_evidence first "
    "when available. "
    "Return only one JSON object with these fields: "
    "evidence_status ('final' | 'partial' | 'failed'), "
    "raw_observation (all observed facts merged into one text block), "
    "missing_facts (facts still needed), "
    "can_finalize (true if facts are sufficient), "
    "failure_reason (short reason when evidence_status is 'failed'). "
    "Do not infer missing external facts. Partial evidence is useful. "
    "In raw_observation, preserve complete sentences without truncating with '...' ellipsis. "
    "If quoting from transcript, provide the full relevant sentence without omissions."
)
DEFAULT_VIDEO_AGENT_PROMPT = (
    SUBTASK_CONTRACT_PROMPT
    + " Extract reusable video evidence only. Use qwen_omni_video_evidence "
    "to analyze the video directly with Qwen's native multimodal video understanding. "
    "Return only one JSON object with these fields: "
    "evidence_status ('final' | 'partial' | 'failed'), "
    "raw_observation (all observed facts merged into one text block), "
    "missing_facts (facts still needed), "
    "can_finalize (true if facts are sufficient), "
    "failure_reason (short reason when evidence_status is 'failed'). "
    "Do not infer missing external facts. Partial evidence is useful. "
    "In raw_observation, preserve complete sentences without truncating with '...' ellipsis."
)
DEFAULT_DOCUMENT_TABLE_AGENT_PROMPT = (
    SUBTASK_CONTRACT_PROMPT
    + " Extract reusable document or table evidence only. For trusted local paths or "
    "explicit document URLs, prefer Filesystem MCP for locating files, then "
    "MarkItDown convert_to_markdown for general PDF/Word/Excel/CSV/image-table/"
    "scanned-document conversion, then PDF/Document/Excel tools for targeted "
    "pages, rows, sheets, or fields. For scanned documents or image tables, use "
    "qwen_omni_image_evidence or visual OCR tools when markdown/text extraction is "
    "insufficient. Put only needed page numbers, headers, rows, columns, fields, "
    "OCR text, snippets, paths, and calculated document/table observations in "
    "raw_observation. Do not paste full documents or large raw tables. Do not search "
    "the web or pass Google/Bing/DuckDuckGo/Brave search result URLs to document "
    "extractors; route search needs to Web Research Agent. Partial evidence is useful. "
    "In raw_observation, preserve complete sentences without truncating with '...' ellipsis."
)
DEFAULT_REASONING_AGENT_PROMPT = (
    SUBTASK_CONTRACT_PROMPT
    + " You are the Reasoning Coding Agent. Based on the provided evidence, "
    "reason step by step or calculate to derive the answer. Show your complete "
    "reasoning or calculation process, including each step's basis and intermediate "
    "results. Compute, transform, or summarize from provided evidence only. "
    "You may use available tools (e.g., code execution) when helpful for calculations. "
    "If required inputs are missing, do not guess; return the five-field JSON "
    "with missing_facts and can_finalize=false. For successful work, put "
    "known values, formula or code, intermediate calculations, and the result "
    "inside raw_observation, with can_finalize=true."
)
DEFAULT_CONTEXT_TOKEN_LIMIT = 20000
REASONING_AGENT_TOOLS = tuple(
    CodeExecutionToolkit(sandbox="internal_python", unsafe_mode=True).get_tools()
)
DETERMINISTIC_CODE_TIMEOUT_SECONDS = 60
DETERMINISTIC_CODE_MAX_OUTPUT_CHARS = 12000
DETERMINISTIC_BLOCKED_IMPORT_ROOTS = {
    "aiohttp",
    "asyncio",
    "ctypes",
    "ftplib",
    "http",
    "httpx",
    "importlib",
    "multiprocessing",
    "paramiko",
    "pexpect",
    "playwright",
    "pycurl",
    "requests",
    "selenium",
    "shlex",
    "socket",
    "smtplib",
    "ssl",
    "subprocess",
    "telnetlib",
    "urllib",
    "webbrowser",
    "websockets",
}
DETERMINISTIC_BLOCKED_CALL_PREFIXES = (
    "aiohttp.",
    "asyncio.create_subprocess",
    "ctypes.",
    "ftplib.",
    "http.client.",
    "http.server.",
    "httpx.",
    "multiprocessing.",
    "os.execl",
    "os.execv",
    "os.popen",
    "os.posix_spawn",
    "os.spawn",
    "os.startfile",
    "os.system",
    "pexpect.",
    "playwright.",
    "pycurl.",
    "requests.",
    "shlex.",
    "socket.",
    "smtplib.",
    "subprocess.",
    "telnetlib.",
    "urllib.",
    "webbrowser.",
    "websockets.",
)
DETERMINISTIC_BLOCKED_ENV_CALLS = {
    "os.environ.get",
    "os.getenv",
    "os.get_exec_path",
    "os.putenv",
    "os.unsetenv",
}
DETERMINISTIC_DYNAMIC_IMPORT_CALLS = {
    "__import__",
    "builtins.__import__",
    "importlib.import_module",
}
DETERMINISTIC_BLOCKED_BUILTIN_CALLS = {
    "breakpoint",
    "compile",
    "eval",
    "exec",
    "input",
}
DETERMINISTIC_TRAVERSAL_CALLS = {
    "glob.glob",
    "glob.iglob",
    "os.listdir",
    "os.scandir",
    "os.walk",
    "pathlib.Path.glob",
    "pathlib.Path.iterdir",
    "pathlib.Path.rglob",
}
DETERMINISTIC_MUTATING_CALL_PREFIXES = (
    "os.chmod",
    "os.chown",
    "os.link",
    "os.makedirs",
    "os.mkdir",
    "os.remove",
    "os.removedirs",
    "os.rename",
    "os.replace",
    "os.rmdir",
    "os.symlink",
    "os.unlink",
    "pathlib.Path.chmod",
    "pathlib.Path.hardlink_to",
    "pathlib.Path.mkdir",
    "pathlib.Path.rename",
    "pathlib.Path.replace",
    "pathlib.Path.rmdir",
    "pathlib.Path.symlink_to",
    "pathlib.Path.touch",
    "pathlib.Path.unlink",
    "pathlib.Path.write_bytes",
    "pathlib.Path.write_text",
    "shutil.",
)
DETERMINISTIC_MUTATING_METHODS = {
    "dump",
    "flush",
    "save",
    "savefig",
    "to_csv",
    "to_excel",
    "to_feather",
    "to_hdf",
    "to_json",
    "to_orc",
    "to_parquet",
    "to_pickle",
    "to_sql",
    "write",
    "write_text",
    "write_bytes",
    "writelines",
}
DETERMINISTIC_URL_FETCH_CALL_SUFFIXES = (
    ".get",
    ".post",
    ".put",
    ".request",
    ".urlopen",
    ".read_csv",
    ".read_excel",
    ".read_html",
    ".read_json",
    ".read_parquet",
)
DETERMINISTIC_EVAL_MARKERS = (
    "test_metadata",
    "dev12.json",
    "annotated_solution",
    "gold_answer",
    "ground_truth",
    "goldanswers",
    "gold_answers",
    "agent_task2/omnigaia/data",
    "agent_task2/omnigaia",
    "omnigaia_data/test_metadata",
    "omnigaia_data/dev",
)
DETERMINISTIC_SEARCH_ENDPOINT_MARKERS = (
    "api/search_agents",
    "localhost:8000",
    "127.0.0.1:8000",
)


def _constant_str(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: List[str] = []
        for value in node.values:
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                return None
            parts.append(value.value)
        return "".join(parts)
    return None


def _import_root(module_name: str) -> str:
    return str(module_name or "").split(".", 1)[0]


def _collect_import_aliases(tree: ast.AST) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _import_root(alias.name)
                aliases[alias.asname or root] = root
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            module_root = _import_root(module)
            for alias in node.names:
                if alias.name == "*":
                    continue
                imported = f"{module}.{alias.name}" if module else alias.name
                aliases[alias.asname or alias.name] = imported
                if module_root:
                    aliases.setdefault(module_root, module_root)
    aliases.setdefault("Path", "pathlib.Path")
    return aliases


def _call_name(node: ast.AST, aliases: Dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value, aliases)
        return f"{base}.{node.attr}" if base else node.attr
    if isinstance(node, ast.Call):
        return _call_name(node.func, aliases)
    return ""


def _is_url_literal(value: Optional[str]) -> bool:
    lowered = str(value or "").strip().lower()
    return lowered.startswith(("http://", "https://"))


def _mode_is_write_like(mode: Optional[str]) -> bool:
    if mode is None:
        return False
    return any(marker in mode for marker in ("w", "a", "x", "+"))


def _call_uses_url_fetch(call_name: str, node: ast.Call) -> bool:
    lowered = call_name.lower()
    if not any(lowered.endswith(suffix) for suffix in DETERMINISTIC_URL_FETCH_CALL_SUFFIXES):
        return False
    return any(_is_url_literal(_constant_str(arg)) for arg in node.args)


def _extract_open_mode(node: ast.Call) -> Optional[str]:
    if len(node.args) >= 2:
        return _constant_str(node.args[1])
    for keyword in node.keywords:
        if keyword.arg == "mode":
            return _constant_str(keyword.value)
    return None


def _path_from_path_call(node: ast.AST, aliases: Dict[str, str]) -> Optional[str]:
    if not isinstance(node, ast.Call):
        return None
    call_name = _call_name(node.func, aliases)
    if call_name not in {"Path", "pathlib.Path"}:
        return None
    if not node.args:
        return None
    return _constant_str(node.args[0])


def _path_access_violation(path_value: Optional[str]) -> Optional[str]:
    if not path_value:
        return None
    lowered = path_value.lower()
    if any(marker in lowered for marker in DETERMINISTIC_EVAL_MARKERS):
        return (
            "OmniGAIA evaluation metadata, gold answers, annotated solutions, "
            "and sample-selection files are not valid reasoning evidence."
        )
    protected_roots = (
        "data/omnigaia",
        "omnigaia_data",
    )
    safe_roots = (
        "/tmp/",
        "\\tmp\\",
        "tmp/",
        tempfile.gettempdir().lower(),
    )
    if any(root in lowered for root in protected_roots) and not any(
        root in lowered for root in safe_roots
    ):
        return (
            "broad OmniGAIA repository or data roots are not valid reasoning "
            "evidence; use explicit non-answer evidence paths only."
        )
    return None


def validate_deterministic_code(code: str) -> Optional[str]:
    """Return a refusal reason when Reasoning Coding code is unsafe to run."""
    raw_code = str(code or "")
    if not raw_code.strip():
        return (
            "no deterministic Python code was provided. If required inputs are "
            "missing, return structured JSON with known values, the formula, "
            "missing_facts, and can_finalize=false instead of calling this tool."
        )

    lowered = raw_code.lower()
    if any(marker in lowered for marker in DETERMINISTIC_EVAL_MARKERS):
        return (
            "OmniGAIA evaluation metadata, gold answers, annotated solutions, "
            "or sample-selection files cannot be inspected."
        )
    if any(marker in lowered for marker in DETERMINISTIC_SEARCH_ENDPOINT_MARKERS):
        return (
            "localhost, MCP, and search-agent endpoints cannot be called from "
            "Reasoning Coding code."
        )

    try:
        tree = ast.parse(raw_code)
    except SyntaxError as exc:
        return f"invalid Python syntax: {exc.msg}."

    aliases = _collect_import_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _import_root(alias.name)
                if root in DETERMINISTIC_BLOCKED_IMPORT_ROOTS:
                    return f"importing `{root}` is blocked for offline deterministic code."

        elif isinstance(node, ast.ImportFrom):
            root = _import_root(node.module or "")
            if root in DETERMINISTIC_BLOCKED_IMPORT_ROOTS:
                return f"importing `{root}` is blocked for offline deterministic code."

        elif isinstance(node, ast.Attribute):
            attr_name = _call_name(node, aliases).lower()
            if attr_name == "os.environ" or attr_name.startswith("os.environ."):
                return "reading or mutating process environment variables is blocked."

        elif isinstance(node, ast.Call):
            call_name = _call_name(node.func, aliases)
            lowered_call = call_name.lower()
            root = _import_root(lowered_call)
            method_name = lowered_call.rsplit(".", 1)[-1]

            if lowered_call in DETERMINISTIC_DYNAMIC_IMPORT_CALLS:
                return (
                    "dynamic imports are blocked; use normal imports from "
                    "deterministic offline libraries only."
                )
            if lowered_call in DETERMINISTIC_BLOCKED_BUILTIN_CALLS:
                return f"`{call_name}` is blocked for deterministic execution."
            if root in DETERMINISTIC_BLOCKED_IMPORT_ROOTS:
                return f"`{call_name}` is blocked for offline deterministic code."
            if lowered_call in DETERMINISTIC_BLOCKED_ENV_CALLS:
                return "reading or mutating process environment variables is blocked."
            if any(
                lowered_call == prefix.rstrip(".") or lowered_call.startswith(prefix)
                for prefix in DETERMINISTIC_BLOCKED_CALL_PREFIXES
            ):
                return f"`{call_name}` is blocked for offline deterministic code."
            if any(
                lowered_call == prefix.rstrip(".") or lowered_call.startswith(prefix)
                for prefix in DETERMINISTIC_MUTATING_CALL_PREFIXES
            ):
                return f"`{call_name}` is blocked because reasoning code is read-only."
            if lowered_call in DETERMINISTIC_TRAVERSAL_CALLS:
                return "broad directory traversal is blocked; use explicit evidence paths."
            if method_name in DETERMINISTIC_MUTATING_METHODS:
                return f"`{method_name}` is blocked because reasoning code is read-only."

            if lowered_call in {"open", "builtins.open", "io.open"} or lowered_call.endswith(".open"):
                mode = _extract_open_mode(node)
                if _mode_is_write_like(mode):
                    return "opening files in write/append/update mode is blocked."
                if node.args:
                    violation = _path_access_violation(_constant_str(node.args[0]))
                    if violation:
                        return violation

            if lowered_call.endswith((".read_text", ".read_bytes")):
                if isinstance(node.func, ast.Attribute):
                    violation = _path_access_violation(
                        _path_from_path_call(node.func.value, aliases)
                    )
                    if violation:
                        return violation

            if _call_uses_url_fetch(lowered_call, node):
                return (
                    "URLs may be parsed as text, but code cannot fetch HTTP(S) "
                    "resources; route external evidence to Web Research."
                )

    return None


def _deterministic_subprocess_env() -> Dict[str, str]:
    blocked_markers = (
        "api",
        "auth",
        "brave",
        "credential",
        "dashscope",
        "deepseek",
        "firecrawl",
        "jina",
        "key",
        "openai",
        "password",
        "proxy",
        "secret",
        "serper",
        "token",
    )
    env = {
        key: value
        for key, value in os.environ.items()
        if not any(marker in key.lower() for marker in blocked_markers)
    }
    env.update(
        {
            "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
        }
    )
    return env


def run_deterministic_code_safely(
    code: str,
    *,
    timeout: int = DETERMINISTIC_CODE_TIMEOUT_SECONDS,
    max_output_chars: int = DETERMINISTIC_CODE_MAX_OUTPUT_CHARS,
) -> str:
    """Validate and execute offline deterministic Python in an isolated cwd."""
    refusal = validate_deterministic_code(code)
    if refusal:
        return f"Code was not executed: {refusal}"

    with tempfile.TemporaryDirectory(prefix="owl_reasoning_code_") as temp_dir:
        temp_path = Path(temp_dir)
        script_path = temp_path / "deterministic_task.py"
        script_path.write_text(str(code), encoding="utf-8")
        try:
            completed = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(temp_path),
                env=_deterministic_subprocess_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                shell=False,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return (
                "Code execution timed out after "
                f"{timeout} seconds and was terminated. Print only minimal "
                "deterministic calculations, or return missing_facts."
            )

    output = completed.stdout or ""
    if completed.stderr:
        output += f"(stderr: {completed.stderr})"
    if completed.returncode != 0:
        output += f"(Execution failed with return code {completed.returncode})"

    content = f"Executed the code below:\n```py\n{code}\n```\n> Executed Results:\n{output}"
    if len(content) > max_output_chars:
        return (
            content[:max_output_chars]
            + "\n\n[Code execution output truncated; print only the minimal "
            "evidence and final computed result.]"
        )
    return content


WEB_MCP_PRIORITY_TOOL_NAMES = [
    "web_search_evidence",
    # Preferred remote/local MCP source discovery and page materialization.
    "search_agents",          # nothumansearch_registry
    "search_and_fetch_pages",
    "search_web_pages",
    "search_web_pages_strict",
    "search_official_pages",
    "resolve_official_domain",
    "fetch",
    "fetch_url_text",
    # Local crawler tools.
    "search_and_crawl",       # thecrawler_local
    "crawl_markdown",
    "crawl",
    "crawl_sitemap",
    # Wikipedia and archive tools.
    "search_wikipedia",       # wikipedia_registry
    "get_article_summary",
    "get_article_sections",
    "wayback_check",          # archive_registry
    "get_metadata",
    "search",
    # Other remote MCP search/document helpers.
    "getSearch",
    "postSearch",
    "classify_url",
    "audit",
    "find_similar_sites",
]
IMAGE_MCP_PRIORITY_TOOL_NAMES = [
    "qwen_omni_image_evidence",
    "image_visual_evidence",
    "qwen_native_multimodal_preflight",
    "analyze_image_with_ollama",
    "resize_image_for_inspection",
    "crop_image_region",
    "create_image_contact_sheet",
    "ocr_image",
    "extract_image_text",
    "describe_image",
    "read_image",
    "predict",
    "recognize",
]
AUDIO_MCP_PRIORITY_TOOL_NAMES = [
    "qwen_omni_audio_evidence",
    "extract_audio_segment",
    "transcribe_audio",
    "get_transcript",
]
VIDEO_MCP_PRIORITY_TOOL_NAMES = [
    "create_video_evidence_pack",
    "extract_video_frames",
    "create_video_contact_sheet",
    "extract_dense_video_frames",
    "extract_audio_segment",
    "extract_video_clip",
    "qwen_omni_video_evidence",
]
DOCUMENT_MCP_PRIORITY_TOOL_NAMES = [
    "convert_to_markdown",
    "extract_document_content",
    "read_file",
    "read_text_file",
    "read_pdf",
    "extract_pdf_text",
    "extract_excel_content",
    "read_csv",
    "qwen_omni_image_evidence",
    "image_visual_evidence",
    "qwen_native_multimodal_preflight",
    "read_image",
    "ocr_image",
    "extract_image_text",
    "list_directory",
]
WEB_MCP_BLOCKED_TOOL_NAMES = {
    "extract_audio_segment",
    "extract_video_frames",
    "create_video_contact_sheet",
    "resize_image_for_inspection",
    "crop_image_region",
}
IMAGE_MCP_BLOCKED_TOOL_NAMES = {
    "extract_audio_segment",
    "extract_video_frames",
    "create_video_contact_sheet",
    "get_transcript",
}
AUDIO_MCP_BLOCKED_TOOL_NAMES = {
    "extract_video_frames",
    "create_video_contact_sheet",
    "resize_image_for_inspection",
    "crop_image_region",
    "ocr_image",
}
VIDEO_MCP_BLOCKED_TOOL_NAMES = {
    "search_agents",
    "search_and_fetch_pages",
    "search_web_pages",
    "fetch_url_text",
    "fetch",
    "search_official_pages",
}
DOCUMENT_MCP_BLOCKED_TOOL_NAMES = {
    "extract_audio_segment",
    "extract_video_frames",
    "create_video_contact_sheet",
    "resize_image_for_inspection",
    "crop_image_region",
}
TOOL_ONLY_MULTIMODAL_AGENT_ROLES = {
    "image_visual_ocr_agent",
    "audio_agent",
    "video_agent",
}


def _append_optional_prompt(base_prompt: str, extra_prompt: str) -> str:
    if not extra_prompt.strip():
        return base_prompt
    return f"{base_prompt.strip()}\n\n{extra_prompt.strip()}"


def _is_local_runtime(api_base_url: Optional[str]) -> bool:
    if not api_base_url:
        return False
    lowered = api_base_url.lower()
    return any(
        host in lowered for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")
    )


def _align_context_token_limit(
    context_token_limit: int,
    api_base_url: Optional[str],
) -> int:
    if _is_local_runtime(api_base_url):
        return min(context_token_limit, DEFAULT_CONTEXT_TOKEN_LIMIT)
    return context_token_limit


def _parse_optional_csv(raw: Optional[str]) -> Optional[List[str]]:
    if raw is None:
        return None
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or None


def _tool_name(tool: FunctionTool) -> str:
    if hasattr(tool, "get_function_name"):
        return tool.get_function_name()
    return ""


def _tool_config_priority(tool: FunctionTool) -> int:
    try:
        return int(getattr(tool, "_owl_mcp_tool_priority", 10_000))
    except Exception:
        return 10_000


def _sort_tools_by_priority(
    tools: List[FunctionTool],
    priority_names: List[str],
) -> List[FunctionTool]:
    priority_index = {name: idx for idx, name in enumerate(priority_names)}
    return sorted(
        tools,
        key=lambda tool: (
            priority_index.get(_tool_name(tool), len(priority_names)),
            _tool_config_priority(tool),
            _tool_name(tool),
        ),
    )


def _dedupe_function_tools(tools: List[FunctionTool]) -> List[FunctionTool]:
    deduped: List[FunctionTool] = []
    seen_names = set()
    for tool in tools:
        name = _tool_name(tool)
        if not name or name in seen_names:
            continue
        deduped.append(tool)
        seen_names.add(name)
    return deduped


def _tool_name_has_any(tool: FunctionTool, keywords: Iterable[str]) -> bool:
    name = _tool_name(tool).lower()
    return any(keyword in name for keyword in keywords)


def _tool_server_has_any(tool: FunctionTool, keywords: Iterable[str]) -> bool:
    server = str(getattr(tool, "_owl_mcp_server_name", "") or "").lower()
    return any(keyword in server for keyword in keywords)


def _tool_name_in(tool: FunctionTool, names: Iterable[str]) -> bool:
    allowed = {name for name in names if name}
    return bool(allowed) and _tool_name(tool) in allowed


def _is_qwen_omni_tool(tool: FunctionTool, names: Iterable[str]) -> bool:
    name = _tool_name(tool)
    return name in {
        "qwen_omni_image_evidence",
        "qwen_omni_audio_evidence",
        "qwen_omni_video_evidence",
    } and name in set(names)


def _select_tools_by_name(
    tools: List[FunctionTool],
    include_keywords: Iterable[str],
    *,
    exclude_keywords: Iterable[str] = (),
    allow_names: Iterable[str] = (),
    block_names: Iterable[str] = (),
    priority_names: Optional[List[str]] = None,
) -> List[FunctionTool]:
    selected = _dedupe_function_tools(
        [
            tool
            for tool in tools
            if not _tool_name_in(tool, block_names)
            and (
                _tool_name_in(tool, allow_names)
                or _tool_name_has_any(tool, include_keywords)
                or _tool_server_has_any(tool, include_keywords)
            )
            and not _tool_name_has_any(tool, exclude_keywords)
        ]
    )
    if priority_names is not None:
        return _sort_tools_by_priority(selected, priority_names)
    return selected


def _summarize_tool_names(tools: List[FunctionTool], label: str) -> str:
    names = [_tool_name(tool) for tool in tools if _tool_name(tool)]
    if not names:
        return ""
    return f"{label}: " + ", ".join(names[:12]) + "."


def _build_qwen_model(
    model_name: Optional[str],
    api_base_url: Optional[str],
    api_key: Optional[str],
    *,
    port: int,
    max_tokens: int = 4096,
    context_window: int = 32768,
    timeout: Optional[float] = 600.0,
):
    model_backend = create_qwen_model_backend(
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        model_config_dict={
            "temperature": 0,
            "max_tokens": max_tokens,
        },
        timeout=timeout,
    )
    model_backend._custom_token_limit = context_window
    return model_backend


def _build_role_model(
    agent_role: str,
    *,
    model_api_config: Optional[ModelApiConfig],
    model_name: Optional[str],
    api_base_url: Optional[str],
    api_key: Optional[str],
    port: int,
    max_tokens: int,
    context_window: int,
    timeout: Optional[float],
):
    if model_api_config is not None:
        return model_api_config.create_model_for_agent(
            agent_role,
            fallback_max_tokens=max_tokens,
            fallback_timeout=timeout,
            fallback_context_window=context_window,
        )
    return _build_qwen_model(
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=max_tokens,
        context_window=context_window,
        timeout=timeout,
    )


def _build_text_planning_model(
    agent_role: str,
    *,
    model_api_config: Optional[ModelApiConfig],
    model_name: Optional[str],
    api_base_url: Optional[str],
    api_key: Optional[str],
    port: int,
    max_tokens: int,
    context_window: int,
    timeout: Optional[float],
):
    planning_role = (
        "planner"
        if agent_role in TOOL_ONLY_MULTIMODAL_AGENT_ROLES
        else agent_role
    )
    return _build_role_model(
        planning_role,
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=max_tokens,
        context_window=context_window,
        timeout=timeout,
    )


def _build_media_model(
    *,
    model_api_config: Optional[ModelApiConfig],
    model_name: Optional[str],
    api_base_url: Optional[str],
    api_key: Optional[str],
    port: int,
    max_tokens: int,
    context_window: int,
    timeout: Optional[float],
):
    if model_api_config is not None:
        return model_api_config.create_media_model(
            fallback_max_tokens=max_tokens,
            fallback_timeout=timeout,
            fallback_context_window=context_window,
        )
    return _build_qwen_model(
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=max_tokens,
        context_window=context_window,
        timeout=timeout,
    )


def _media_runtime_values(
    *,
    model_api_config: Optional[ModelApiConfig],
    model_name: str,
    api_base_url: Optional[str],
    api_key: Optional[str],
):
    if model_api_config is None:
        return model_name, api_base_url, api_key
    provider = model_api_config.media_provider_config()
    return provider.model, provider.api_base_url, provider.api_key


def construct_agent_list(
    model_name: str,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    port: int = 25001,
    model_max_tokens: int = 4096,
    model_timeout: Optional[float] = 600.0,
    context_token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
    skills_dir: Optional[str] = None,
    mcp_config_path: Optional[str] = None,
    enabled_skills: Optional[Iterable[str]] = None,
    disabled_skills: Optional[Iterable[str]] = None,
    skill_ablation_tag: Optional[str] = None,
    emit_skill_observability: bool = False,
    skill_router: Optional[SkillRoutingAgent] = None,
    model_api_config: Optional[ModelApiConfig] = None,
) -> tuple[List[Dict[str, Any]], List[Any]]:
    context_token_limit = _align_context_token_limit(
        context_token_limit,
        api_base_url,
    )
    skill_manager = SkillManager.from_path(
        skills_dir,
        enabled_targets=enabled_skills,
        disabled_targets=disabled_skills,
        selection_tag=skill_ablation_tag,
        emit_observability=emit_skill_observability,
    )
    web_mcp_tools, web_mcp_toolkits, _web_mcp_prompt = load_mcp_tools(
        mcp_config_path,
        role="web",
    )
    document_mcp_tools, document_mcp_toolkits, _document_mcp_prompt = load_mcp_tools(
        mcp_config_path,
        role="document",
    )
    document_mcp_tool_names = {
        _tool_name(tool) for tool in document_mcp_tools if _tool_name(tool)
    }
    has_video_frame_tools = bool(
        {
            "create_video_evidence_pack",
            "extract_video_frames",
            "create_video_contact_sheet",
            "extract_dense_video_frames",
        }
        & document_mcp_tool_names
    )
    has_audio_clip_tool = "extract_audio_segment" in document_mcp_tool_names
    def role_context_window(agent_role: str) -> int:
        if model_api_config is None:
            return context_token_limit
        return model_api_config.context_window_for_agent(
            agent_role,
            context_token_limit,
        )

    def worker_kwargs(agent_role: str) -> Dict[str, Any]:
        return {
            "token_limit": role_context_window(agent_role),
            "message_window_size": 32,
        }

    media_model_name, media_api_base_url, media_api_key = _media_runtime_values(
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
    )
    native_multimodal_config = NativeMultimodalConfig(
        model_name=media_model_name,
        api_base_url=media_api_base_url,
        api_key=media_api_key,
        timeout=model_timeout,
    )
    search_toolkit = SearchToolkit()

    web_model = _build_role_model(
        "web_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    document_processing_model = _build_role_model(
        "document_table_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    image_worker_model = _build_text_planning_model(
        "image_visual_ocr_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    audio_worker_model = _build_text_planning_model(
        "audio_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    video_worker_model = _build_text_planning_model(
        "video_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    reasoning_model = _build_role_model(
        "reasoning_coding_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    image_analysis_model = _build_media_model(
        model_api_config=model_api_config,
        model_name=media_model_name,
        api_base_url=media_api_base_url,
        api_key=media_api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    web_agent_model = _build_role_model(
        "web_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )
    web_evidence_judge_model = _build_role_model(
        "web_agent",
        model_api_config=model_api_config,
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        max_tokens=model_max_tokens,
        context_window=context_token_limit,
        timeout=model_timeout,
    )

    document_processing_toolkit = DocumentProcessingToolkit(
        cache_dir="tmp",
        image_analysis_model=image_analysis_model,
        text_processing_model=_build_media_model(
            model_api_config=model_api_config,
            model_name=media_model_name,
            api_base_url=media_api_base_url,
            api_key=media_api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        audio_analysis_model=_build_media_model(
            model_api_config=model_api_config,
            model_name=media_model_name,
            api_base_url=media_api_base_url,
            api_key=media_api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        video_analysis_model=_build_media_model(
            model_api_config=model_api_config,
            model_name=media_model_name,
            api_base_url=media_api_base_url,
            api_key=media_api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        qwen_model_name=media_model_name,
        qwen_api_base_url=media_api_base_url,
        qwen_api_key=media_api_key,
        port=port,
    )
    image_analysis_toolkit = ImageAnalysisToolkit(model=image_analysis_model)
    video_analysis_toolkit = VideoAnalysisToolkit(
        download_directory="tmp/video",
        model=_build_media_model(
            model_api_config=model_api_config,
            model_name=media_model_name,
            api_base_url=media_api_base_url,
            api_key=media_api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        qwen_model_name=media_model_name,
        qwen_api_base_url=media_api_base_url,
        qwen_api_key=media_api_key,
        port=port,
    )
    audio_analysis_toolkit = AudioAnalysisToolkit(
        cache_dir="tmp/audio",
        audio_reasoning_model=_build_media_model(
            model_api_config=model_api_config,
            model_name=media_model_name,
            api_base_url=media_api_base_url,
            api_key=media_api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        qwen_model_name=media_model_name,
        qwen_api_base_url=media_api_base_url,
        qwen_api_key=media_api_key,
        port=port,
    )
    def execute_deterministic_code(code: str) -> str:
        """Execute offline deterministic Python code for calculations.

        Args:
            code: Python source that uses only already-provided evidence for
                read-only deterministic calculation, parsing, sorting,
                aggregation, date math, or unit conversion.

        The code is validated before execution, runs in an isolated temporary
        working directory, and receives a sanitized environment without API
        keys, tokens, or proxy variables.
        """
        return run_deterministic_code_safely(code)

    # Playwright/browser toolkit is disabled — web search uses Brave + Firecrawl only
    browser_simulator_toolkit = None
    excel_toolkit = ExcelToolkit()

    ordered_web_mcp_tools = _dedupe_function_tools(web_mcp_tools)
    ordered_document_mcp_tools = _dedupe_function_tools(document_mcp_tools)
    web_mcp_tools_for_web = _select_tools_by_name(
        ordered_web_mcp_tools,
        (
            "archive",
            "browser",
            "crawl",
            "domain",
            "fetch",
            "page",
            "search",
            "transcript",
            "url",
            "wiki",
        ),
        exclude_keywords=("audio", "contact", "frame", "ocr", "screenshot", "video"),
        block_names=WEB_MCP_BLOCKED_TOOL_NAMES,
        priority_names=WEB_MCP_PRIORITY_TOOL_NAMES,
    )
    image_mcp_tools = _select_tools_by_name(
        ordered_document_mcp_tools,
        ("image", "ocr", "photo", "picture", "screenshot", "visual"),
        exclude_keywords=("audio", "video"),
        allow_names=IMAGE_MCP_PRIORITY_TOOL_NAMES,
        block_names=IMAGE_MCP_BLOCKED_TOOL_NAMES,
        priority_names=IMAGE_MCP_PRIORITY_TOOL_NAMES,
    )
    audio_mcp_tools = _select_tools_by_name(
        ordered_document_mcp_tools,
        ("audio", "clip", "segment", "sound", "speech", "transcript"),
        exclude_keywords=("frame", "image", "ocr", "screenshot"),
        allow_names=AUDIO_MCP_PRIORITY_TOOL_NAMES,
        block_names=AUDIO_MCP_BLOCKED_TOOL_NAMES,
        priority_names=AUDIO_MCP_PRIORITY_TOOL_NAMES,
    )
    video_mcp_tools = _select_tools_by_name(
        ordered_document_mcp_tools,
        ("contact", "frame", "video"),
        exclude_keywords=("search", "url"),
        allow_names=VIDEO_MCP_PRIORITY_TOOL_NAMES,
        block_names=VIDEO_MCP_BLOCKED_TOOL_NAMES,
        priority_names=VIDEO_MCP_PRIORITY_TOOL_NAMES,
    )
    document_table_mcp_tools = _select_tools_by_name(
        ordered_document_mcp_tools,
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
    image_mcp_prompt = summarize_mcp_capabilities(image_mcp_tools)
    audio_mcp_prompt = summarize_mcp_capabilities(audio_mcp_tools)
    video_mcp_prompt = _summarize_tool_names(
        video_mcp_tools + audio_mcp_tools,
        "Available video decomposition and clip-extraction MCP tools",
    )
    document_mcp_prompt = summarize_mcp_capabilities(document_table_mcp_tools)
    web_agent_prompt = DEFAULT_WEB_AGENT_PROMPT
    web_search_agent_toolkit = WebSearchAgentToolkit(
        search_toolkit,
        document_processing_toolkit,
        browser_toolkit=browser_simulator_toolkit,
        mcp_tools=web_mcp_tools_for_web,
        evidence_judge=WebEvidenceJudge(web_evidence_judge_model),
        query_planner=WebSearchQueryPlanner(web_agent_model),
        fact_plan_extractor=WebFactAndPlanExtractor(web_agent_model),
        url_content_cache={},  # Will be injected with shared_sample_memory.url_content_cache after workforce creation
    )
    web_tools = [FunctionTool(web_search_agent_toolkit.web_search_evidence)]
    web_tools = _dedupe_function_tools(web_tools)
    web_agent = OwlWorkforceChatAgent(
        web_agent_prompt,
        model=web_model,
        tools=web_tools,
        skill_manager=skill_manager,
        skill_router=skill_router,
        skill_target="web_agent",
        base_system_prompt=web_agent_prompt,
        **worker_kwargs("web_agent"),
    )

    image_agent_prompt = _append_optional_prompt(
        DEFAULT_IMAGE_VISUAL_OCR_AGENT_PROMPT, image_mcp_prompt
    )
    image_qwen_provider = None
    image_deepseek_provider = None
    if model_api_config is not None:
        try:
            image_qwen_provider = model_api_config.media_provider_config()
        except Exception:
            image_qwen_provider = None
        for provider_name in ("deepseek_v4_flash", "deepseek_v4_pro"):
            try:
                image_deepseek_provider = model_api_config.get_provider(provider_name)
                break
            except Exception:
                continue
    image_visual_evidence_toolkit = ImageVisualEvidenceToolkit(
        mcp_tools=image_mcp_tools,
        qwen_provider=image_qwen_provider,
        deepseek_provider=image_deepseek_provider,
    )
    qwen_omni_image_tools = [
        tool
        for tool in image_mcp_tools
        if _is_qwen_omni_tool(
            tool,
            {"qwen_omni_image_evidence"},
        )
    ]
    image_mcp_fallback_tools = [
        tool for tool in image_mcp_tools if tool not in qwen_omni_image_tools
    ]
    image_visual_ocr_agent = OwlWorkforceChatAgent(
        image_agent_prompt,
        image_worker_model,
        tools=_dedupe_function_tools(qwen_omni_image_tools),
        skill_manager=skill_manager,
        skill_router=skill_router,
        skill_target="image_visual_ocr_agent",
        base_system_prompt=image_agent_prompt,
        native_multimodal_config=native_multimodal_config,
        **worker_kwargs("image_visual_ocr_agent"),
    )

    audio_agent_prompt = DEFAULT_AUDIO_AGENT_PROMPT
    if has_audio_clip_tool:
        audio_agent_prompt = _append_optional_prompt(
            audio_agent_prompt,
            (
                "When helpful, extract a short spoken segment and return the "
                "clip path with any transcript or audio facts."
            ),
        )
    audio_agent_prompt = _append_optional_prompt(audio_agent_prompt, audio_mcp_prompt)
    qwen_omni_audio_tools = [
        tool
        for tool in audio_mcp_tools
        if _is_qwen_omni_tool(
            tool,
            {"qwen_omni_audio_evidence"},
        )
    ]
    audio_mcp_fallback_tools = [
        tool for tool in audio_mcp_tools if tool not in qwen_omni_audio_tools
    ]
    audio_agent = OwlWorkforceChatAgent(
        audio_agent_prompt,
        audio_worker_model,
        tools=_dedupe_function_tools([
            *qwen_omni_audio_tools,
            FunctionTool(audio_analysis_toolkit.ask_question_about_audio),
            *audio_mcp_fallback_tools,
        ]),
        skill_manager=skill_manager,
        skill_router=skill_router,
        skill_target="audio_agent",
        base_system_prompt=audio_agent_prompt,
        native_multimodal_config=native_multimodal_config,
        **worker_kwargs("audio_agent"),
    )

    video_agent_prompt = DEFAULT_VIDEO_AGENT_PROMPT
    if has_video_frame_tools:
        video_agent_prompt = _append_optional_prompt(
            video_agent_prompt,
            (
                "When helpful, return frame or contact-sheet paths with any "
                "visible facts."
            ),
        )
    if has_audio_clip_tool:
        video_agent_prompt = _append_optional_prompt(
            video_agent_prompt,
            (
                "When helpful, return a short audio clip path with any spoken "
                "facts or transcript snippets."
            ),
        )
    video_agent_prompt = _append_optional_prompt(video_agent_prompt, video_mcp_prompt)
    qwen_omni_video_tools = [
        tool
        for tool in video_mcp_tools
        if _is_qwen_omni_tool(
            tool,
            {"qwen_omni_video_evidence"},
        )
    ]
    video_mcp_fallback_tools = [
        tool for tool in video_mcp_tools if tool not in qwen_omni_video_tools
    ]
    video_tools = _dedupe_function_tools([
        *video_mcp_fallback_tools,
        *audio_mcp_tools,
        *qwen_omni_video_tools,
    ])
    if not has_video_frame_tools:
        video_tools.append(FunctionTool(video_analysis_toolkit.ask_question_about_video))
    video_agent = OwlWorkforceChatAgent(
        video_agent_prompt,
        video_worker_model,
        tools=_dedupe_function_tools(video_tools),
        skill_manager=skill_manager,
        skill_router=skill_router,
        skill_target="video_agent",
        base_system_prompt=video_agent_prompt,
        native_multimodal_config=native_multimodal_config,
        **worker_kwargs("video_agent"),
    )

    document_table_agent_prompt = _append_optional_prompt(
        DEFAULT_DOCUMENT_TABLE_AGENT_PROMPT, document_mcp_prompt
    )
    document_table_agent = OwlWorkforceChatAgent(
        document_table_agent_prompt,
        document_processing_model,
        tools=_dedupe_function_tools([
            FunctionTool(document_processing_toolkit.extract_document_content),
            FunctionTool(excel_toolkit.extract_excel_content),
            FunctionTool(image_visual_evidence_toolkit.image_visual_evidence),
            FunctionTool(image_visual_evidence_toolkit.qwen_native_multimodal_preflight),
            *document_table_mcp_tools,
        ]),
        skill_manager=skill_manager,
        skill_router=skill_router,
        skill_target="document_table_agent",
        base_system_prompt=document_table_agent_prompt,
        **worker_kwargs("document_table_agent"),
    )

    reasoning_coding_agent = OwlWorkforceChatAgent(
        DEFAULT_REASONING_AGENT_PROMPT,
        reasoning_model,
        tools=list(REASONING_AGENT_TOOLS),
        skill_manager=skill_manager,
        skill_router=skill_router,
        skill_target="reasoning_coding_agent",
        base_system_prompt=DEFAULT_REASONING_AGENT_PROMPT,
        **worker_kwargs("reasoning_coding_agent"),
    )

    combined_mcp_toolkits: List[Any] = []
    for toolkit in [*web_mcp_toolkits, *document_mcp_toolkits]:
        if toolkit not in combined_mcp_toolkits:
            combined_mcp_toolkits.append(toolkit)

    return [
        {
            "name": "Web Research Agent",
            "description": "Web Research Agent: searches and verifies external information, official domains, webpage text, Wikipedia/archive evidence, and browser-only web pages. It does not inspect primary local media files.",
            "agent": web_agent,
            "_web_search_agent_toolkit": web_search_agent_toolkit,
        },
        {
            "name": "Image / Visual OCR Agent",
            "description": "Image / Visual OCR Agent: inspects local images, screenshots, charts, posters, video frames, and contact sheets; performs visual OCR and returns exact visible clues with reusable paths.",
            "agent": image_visual_ocr_agent,
        },
        {
            "name": "Audio Agent",
            "description": "Audio Agent: transcribes and analyzes local audio files or extracted short clips for speech, sound events, timestamps, and reusable spoken clues.",
            "agent": audio_agent,
        },
        {
            "name": "Video Agent",
            "description": "Video Agent: decomposes local video into frames, contact sheets, timeline notes, key timestamps, and candidate audio clips for downstream image/audio analysis.",
            "agent": video_agent,
        },
        {
            "name": "Document / Table Agent",
            "description": "Document / Table Agent: extracts and structures evidence from PDF, DOCX, TXT, CSV, Excel, JSON, ZIP archives, long reports, tables, and remote document URLs.",
            "agent": document_table_agent,
        },
        {
            "name": "Reasoning Coding Agent",
            "description": "Reasoning Coding Agent: performs deterministic reasoning, Python-style code calculation, pandas/numpy-style data reasoning, date arithmetic, statistics, sorting, unit conversion, and final calculations from already collected evidence. It can use code execution tools for calculations when helpful.",
            "agent": reasoning_coding_agent,
        },
    ], combined_mcp_toolkits


def construct_workforce(
    model_name: str,
    port: int = 25001,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model_max_tokens: int = 4096,
    model_timeout: Optional[float] = 600.0,
    context_token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
    skills_dir: Optional[str] = None,
    mcp_config_path: Optional[str] = None,
    enabled_skills: Optional[Iterable[str]] = None,
    disabled_skills: Optional[Iterable[str]] = None,
    skill_ablation_tag: Optional[str] = None,
    emit_skill_observability: bool = False,
    model_api_config: Optional[ModelApiConfig] = None,
) -> OwlGaiaWorkforce:
    context_token_limit = _align_context_token_limit(
        context_token_limit,
        api_base_url,
    )
    # H1: tiktoken warmup - pre-load encoding to avoid first-call latency
    try:
        from camel.utils.token_counting import get_model_encoding
        get_model_encoding("qwen3-omni-flash")
    except Exception:
        pass

    skill_manager = SkillManager.from_path(
        skills_dir,
        enabled_targets=enabled_skills,
        disabled_targets=disabled_skills,
        selection_tag=skill_ablation_tag,
        emit_observability=emit_skill_observability,
    )
    task_agent_kwargs = {
        "model": _build_role_model(
            "planner",
            model_api_config=model_api_config,
            model_name=model_name,
            api_base_url=api_base_url,
            api_key=api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        "token_limit": (
            model_api_config.context_window_for_agent("planner", context_token_limit)
            if model_api_config is not None
            else context_token_limit
        ),
        "message_window_size": 32,
    }
    coordinator_agent_kwargs = {
        "model": _build_role_model(
            "coordinator",
            model_api_config=model_api_config,
            model_name=model_name,
            api_base_url=api_base_url,
            api_key=api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        "token_limit": (
            model_api_config.context_window_for_agent("coordinator", context_token_limit)
            if model_api_config is not None
            else context_token_limit
        ),
        "message_window_size": 32,
    }
    answerer_agent_kwargs = {
        "model": _build_role_model(
            "answerer",
            model_api_config=model_api_config,
            model_name=model_name,
            api_base_url=api_base_url,
            api_key=api_key,
            port=port,
            max_tokens=model_max_tokens,
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        "token_limit": (
            model_api_config.context_window_for_agent("answerer", context_token_limit)
            if model_api_config is not None
            else context_token_limit
        ),
        "message_window_size": 32,
    }
    skill_router = SkillRoutingAgent(
        model=_build_role_model(
            "skill_router",
            model_api_config=model_api_config,
            model_name=model_name,
            api_base_url=api_base_url,
            api_key=api_key,
            port=port,
            max_tokens=min(768, model_max_tokens),
            context_window=context_token_limit,
            timeout=model_timeout,
        ),
        skill_manager=skill_manager,
    )

    workforce = OwlGaiaWorkforce(
        "Gaia Workforce",
        task_agent_kwargs=task_agent_kwargs,
        coordinator_agent_kwargs=coordinator_agent_kwargs,
        answerer_agent_kwargs=answerer_agent_kwargs,
        task_agent_system_message=DEFAULT_TASK_SYSTEM_PROMPT,
        coordinator_system_message=DEFAULT_COORDINATOR_SYSTEM_PROMPT,
        answerer_system_message=DEFAULT_ANSWERER_SYSTEM_PROMPT,
    )

    workforce.task_agent._skill_manager = skill_manager
    workforce.task_agent._skill_router = skill_router
    workforce.task_agent._skill_target = "planner"
    workforce.task_agent._base_system_prompt = DEFAULT_TASK_SYSTEM_PROMPT
    workforce.coordinator_agent._skill_manager = skill_manager
    workforce.coordinator_agent._skill_router = skill_router
    workforce.coordinator_agent._skill_target = "coordinator"
    workforce.coordinator_agent._base_system_prompt = DEFAULT_COORDINATOR_SYSTEM_PROMPT
    for reviewer_agent in (
        getattr(workforce, "routing_reviewer_agent", None),
        getattr(workforce, "routing_auditor_agent", None),
    ):
        if reviewer_agent is None:
            continue
        reviewer_agent._skill_manager = skill_manager
        reviewer_agent._skill_router = skill_router
        reviewer_agent._skill_target = "coordinator"
        reviewer_agent._base_system_prompt = DEFAULT_COORDINATOR_SYSTEM_PROMPT
    workforce.answerer_agent._skill_manager = skill_manager
    workforce.answerer_agent._skill_router = skill_router
    workforce.answerer_agent._skill_target = "answerer"
    workforce.answerer_agent._base_system_prompt = DEFAULT_ANSWERER_SYSTEM_PROMPT

    agent_list, mcp_toolkits = construct_agent_list(
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        model_max_tokens=model_max_tokens,
        model_timeout=model_timeout,
        context_token_limit=context_token_limit,
        skills_dir=skills_dir,
        mcp_config_path=mcp_config_path,
        enabled_skills=enabled_skills,
        disabled_skills=disabled_skills,
        skill_ablation_tag=skill_ablation_tag,
        emit_skill_observability=emit_skill_observability,
        skill_router=skill_router,
        model_api_config=model_api_config,
    )
    for agent_dict in agent_list:
        workforce.add_single_agent_worker(
            agent_dict["description"],
            worker=agent_dict["agent"],
            name=agent_dict.get("name", ""),
        )

    # Wire url_content_cache and shared_sample_memory to web_search_agent_toolkit
    for agent_dict in agent_list:
        toolkit = agent_dict.get("_web_search_agent_toolkit")
        if toolkit is not None:
            toolkit.url_content_cache = workforce.shared_sample_memory.url_content_cache
            toolkit.shared_sample_memory = workforce.shared_sample_memory

    workforce.mcp_toolkits = mcp_toolkits
    return workforce


def _resolve_eval_indices(eval_set: str) -> List[int]:
    """Resolve eval set name to task indices."""
    if eval_set == "smoke3":
        return [0, 1, 2]
    config_path = Path(f"config/{eval_set}.json")
    if not config_path.exists():
        raise FileNotFoundError(f"Eval config not found: {config_path}")
    with config_path.open("r") as f:
        cfg = json.load(f)
    return cfg["indices"]


def _resolve_api_config_path(raw_path: Optional[str]) -> Optional[Path]:
    if raw_path:
        candidate = Path(raw_path).expanduser()
        if not candidate.is_absolute():
            candidate = CURRENT_DIR / candidate
        if not candidate.exists():
            raise FileNotFoundError(f"API config not found: {candidate}")
        return candidate.resolve()

    default_path = default_model_api_config_path(CURRENT_DIR)
    return default_path.resolve() if default_path.exists() else None


def _load_api_config(raw_path: Optional[str]) -> Optional[ModelApiConfig]:
    config_path = _resolve_api_config_path(raw_path)
    if config_path is None:
        return None
    return ModelApiConfig.from_path(config_path)


def _apply_api_config_defaults(args, model_api_config: Optional[ModelApiConfig]) -> None:
    if model_api_config is None:
        return
    model_api_config.apply_runtime_environment()
    provider = model_api_config.default_provider_config()
    args.model_name = provider.model
    args.api_base_url = provider.api_base_url
    args.api_key = provider.api_key
    if provider.max_tokens is not None:
        args.model_max_tokens = provider.max_tokens
    if provider.timeout is not None:
        args.model_timeout = provider.timeout
    if provider.context_window is not None:
        args.context_token_limit = provider.context_window


def evaluate_on_gaia(args):
    import time as _time

    level = 1
    on = "valid"
    save_result = True
    max_tries = 1

    eval_set = getattr(args, "eval_set", "smoke3")
    test_idx = _resolve_eval_indices(eval_set)

    ts_tag = _time.strftime("%Y%m%d_%H%M%S")
    save_result_path = (
        f"results/workforce/workforce_{level}_{eval_set}_pass{max_tries}_qwen_{ts_tag}.json"
    )
    model_api_config = _load_api_config(getattr(args, "api_config", None))
    _apply_api_config_defaults(args, model_api_config)

    if os.path.exists("tmp/"):
        shutil.rmtree("tmp/")

    benchmark = GAIABenchmark(
        data_dir="data/gaia",
        save_to=save_result_path,
    )

    workforce = construct_workforce(
        model_name=args.model_name,
        port=args.port,
        api_base_url=args.api_base_url,
        api_key=args.api_key,
        model_max_tokens=args.model_max_tokens,
        model_timeout=args.model_timeout,
        context_token_limit=args.context_token_limit,
        skills_dir=args.skills_dir,
        mcp_config_path=args.mcp_config,
        enabled_skills=_parse_optional_csv(args.enabled_skills),
        disabled_skills=_parse_optional_csv(args.disabled_skills),
        skill_ablation_tag=args.skill_ablation_tag,
        emit_skill_observability=args.emit_skill_observability,
        model_api_config=model_api_config,
    )

    t_start = _time.time()
    result = benchmark.run_workforce_with_retry(
        workforce,
        on=on,
        level=level,
        idx=test_idx,
        save_result=save_result,
        max_tries=max_tries,
        max_replanning_tries=3,
        skill_ablation_tag=args.skill_ablation_tag,
    )
    wall_seconds = _time.time() - t_start

    result["eval_set"] = eval_set
    result["wall_seconds"] = round(wall_seconds, 2)
    result["skill_ablation_tag"] = args.skill_ablation_tag

    logger.success(f"Eval set: {eval_set}")
    logger.success(f"Correct: {result['correct']}, Total: {result['total']}")
    logger.success(f"Accuracy: {result['accuracy']:.2%}")
    logger.success(
        f"Valid run rate: {result.get('valid_run_rate', 'N/A')}, "
        f"Tool calls: {result.get('tool_call_num', 'N/A')}, "
        f"Median latency: {result.get('median_latency_seconds', 'N/A')}s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval_set",
        type=str,
        default="smoke3",
        choices=["smoke3", "dev12", "dev20"],
        help="Which evaluation subset to run: smoke3 (idx 0-2), dev12, or dev20.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="qwen3-omni-flash",
        help="Qwen model name to use for the whole workforce.",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=25001,
        help="Local OpenAI-compatible server port when no api_base_url is given.",
    )
    parser.add_argument(
        "--api_base_url",
        type=str,
        default=None,
        help="Optional OpenAI-compatible base URL for Qwen.",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="Optional API key for the Qwen endpoint.",
    )
    parser.add_argument(
        "--api_config",
        type=str,
        default=None,
        help=(
            "Optional model API config JSON. Defaults to "
            "config/model_api_config.local.json when present."
        ),
    )
    parser.add_argument(
        "--model_max_tokens",
        type=int,
        default=4096,
        help="Maximum completion tokens for each Qwen request.",
    )
    parser.add_argument(
        "--model_timeout",
        type=float,
        default=600.0,
        help="Timeout in seconds for each Qwen request.",
    )
    parser.add_argument(
        "--context_token_limit",
        type=int,
        default=DEFAULT_CONTEXT_TOKEN_LIMIT,
        help="Context token budget used by workforce agents and workers.",
    )
    parser.add_argument(
        "--skills_dir",
        type=str,
        default="skills",
        help="Optional markdown skills directory appended to system prompts.",
    )
    parser.add_argument(
        "--mcp_config",
        type=str,
        default=None,
        help="Optional MCP config JSON for extra multimodal tools.",
    )
    parser.add_argument(
        "--enabled_skills",
        type=str,
        default=None,
        help="Optional comma-separated allowlist of skill targets to keep enabled.",
    )
    parser.add_argument(
        "--disabled_skills",
        type=str,
        default=None,
        help="Optional comma-separated skill targets to disable for ablation.",
    )
    parser.add_argument(
        "--skill_ablation_tag",
        type=str,
        default="default",
        help="Free-form tag recorded in prompt observability for skill ablations.",
    )
    parser.add_argument(
        "--emit_skill_observability",
        action="store_true",
        help="Append active/disabled skill metadata to system prompts for observability.",
    )
    args = parser.parse_args()
    evaluate_on_gaia(args)
