import argparse
import json
import os
import re
import shutil
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

# Strip all ANSI escape codes from stdout/stderr (clean log files)
if not sys.stdout.isatty():
    import colorama
    colorama.init(strip=True)
    from colorama import AnsiToWin32
    _orig_stdout = sys.stdout
    _orig_stderr = sys.stderr
    sys.stdout = AnsiToWin32(_orig_stdout, strip=True).stream
    sys.stderr = AnsiToWin32(_orig_stderr, strip=True).stream

import requests
from loguru import logger


CURRENT_DIR = Path(__file__).resolve().parent
UTILS_DIR = CURRENT_DIR / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.append(str(UTILS_DIR))

from omnigaia import (
    attach_resolved_media_paths,
    load_omnigaia_samples,
    resolve_omnigaia_runtime_paths,
    summarize_media_inputs,
)
from model_api_config import ModelApiConfig, default_model_api_config_path
from answer_normalizer import (
    is_empty_answer,
    is_malformed_answer_fragment,
    is_process_text,
    normalize_final_answer,
)
from answer_verifier import VerifierDecision, llm_verify_answer, rule_based_verify
from budget_router import apply_runtime_budget, infer_runtime_budget
from tool_cache import ToolCache


DEFAULT_INPUT_FILE, DEFAULT_DATA_ROOT = resolve_omnigaia_runtime_paths()
DEFAULT_LOCAL_MODEL_NAME = "Qwen3-Omni-30B-A3B-Instruct"
DEFAULT_LOCAL_API_BASE_URL = "http://localhost:8901/v1"
DEFAULT_LOCAL_API_KEY = "EMPTY"
DEFAULT_MODEL_MAX_TOKENS = 4096
DEFAULT_MODEL_TIMEOUT = 300.0
DEFAULT_CONTEXT_TOKEN_LIMIT = 20000
DEFAULT_EVAL_MAX_TOKENS = 4096
DEFAULT_EVAL_TIMEOUT = 600.0
DEFAULT_EVAL_MAX_RETRIES = 3
LOCAL_NO_PROXY_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1")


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


def _apply_api_config_defaults(
    args: argparse.Namespace,
    model_api_config: Optional[ModelApiConfig],
) -> None:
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

    eval_provider = model_api_config.provider_for_eval()
    args.eval_model_name = eval_provider.model
    args.eval_api_base_url = eval_provider.api_base_url
    args.eval_api_key = eval_provider.api_key


def _parse_idx(raw_idx: Optional[str]) -> Optional[List[int]]:
    if raw_idx is None or raw_idx.strip() == "":
        return None
    return [int(part.strip()) for part in raw_idx.split(",") if part.strip()]


def _build_additional_info(sample) -> str:
    metadata_lines = [
        "Benchmark metadata:",
        f"- benchmark: OmniGAIA",
        f"- sample_id: {sample.sample_id}",
        "- task_difficulty: assess from the task text, evidence, and dependencies; do not rely on benchmark labels",
    ]
    if sample.category:
        metadata_lines.append(f"- category: {sample.category}")

    media_summary = summarize_media_inputs(sample.omni_modal_input)
    if not media_summary:
        media_summary = "- no media inputs were provided for this sample"

    instruction_lines = [
        "Task-specific instructions:",
        "- Treat the listed local media files as the primary multimodal evidence for the task.",
        "- When using media tools, refer to the absolute file paths listed below.",
        "- If external knowledge is required, use the available search or browser tools; use code only for deterministic calculation on already collected evidence.",
        "- Return enough evidence in subtask results so the final answerer can produce the final answer cleanly.",
    ]

    parts = [
        "\n".join(metadata_lines),
        "Local media files:\n" + media_summary,
        "\n".join(instruction_lines),
    ]
    return "\n\n".join(parts)


def _is_local_runtime(api_base_url: Optional[str]) -> bool:
    if not api_base_url:
        return False
    lowered = api_base_url.lower()
    return any(
        host in lowered for host in ("localhost", "127.0.0.1", "0.0.0.0", "::1")
    )


def _build_result_item(sample, data_root: str) -> Dict[str, Any]:
    item = attach_resolved_media_paths(
        sample.raw_item,
        data_root=data_root,
        require_media=False,
    )
    item["sample_id"] = sample.sample_id
    return item


def _json_safe_sample_id(sample_id: Any) -> str:
    raw = str(sample_id).strip()
    if not raw:
        raw = "unknown"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def _sample_result_path(result_item: Dict[str, Any], output_dir: Path) -> Path:
    return output_dir / f"{_json_safe_sample_id(result_item.get('sample_id'))}.json"


def _sample_trace_path(result_item: Dict[str, Any], output_dir: Path) -> Path:
    return (
        output_dir
        / "traces"
        / f"{_json_safe_sample_id(result_item.get('sample_id'))}.trace.json"
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(_make_json_safe(payload), f, indent=2, ensure_ascii=False)
        f.write("\n")
    temp_path.replace(path)


def _save_result_item(result_item: Dict[str, Any], output_dir: Path) -> Path:
    path = _sample_result_path(result_item, output_dir)
    _write_json(path, result_item)
    return path


def _save_trace_artifact(
    result_item: Dict[str, Any],
    output_dir: Path,
    *,
    trajectory: List[Dict[str, Any]],
    messages: List[Dict[str, Any]],
    evidence_nodes: List[Any],
) -> str:
    path = _sample_trace_path(result_item, output_dir)
    payload = {
        "sample_id": str(result_item.get("sample_id", "")),
        "result_file": _sample_result_path(result_item, output_dir).name,
        "created_at": _utc_now_iso(),
        "trajectory": trajectory,
        "messages": messages,
        "evidence_nodes": evidence_nodes,
    }
    _write_json(path, payload)
    return str(path.relative_to(output_dir))


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _mark_result_running(
    result_item: Dict[str, Any],
    *,
    started_at: str,
    t_sample_start: float,
    status_message: str,
) -> None:
    result_item["run_status"] = "running"
    result_item["progress_status"] = status_message
    result_item["started_at"] = started_at
    result_item["last_updated_at"] = _utc_now_iso()
    result_item["latency_seconds"] = round(time.time() - t_sample_start, 2)
    result_item["llm_eval_response"] = status_message


def _update_progress(
    result_item: Dict[str, Any],
    message: str,
    *,
    active_worker: Optional[str] = None,
    active_subtask: Optional[str] = None,
    attempt: Optional[int] = None,
) -> None:
    """Update progress info on result_item for heartbeat visibility."""
    parts = [message]
    if active_worker:
        parts.append(f"worker={active_worker}")
    if active_subtask:
        parts.append(f"subtask={active_subtask[:80]}")
    if attempt is not None:
        parts.append(f"attempt={attempt}")
    result_item["_progress_detail"] = " | ".join(parts)


def _start_result_heartbeat(
    result_item: Dict[str, Any],
    output_dir: Path,
    *,
    t_sample_start: float,
    started_at: str,
    workforce: Any = None,
    interval_seconds: float = 10.0,
) -> threading.Event:
    stop_event = threading.Event()

    def _heartbeat() -> None:
        while not stop_event.wait(interval_seconds):
            try:
                # Pull active worker info from workforce blackboard if available
                progress_parts: List[str] = []
                try:
                    bb = getattr(workforce, "shared_sample_memory", None)
                    if bb is not None:
                        active = bb.blackboard.get("active_worker")
                        task_c = bb.blackboard.get("active_subtask")
                        attempt_val = bb.blackboard.get("active_attempt")
                        if active:
                            progress_parts.append(f"worker={active}")
                        if task_c:
                            progress_parts.append(f"subtask={str(task_c)[:80]}")
                        if attempt_val is not None:
                            progress_parts.append(f"attempt={attempt_val}")
                except Exception:
                    pass
                base_msg = result_item.get("_progress_detail", "Sample is still running.") or "Sample is still running."
                if progress_parts:
                    progress_msg = f"{base_msg} | {' | '.join(progress_parts)}"
                else:
                    progress_msg = base_msg
                _mark_result_running(
                    result_item,
                    started_at=started_at,
                    t_sample_start=t_sample_start,
                    status_message=progress_msg,
                )
                _save_result_item(result_item, output_dir)
            except Exception as exc:
                logger.warning("Failed to refresh running result file: {}", exc)

    thread = threading.Thread(
        target=_heartbeat,
        name=f"result-heartbeat-{result_item.get('sample_id', 'unknown')}",
        daemon=True,
    )
    thread.start()
    return stop_event


def _load_rollout_result_items(output_dir: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not output_dir.exists():
        return items

    for path in sorted(output_dir.glob("*.json")):
        if (
            path.name == "summary.json"
            or path.name.endswith(".tmp")
            or path.name.endswith(".trace.json")
        ):
            continue
        try:
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
        except Exception as exc:
            logger.warning("Skipping unreadable rollout result file {}: {}", path, exc)
            continue
        if isinstance(payload, dict):
            payload.setdefault("sample_id", path.stem)
            items.append(payload)
        else:
            logger.warning("Skipping non-object rollout result file {}", path)
    return items


def _result_status(result_item: Dict[str, Any]) -> str:
    if result_item.get("run_status") == "running":
        return "running"
    if result_item.get("error"):
        return "error"
    if result_item.get("run_status") == "completed":
        return "completed"
    if str(result_item.get("llm_eval_response", "")).startswith("Dry-run mode"):
        return "dry_run"
    if result_item.get("predicted_answer"):
        return "completed"
    return "incomplete"


def _search_budget_used_count(value: Any) -> int:
    if isinstance(value, dict):
        return int(value.get("used", 0) or 0)
    try:
        return int(value or 0)
    except Exception:
        return 0


def _summary_item(result_item: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    return {
        "sample_id": str(result_item.get("sample_id", "")),
        "file": _sample_result_path(result_item, output_dir).name,
        "status": _result_status(result_item),
        "predicted_answer": result_item.get("predicted_answer", ""),
        "raw_predicted_answer": result_item.get("raw_predicted_answer", ""),
        "raw_prediction": result_item.get("raw_prediction", ""),
        "normalized_prediction": result_item.get("normalized_prediction", ""),
        "final_prediction": result_item.get("final_prediction", ""),
        "answer": result_item.get("answer", ""),
        "em_score": result_item.get("em_score", 0),
        "llm_equal": result_item.get("llm_equal", 0),
        "llm_eval_response": result_item.get("llm_eval_response", ""),
        "run_status": result_item.get("run_status", ""),
        "progress_status": result_item.get("progress_status", ""),
        "started_at": result_item.get("started_at", ""),
        "last_updated_at": result_item.get("last_updated_at", ""),
        "error": result_item.get("error"),
        "latency_seconds": result_item.get("latency_seconds"),
        "tool_call_num": result_item.get("tool_call_num", 0),
        "tool_calls_total": result_item.get(
            "tool_calls_total",
            result_item.get("tool_call_num", 0),
        ),
        "search_budget_used": result_item.get("search_budget_used", 0),
        "final_answer_validated": result_item.get("final_answer_validated", False),
        "valid_run": result_item.get("valid_run", False),
        "invalid_reason": result_item.get("invalid_reason", ""),
        "verifier_decision": result_item.get("verifier_decision", {}),
        "runtime_budget": result_item.get("runtime_budget", {}),
        "worker_calls": result_item.get("worker_calls", {}),
        "evidence_nodes_count": result_item.get("evidence_nodes_count", 0),
        "tool_cache_hits": result_item.get("tool_cache_hits", 0),
        "tool_cache_misses": result_item.get("tool_cache_misses", 0),
        "trace_file": result_item.get("trace_file", ""),
        "result_detail_mode": result_item.get("result_detail_mode", ""),
    }


def _sort_sample_id(value: str) -> Any:
    return (0, int(value)) if value.isdigit() else (1, value)


def _save_summary(
    results: Sequence[Dict[str, Any]],
    output_dir: Path,
    run_metadata: Dict[str, Any],
) -> None:
    merged: Dict[str, Dict[str, Any]] = {}
    for result_item in _load_rollout_result_items(output_dir):
        merged[str(result_item.get("sample_id", ""))] = result_item
    for result_item in results:
        merged[str(result_item.get("sample_id", ""))] = result_item

    summary_items = [
        _summary_item(item, output_dir)
        for _, item in sorted(merged.items(), key=lambda pair: _sort_sample_id(pair[0]))
    ]
    latencies = sorted(
        item.get("latency_seconds", 0)
        for item in merged.values()
        if item.get("latency_seconds") is not None
    )
    median_lat = latencies[len(latencies) // 2] if latencies else 0
    expected_ids = {str(sample_id) for sample_id in run_metadata.get("sample_ids", [])}
    total_ids = expected_ids | set(merged.keys())
    error_count = sum(1 for item in merged.values() if item.get("error"))
    completed_count = sum(
        1 for item in merged.values() if item.get("run_status") == "completed"
    )
    valid_count = sum(
        1
        for item in merged.values()
        if item.get("error") is None and item.get("valid_run")
    )
    em_correct = sum(1 for item in merged.values() if (item.get("em_score", 0) or 0) > 0)
    llm_equal_correct = sum(
        1 for item in merged.values() if (item.get("llm_equal", 0) or 0) > 0
    )
    invalid_reason_counts = Counter(
        str(item.get("invalid_reason") or "")
        for item in merged.values()
        if item.get("invalid_reason")
    )
    worker_call_totals: Counter[str] = Counter()
    for item in merged.values():
        worker_calls = item.get("worker_calls", {})
        if isinstance(worker_calls, dict):
            for worker_name, count in worker_calls.items():
                worker_call_totals[str(worker_name)] += int(count or 0)
    runtime_budgets = [
        item.get("runtime_budget", {})
        for item in merged.values()
        if isinstance(item.get("runtime_budget"), dict)
    ]
    web_budget_values = [
        float(budget.get("web_tool_calls"))
        for budget in runtime_budgets
        if budget.get("web_tool_calls") is not None
    ]
    timeout_budget_values = [
        float(budget.get("web_timeout"))
        for budget in runtime_budgets
        if budget.get("web_timeout") is not None
    ]
    summary = {
        "metadata": {
            **run_metadata,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        },
        "total": len(total_ids),
        "completed": completed_count,
        "valid": valid_count,
        "valid_run_rate": valid_count / len(total_ids) if total_ids else 0.0,
        "errors": error_count,
        "em_correct": em_correct,
        "llm_equal_correct": llm_equal_correct,
        "em_accuracy": em_correct / len(total_ids) if total_ids else 0.0,
        "llm_equal_accuracy": (
            llm_equal_correct / len(total_ids) if total_ids else 0.0
        ),
        "tool_calls_total": sum(
            item.get("tool_calls_total", item.get("tool_call_num", 0)) or 0
            for item in merged.values()
        ),
        "search_budget_used_total": sum(
            _search_budget_used_count(item.get("search_budget_used", 0))
            for item in merged.values()
        ),
        "median_latency_seconds": median_lat,
        "invalid_reason_counts": dict(invalid_reason_counts),
        "worker_call_totals": dict(worker_call_totals),
        "budget_router_enabled": bool(run_metadata.get("budget_router_enabled", False)),
        "answer_verifier_enabled": bool(
            run_metadata.get("answer_verifier_enabled", False)
        ),
        "tool_cache_enabled": bool(run_metadata.get("tool_cache_enabled", False)),
        "tool_cache_hits": sum(item.get("tool_cache_hits", 0) or 0 for item in merged.values()),
        "tool_cache_misses": sum(
            item.get("tool_cache_misses", 0) or 0 for item in merged.values()
        ),
        "avg_web_tool_calls_budget": (
            sum(web_budget_values) / len(web_budget_values)
            if web_budget_values
            else 0.0
        ),
        "avg_timeout_budget": (
            sum(timeout_budget_values) / len(timeout_budget_values)
            if timeout_budget_values
            else 0.0
        ),
        "items": summary_items,
    }
    _write_json(output_dir / "summary.json", summary)


def _normalize_eval_text(value: Any) -> str:
    """Mirror OmniGAIA's official EM normalizer: lowercase + whitespace folding."""
    if value is None:
        return ""
    text = str(value).lower()
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return " ".join(text.split())


def _resolve_eval_settings(args: argparse.Namespace) -> Tuple[str, str, str]:
    api_base_url = args.eval_api_base_url or args.api_base_url
    api_key = args.eval_api_key or args.api_key or DEFAULT_LOCAL_API_KEY
    model_name = args.eval_model_name or args.model_name
    if not api_base_url:
        raise ValueError("--eval_api_base_url is required when --eval_mode=llm")
    return api_base_url, api_key, model_name


def _chat_completions_url(api_base_url: str) -> str:
    base = api_base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return f"{base}/chat/completions"
    return f"{base}/v1/chat/completions"


def _parse_equivalence_response(content: str) -> Optional[bool]:
    cleaned = str(content or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    first_token = re.sub(r"[^A-Za-z]", "", cleaned.split()[0] if cleaned.split() else "")
    lowered = first_token.lower()
    if lowered == "correct":
        return True
    if lowered == "incorrect":
        return False
    if "incorrect" in cleaned.lower():
        return False
    if "correct" in cleaned.lower():
        return True
    return None


def _call_llm_equivalence_judge(
    question: str,
    predicted_answer: str,
    ground_truth: str,
    args: argparse.Namespace,
) -> Tuple[bool, str]:
    api_base_url, api_key, model_name = _resolve_eval_settings(args)
    _ensure_local_no_proxy(api_base_url)
    prompt = (
        "Please determine if the model correctly predicted the answer.\n"
        f"Question: {question}\n"
        f"Model Predicted Answer: {predicted_answer}\n"
        f"Labeled Answer: {ground_truth}\n"
        "Return 'Correct' if the model's prediction is completely accurate, "
        "otherwise return 'Incorrect'. Provide only this single word response."
    )
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.eval_max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}"}
    timeout = max(float(args.eval_timeout), 1.0)
    max_retries = max(int(args.eval_max_retries), 1)
    last_error: Optional[Exception] = None

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(
                _chat_completions_url(api_base_url),
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            content = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            parsed = _parse_equivalence_response(content)
            if parsed is None:
                return False, f"Unparseable evaluator response: {content}"
            return parsed, content
        except Exception as exc:
            last_error = exc
            if attempt < max_retries:
                time.sleep(min(2 ** attempt, 8))

    return False, f"Eval request failed after {max_retries} attempts: {last_error}"


def _evaluate_result_item(result_item: Dict[str, Any], args: argparse.Namespace) -> None:
    mode = getattr(args, "eval_mode", "llm")
    if mode == "none":
        result_item["em_score"] = 0
        result_item["llm_equal"] = 0
        result_item["llm_eval_response"] = "Evaluation disabled by --eval_mode=none."
        return

    predicted_answer = str(result_item.get("predicted_answer", "") or "").strip()
    ground_truth = str(result_item.get("answer", "") or "").strip()
    question = str(
        result_item.get("question")
        or result_item.get("task_prompt")
        or ""
    )

    if not predicted_answer:
        result_item["em_score"] = 0
        result_item["llm_equal"] = 0
        result_item["llm_eval_response"] = (
            "Predicted answer is empty, skipping evaluator."
        )
        return

    em_score = int(_normalize_eval_text(predicted_answer) == _normalize_eval_text(ground_truth))
    result_item["em_score"] = em_score

    if em_score == 1:
        result_item["llm_equal"] = 1
        result_item["llm_eval_response"] = "EM is 1, skipping LLM evaluation."
        return

    if mode == "em":
        result_item["llm_equal"] = 0
        result_item["llm_eval_response"] = "EM-only evaluation mode."
        return

    llm_equal, llm_eval_response = _call_llm_equivalence_judge(
        question=question,
        predicted_answer=predicted_answer,
        ground_truth=ground_truth,
        args=args,
    )
    result_item["llm_equal"] = 1 if llm_equal else 0
    result_item["llm_eval_response"] = llm_eval_response


def _verify_final_answer_candidate(
    *,
    question: str,
    raw_answer: str,
    normalized_answer: str,
    evidence_summary: str,
    args: argparse.Namespace,
) -> VerifierDecision:
    candidate_answer = normalized_answer or normalize_final_answer(
        raw_answer,
        question=question,
    )
    if is_empty_answer(candidate_answer):
        return VerifierDecision(
            can_emit=False,
            normalized_answer="",
            confidence=0.0,
            invalid_reason="empty_answer",
            repair_action="reject",
        )
    if is_malformed_answer_fragment(raw_answer) or is_malformed_answer_fragment(
        candidate_answer
    ):
        return VerifierDecision(
            can_emit=False,
            normalized_answer=candidate_answer,
            confidence=0.0,
            invalid_reason="malformed_answer_fragment",
            repair_action="reject",
        )
    if is_process_text(raw_answer) or is_process_text(candidate_answer):
        return VerifierDecision(
            can_emit=False,
            normalized_answer=candidate_answer,
            confidence=0.1,
            invalid_reason="process_text_leakage",
            repair_action="gather_more_evidence",
        )
    if args.verifier_mode == "llm":
        try:
            eval_api_base_url, eval_api_key, eval_model_name = _resolve_eval_settings(args)
            return llm_verify_answer(
                question=question,
                normalized_answer=candidate_answer,
                evidence_summary=evidence_summary,
                api_base_url=eval_api_base_url,
                api_key=eval_api_key,
                model_name=eval_model_name,
                timeout=args.eval_timeout,
            )
        except Exception as exc:
            logger.warning("LLM verifier failed; rejecting candidate: {}", exc)
            return VerifierDecision(
                can_emit=False,
                normalized_answer=candidate_answer,
                confidence=0.0,
                invalid_reason="llm_verifier_error",
                missing_evidence=[str(exc)],
                repair_action="gather_more_evidence",
            )

    decision = rule_based_verify(
        question=question,
        raw_answer=raw_answer,
        normalized_answer=candidate_answer,
        evidence_summary=evidence_summary,
    )
    if decision.repair_action == "reformat" and args.max_verify_rounds > 0:
        reformatted = normalize_final_answer(
            decision.normalized_answer,
            question=question,
        )
        repaired = rule_based_verify(
            question=question,
            raw_answer=reformatted,
            normalized_answer=reformatted,
            evidence_summary=evidence_summary,
        )
        if repaired.can_emit:
            decision = repaired
    return decision


def _final_answer_from_verifier_decision(
    decision: VerifierDecision,
) -> Tuple[str, bool, bool, str]:
    """Convert verifier output into emitted answer and rollout validity flags."""

    candidate_answer = str(decision.normalized_answer or "").strip()
    hard_reject_reasons = {
        "empty_answer",
        "empty_json_answer",
        "malformed_answer_fragment",
        "process_text_leakage",
        "non_answer",
    }
    hard_reject = (
        not candidate_answer
        or decision.invalid_reason in hard_reject_reasons
        or is_empty_answer(candidate_answer)
        or is_malformed_answer_fragment(candidate_answer)
        or is_process_text(candidate_answer)
    )
    final_answer = (
        candidate_answer
        if decision.can_emit or not hard_reject
        else ""
    )
    final_valid = bool(final_answer)
    final_answer_validated = bool(decision.can_emit and final_answer)
    invalid_reason = (
        ""
        if decision.can_emit or decision.invalid_reason == "llm_verifier_unparseable"
        else decision.invalid_reason
    )
    return final_answer, final_valid, final_answer_validated, invalid_reason


def _final_answer_from_llm_only(
    *,
    raw_answer: str,
    question: str,
) -> Tuple[str, bool, bool, str, Dict[str, Any]]:
    """Emit the normalized answerer output without verifier/legacy rejection."""

    final_answer = str(
        normalize_final_answer(raw_answer, question=question) or ""
    ).strip()
    final_valid = bool(final_answer)
    invalid_reason = "" if final_valid else "empty_answer"
    decision = {
        "mode": "llm_only",
        "can_emit": final_valid,
        "normalized_answer": final_answer,
        "confidence": 1.0 if final_valid else 0.0,
        "invalid_reason": invalid_reason,
        "missing_evidence": [],
        "repair_action": "none" if final_valid else "reject",
        "answer_verifier_enabled": False,
    }
    return final_answer, final_valid, False, invalid_reason, decision


def _evaluate_existing_results(args: argparse.Namespace) -> List[Dict[str, Any]]:
    output_dir = _resolve_output_dir(args.output_path)
    results = _load_rollout_result_items(output_dir)
    for result_item in results:
        _evaluate_result_item(result_item, args)
        _save_result_item(result_item, output_dir)
    run_metadata = {
        "input_file": str(args.input_file),
        "data_root": str(args.data_root),
        "model_name": args.model_name,
        "api_base_url": args.api_base_url,
        "eval_mode": args.eval_mode,
        "eval_model_name": args.eval_model_name or args.model_name,
        "idx": args.idx or "",
        "max_replanning_tries": args.max_replanning_tries,
        "skill_ablation_tag": getattr(args, "skill_ablation_tag", "default"),
        "output_path": str(output_dir),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "sample_ids": [str(item.get("sample_id", "")) for item in results],
        "budget_router_enabled": bool(getattr(args, "enable_budget_router", False)),
        "answer_verifier_enabled": False,
        "answer_output_mode": "llm_only",
        "verifier_mode": getattr(args, "verifier_mode", "off"),
        "tool_cache_enabled": bool(getattr(args, "enable_tool_cache", False)),
    }
    _save_summary(results, output_dir, run_metadata)
    logger.success(
        "Re-evaluated {} existing OmniGAIA result files in {}.",
        len(results),
        output_dir,
    )
    return results


def validate_output_path(output_path: str) -> Path:
    output_dir = Path(output_path).expanduser().resolve()
    if output_dir.suffix.lower() == ".json":
        raise ValueError(
            f"--output_path must be a directory, not a JSON file: {output_path}. "
            "Use something like results/omnigaia/dev12_baseline instead."
        )
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"--output_path exists and is not a directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _resolve_output_dir(raw_output_path: str) -> Path:
    return validate_output_path(raw_output_path)


def _make_json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: _make_json_safe(val) for key, val in value.items()}
    if isinstance(value, list):
        return [_make_json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        return _make_json_safe(value.model_dump())
    return value


def _flatten_messages(trajectory: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []

    for attempt in trajectory:
        planner_history = attempt.get("planner_history", [])
        coordinator_history = attempt.get("coordinator_history", [])
        if isinstance(planner_history, list):
            messages.extend(_make_json_safe(planner_history))
        if isinstance(coordinator_history, list):
            messages.extend(_make_json_safe(coordinator_history))

        for subtask in attempt.get("subtasks_history", []):
            subtask_history = subtask.get("trajectory", [])
            if isinstance(subtask_history, list):
                messages.extend(_make_json_safe(subtask_history))

    return messages


def _count_tool_calls(messages: List[Dict[str, Any]]) -> int:
    tool_calls_from_messages = 0
    tool_role_messages = 0

    for message in messages:
        if not isinstance(message, dict):
            continue

        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            tool_calls_from_messages += len(tool_calls)

        if message.get("role") == "tool":
            tool_role_messages += 1

    if tool_calls_from_messages > 0:
        return tool_calls_from_messages
    return tool_role_messages


def _count_worker_calls(trajectory: List[Dict[str, Any]]) -> Dict[str, int]:
    worker_calls: Counter[str] = Counter()
    for attempt in trajectory:
        if not isinstance(attempt, dict):
            continue
        planner_history = attempt.get("planner_history", [])
        coordinator_history = attempt.get("coordinator_history", [])
        if isinstance(planner_history, list):
            worker_calls["planner"] += _count_tool_calls(_make_json_safe(planner_history))
        if isinstance(coordinator_history, list):
            worker_calls["coordinator"] += _count_tool_calls(
                _make_json_safe(coordinator_history)
            )
        for subtask in attempt.get("subtasks_history", []):
            if not isinstance(subtask, dict):
                continue
            worker_name = str(subtask.get("assignee") or "unknown")
            history = subtask.get("trajectory", [])
            if isinstance(history, list):
                worker_calls[worker_name] += _count_tool_calls(_make_json_safe(history))
    return dict(worker_calls)


def _evidence_summary_text(
    bmeg_summary: Dict[str, Any],
    evidence_memory_summary: str = "",
) -> str:
    if evidence_memory_summary.strip():
        return evidence_memory_summary.strip()
    graph = bmeg_summary.get("evidence_graph", {})
    lines: List[str] = []
    if isinstance(graph, dict):
        for node in graph.get("nodes", []) or []:
            if not isinstance(node, dict):
                continue
            facts = node.get("facts") or []
            refs = node.get("evidence_refs") or []
            # Collect ALL facts from all nodes
            if facts:
                for fact in facts[:6]:
                    ref = f" ({refs[0]})" if refs else ""
                    lines.append(f"- {fact}{ref}")
            # Also include evidence_refs which contain actual values
            # (e.g., dates from web search)
            if refs:
                for ref in refs[:6]:
                    lines.append(f"- {ref}")
    return "\n".join(lines)


def _initialize_result_item(sample, data_root: str, task_prompt: str, task_additional_info: str) -> Dict[str, Any]:
    item = _build_result_item(sample, data_root)
    item["task_prompt"] = task_prompt
    item["task_additional_info"] = task_additional_info
    item["predicted_answer"] = ""
    item["raw_predicted_answer"] = ""
    item["raw_prediction"] = ""
    item["normalized_prediction"] = ""
    item["final_prediction"] = ""
    item["tool_call_num"] = 0
    item["tool_calls_total"] = 0
    item["search_budget_used"] = {}
    item["evidence_graph_summary"] = {}
    item["evidence_nodes_count"] = 0
    item["evidence_memory_summary"] = ""
    item["final_answer_validated"] = False
    item["valid_run"] = False
    item["invalid_reason"] = ""
    item["verifier_decision"] = {}
    item["runtime_budget"] = {}
    item["worker_calls"] = {}
    item["tool_cache_hits"] = 0
    item["tool_cache_misses"] = 0
    item["trace_file"] = ""
    item["result_detail_mode"] = ""
    item["em_score"] = 0
    item["llm_equal"] = 0
    item["llm_eval_response"] = "Pending evaluator run."
    item["error"] = None
    item["run_status"] = "pending"
    item["progress_status"] = "Pending runner start."
    item["started_at"] = ""
    item["last_updated_at"] = ""
    return item




def _build_task(sample):
    from camel.tasks import Task

    return Task(
        id=str(sample.sample_id),
        content=sample.question,
        additional_info=_build_additional_info(sample),
    )


def _clear_tmp_dir() -> None:
    tmp_dir = CURRENT_DIR / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)


def _prewarm_tiktoken_cache() -> None:
    try:
        from camel.utils.token_counting import get_model_encoding

        for model in ("qwen3-omni-flash", "gpt-4o-mini"):
            get_model_encoding(model)
        logger.info("Prewarmed tiktoken cache (cl100k_base + o200k_base).")
    except Exception as exc:
        logger.warning(f"Failed to prewarm tiktoken cache: {exc}")


def _ensure_local_no_proxy(api_base_url: Optional[str]) -> None:
    if not api_base_url:
        return
    lowered = api_base_url.lower()
    if not any(host in lowered for host in LOCAL_NO_PROXY_HOSTS):
        return

    for env_name in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(env_name, "")
        values = [item.strip() for item in current.split(",") if item.strip()]
        for host in LOCAL_NO_PROXY_HOSTS:
            if host not in values:
                values.append(host)
        os.environ[env_name] = ",".join(values)


def _ensure_web_tool_proxy_env() -> None:
    if os.environ.get("OWL_PROXY"):
        base_proxy = os.environ["OWL_PROXY"]
        os.environ.setdefault("OWL_HTTP_PROXY", base_proxy)
        os.environ.setdefault("OWL_HTTPS_PROXY", base_proxy)
        return

    http_proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    base_proxy = https_proxy or http_proxy
    if not base_proxy:
        return

    os.environ["OWL_PROXY"] = base_proxy
    os.environ.setdefault("OWL_HTTP_PROXY", http_proxy or base_proxy)
    os.environ.setdefault("OWL_HTTPS_PROXY", https_proxy or base_proxy)


def _env_flag_enabled(name: str, *, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", ""}


def _probe_http_endpoint(
    label: str,
    url: str,
    *,
    timeout: float,
    params: Optional[Dict[str, str]] = None,
) -> None:
    last_error: Optional[Exception] = None
    for attempt in range(1, 3):
        try:
            response = requests.get(
                url,
                params=params,
                timeout=timeout,
                headers={
                    "User-Agent": "owl-web-preflight/1.0",
                    "Accept-Language": "en-US,en;q=0.9",
                },
            )
            response.raise_for_status()
            logger.info(
                "Web preflight OK: label={} url={} status={} bytes={}",
                label,
                response.url,
                response.status_code,
                len(response.content or b""),
            )
            return
        except Exception as exc:
            last_error = exc
            if attempt == 2:
                break
            logger.warning(
                "Web preflight attempt {}/2 failed for {} ({}): {}. Retrying once.",
                attempt,
                label,
                url,
                exc,
            )
            time.sleep(1.5 * attempt)

    raise RuntimeError(
        f"Web preflight failed for {label} at {url}. "
        "Check HTTP_PROXY/HTTPS_PROXY/OWL_PROXY or pass --skip_web_preflight "
        "only if this run intentionally has no external web requirement."
    ) from last_error


def _probe_playwright_runtime(timeout: float) -> None:
    try:
        from playwright.sync_api import sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page()
                page.goto(
                    "https://example.com",
                    wait_until="domcontentloaded",
                    timeout=int(timeout * 1000),
                )
                logger.info(
                    "Playwright web preflight OK: url={} title={!r}",
                    page.url,
                    page.title(),
                )
            finally:
                browser.close()
    except Exception as exc:
        raise RuntimeError(
            "Playwright web preflight failed. The browser cannot reach external "
            "web pages with the current proxy environment."
        ) from exc


def _probe_web_runtime(timeout: float) -> None:
    probe_timeout = max(3.0, min(float(timeout), 20.0))
    _probe_http_endpoint(
        "basic_http",
        "https://example.com",
        timeout=probe_timeout,
    )
    _probe_http_endpoint(
        "duckduckgo_html_search",
        "https://html.duckduckgo.com/html/",
        params={"q": "OpenAI official site"},
        timeout=probe_timeout,
    )
    if _env_flag_enabled("OWL_ENABLE_BROWSER_TOOLKIT", default=False):
        _probe_playwright_runtime(probe_timeout)


def _resolve_available_model_name(
    requested_model: str,
    models: Sequence[str],
    api_base_url: str,
    *,
    provider_name: Optional[str] = None,
) -> str:
    from camel.utils.qwen_runtime import is_local_api_base_url

    lower_model_map = {model.lower(): model for model in models}
    if requested_model in models:
        return requested_model
    if requested_model.lower() in lower_model_map:
        return lower_model_map[requested_model.lower()]
    if is_local_api_base_url(api_base_url) and len(models) == 1:
        resolved_model_name = models[0]
        logger.warning(
            "Requested model '{}' is not served by local runtime{}; locking to '{}'.",
            requested_model,
            f" ({provider_name})" if provider_name else "",
            resolved_model_name,
        )
        return resolved_model_name
    raise RuntimeError(
        f"Requested model '{requested_model}' is not available at {api_base_url}. "
        f"Available models: {list(models)}"
    )


def _probe_provider_runtime(
    provider_name: str,
    *,
    api_base_url: str,
    api_key: str,
    requested_model: str,
    timeout: float,
) -> str:
    from openai import OpenAI

    from camel.utils.qwen_runtime import create_openai_http_client

    _ensure_local_no_proxy(api_base_url)
    probe_prompt = "Return exactly the word ok, with no explanation."
    last_error: Optional[Exception] = None
    for attempt in range(1, 3):
        try:
            with create_openai_http_client(timeout=timeout) as http_client:
                client = OpenAI(
                    api_key=api_key,
                    base_url=api_base_url,
                    timeout=timeout,
                    max_retries=0,
                    http_client=http_client,
                )
                models = [model.id for model in client.models.list().data]
                if not models:
                    raise RuntimeError(
                        f"Provider {provider_name} returned no models from models.list()."
                    )
                resolved_model_name = _resolve_available_model_name(
                    requested_model,
                    models,
                    api_base_url,
                    provider_name=provider_name,
                )
                response = client.chat.completions.create(
                    model=resolved_model_name,
                    messages=[{"role": "user", "content": probe_prompt}],
                    temperature=0,
                    max_tokens=128,
                )
                content = ""
                if response.choices:
                    content = (response.choices[0].message.content or "").strip()
                if not content:
                    raise RuntimeError(
                        f"Provider {provider_name} returned empty content for minimal chat probe."
                    )
                logger.info(
                    "Provider preflight OK: provider={} model={} api_base_url={} content={!r}",
                    provider_name,
                    resolved_model_name,
                    api_base_url,
                    content,
                )
                return resolved_model_name
        except Exception as exc:
            last_error = exc
            if attempt == 2:
                break
            logger.warning(
                "Provider preflight attempt {}/2 failed for {} ({}): {}. Retrying once.",
                attempt,
                provider_name,
                api_base_url,
                exc,
            )
            time.sleep(2 * attempt)

    raise RuntimeError(
        f"Provider preflight failed for {provider_name} at {api_base_url}."
    ) from last_error


def _health_check_and_lock_runtime(args: argparse.Namespace) -> None:
    from camel.utils.qwen_runtime import build_local_api_base_url, is_local_api_base_url

    model_api_config: Optional[ModelApiConfig] = getattr(
        args, "model_api_config", None
    )
    timeout = max(float(args.health_check_timeout), 1.0)
    _ensure_web_tool_proxy_env()
    logger.info(
        "Network proxy env: HTTP_PROXY={} HTTPS_PROXY={} NO_PROXY={} OWL_PROXY={}",
        os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy") or "<unset>",
        os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "<unset>",
        os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "<unset>",
        os.environ.get("OWL_PROXY") or "<unset>",
    )
    if getattr(args, "skip_web_preflight", False):
        logger.warning("Skipping web/proxy preflight because --skip_web_preflight was set.")
    else:
        _probe_web_runtime(timeout)

    if model_api_config is not None:
        resolved_models: Dict[str, str] = {}
        for provider in model_api_config.runtime_provider_configs():
            provider_timeout = max(
                timeout,
                min(provider.timeout or timeout, 90.0),
            )
            logger.info(
                "Provider preflight starting: provider={} model={} api_base_url={} timeout={}",
                provider.name,
                provider.model,
                provider.api_base_url,
                provider_timeout,
            )
            resolved_models[provider.name] = _probe_provider_runtime(
                provider.name,
                api_base_url=provider.api_base_url,
                api_key=provider.api_key,
                requested_model=provider.model,
                timeout=provider_timeout,
            )

        default_provider = model_api_config.default_provider_config()
        args.api_base_url = default_provider.api_base_url
        args.api_key = default_provider.api_key
        args.model_name = resolved_models.get(
            default_provider.name, default_provider.model
        )

        eval_provider = model_api_config.provider_for_eval()
        args.eval_api_base_url = eval_provider.api_base_url
        args.eval_api_key = eval_provider.api_key
        args.eval_model_name = resolved_models.get(
            eval_provider.name, eval_provider.model
        )

        media_provider = model_api_config.media_provider_config()
        os.environ["OWL_QWEN_MODEL_NAME"] = resolved_models.get(
            media_provider.name,
            media_provider.model,
        )
        os.environ["OWL_QWEN_API_BASE_URL"] = media_provider.api_base_url
        os.environ["OWL_QWEN_API_KEY"] = media_provider.api_key
        if media_provider.timeout is not None:
            os.environ["OWL_QWEN_TIMEOUT"] = str(media_provider.timeout)

        logger.info(
            "Using runtime model={} api_base_url={} model_max_tokens={} model_timeout={}",
            args.model_name,
            args.api_base_url,
            args.model_max_tokens,
            args.model_timeout,
        )
        return

    api_base_url = args.api_base_url or build_local_api_base_url(args.port)
    _ensure_local_no_proxy(api_base_url)
    api_key = args.api_key or (
        DEFAULT_LOCAL_API_KEY if is_local_api_base_url(api_base_url) else None
    )
    if api_key is None:
        raise ValueError(
            "Missing API key. For local OpenAI-compatible vLLM, set --api_key EMPTY "
            "or export OWL_QWEN_API_KEY=EMPTY."
        )

    resolved_model_name = _probe_provider_runtime(
        "runtime",
        api_base_url=api_base_url,
        api_key=api_key,
        requested_model=args.model_name,
        timeout=max(timeout, 30.0),
    )

    args.api_base_url = api_base_url
    args.api_key = api_key
    args.model_name = resolved_model_name
    logger.info(
        "Using runtime model={} api_base_url={} model_max_tokens={} model_timeout={}",
        args.model_name,
        args.api_base_url,
        args.model_max_tokens,
        args.model_timeout,
    )


def _construct_workforce(
    model_name: str,
    port: int,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model_max_tokens: int = 4096,
    model_timeout: Optional[float] = 600.0,
    context_token_limit: int = DEFAULT_CONTEXT_TOKEN_LIMIT,
    skills_dir: Optional[str] = None,
    mcp_config_path: Optional[str] = None,
    enabled_skills: Optional[str] = None,
    disabled_skills: Optional[str] = None,
    skill_ablation_tag: str = "default",
    emit_skill_observability: bool = False,
    model_api_config: Optional[ModelApiConfig] = None,
):
    from run_gaia_workforce_vllm_planner import construct_workforce

    if _is_local_runtime(api_base_url):
        context_token_limit = min(context_token_limit, DEFAULT_CONTEXT_TOKEN_LIMIT)

    return construct_workforce(
        model_name=model_name,
        port=port,
        api_base_url=api_base_url,
        api_key=api_key,
        model_max_tokens=model_max_tokens,
        model_timeout=model_timeout,
        context_token_limit=context_token_limit,
        skills_dir=skills_dir,
        mcp_config_path=mcp_config_path,
        enabled_skills=(
            [item.strip() for item in enabled_skills.split(",") if item.strip()]
            if enabled_skills
            else None
        ),
        disabled_skills=(
            [item.strip() for item in disabled_skills.split(",") if item.strip()]
            if disabled_skills
            else None
        ),
        skill_ablation_tag=skill_ablation_tag,
        emit_skill_observability=emit_skill_observability,
        model_api_config=model_api_config,
    )


def _run_samples(args, samples) -> List[Dict[str, Any]]:
    output_dir = _resolve_output_dir(args.output_path)
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    run_metadata = {
        "input_file": str(args.input_file),
        "data_root": str(args.data_root),
        "model_name": args.model_name,
        "api_base_url": args.api_base_url,
        "eval_mode": args.eval_mode,
        "eval_model_name": args.eval_model_name or args.model_name,
        "eval_api_base_url": args.eval_api_base_url or args.api_base_url,
        "idx": args.idx or "",
        "max_replanning_tries": args.max_replanning_tries,
        "skill_ablation_tag": args.skill_ablation_tag,
        "output_path": str(output_dir),
        "started_at": started_at,
        "sample_ids": [str(sample.sample_id) for sample in samples],
        "api_config": (
            str(args.model_api_config.path)
            if getattr(args, "model_api_config", None) is not None
            else None
        ),
        "budget_router_enabled": bool(args.enable_budget_router),
        "answer_verifier_enabled": False,
        "answer_output_mode": "llm_only",
        "verifier_mode": args.verifier_mode,
        "tool_cache_enabled": bool(args.enable_tool_cache),
        "evidence_memory_enabled": bool(args.enable_evidence_memory),
        "result_detail_mode": args.result_detail_mode,
    }
    results: List[Dict[str, Any]] = []

    if args.dry_run:
        logger.info("Dry-run mode enabled. No workforce inference will be executed.")
        for sample in samples:
            runtime_budget = {}
            if args.enable_budget_router and args.budget_mode == "heuristic":
                runtime_budget = infer_runtime_budget(sample)
                runtime_budget["extra_evidence_tool_calls"] = (
                    args.extra_evidence_tool_calls
                )
            preview = _initialize_result_item(
                sample,
                args.data_root,
                task_prompt=sample.question,
                task_additional_info=_build_additional_info(sample),
            )
            preview["runtime_budget"] = runtime_budget
            preview["result_detail_mode"] = args.result_detail_mode
            preview["llm_eval_response"] = "Dry-run mode: evaluator has not been run."
            results.append(preview)
            _save_result_item(preview, output_dir)
            _save_summary(results, output_dir, run_metadata)
        _save_summary(results, output_dir, run_metadata)
        return results

    if args.clear_tmp:
        _clear_tmp_dir()

    workforce = _construct_workforce(
        args.model_name,
        args.port,
        api_base_url=args.api_base_url,
        api_key=args.api_key,
        model_max_tokens=args.model_max_tokens,
        model_timeout=args.model_timeout,
        context_token_limit=args.context_token_limit,
        skills_dir=args.skills_dir,
        mcp_config_path=args.mcp_config,
        enabled_skills=args.enabled_skills,
        disabled_skills=args.disabled_skills,
        skill_ablation_tag=args.skill_ablation_tag,
        emit_skill_observability=args.emit_skill_observability,
        model_api_config=getattr(args, "model_api_config", None),
    )
    if args.enable_tool_cache:
        workforce.shared_sample_memory.tool_cache_backend = ToolCache(
            root=args.tool_cache_dir,
            enabled=True,
            ttl_seconds=args.tool_cache_ttl_seconds,
        )

    for sample in samples:
        task_additional_info = _build_additional_info(sample)
        result_item = _initialize_result_item(
            sample,
            args.data_root,
            task_prompt=sample.question,
            task_additional_info=task_additional_info,
        )
        result_item["result_detail_mode"] = args.result_detail_mode
        result_item["skill_config"] = {
            "enabled_skills": args.enabled_skills or "",
            "disabled_skills": args.disabled_skills or "",
            "skill_ablation_tag": args.skill_ablation_tag,
            "emit_skill_observability": bool(args.emit_skill_observability),
        }
        runtime_budget: Dict[str, Any] = {}
        if args.enable_budget_router and args.budget_mode == "heuristic":
            runtime_budget = infer_runtime_budget(sample)
            runtime_budget["extra_evidence_tool_calls"] = args.extra_evidence_tool_calls
            apply_runtime_budget(runtime_budget)
        result_item["runtime_budget"] = runtime_budget
        runtime_options = {
            "enable_evidence_memory": bool(args.enable_evidence_memory),
            "evidence_topk": int(args.evidence_topk),
        }
        t_sample_start = time.time()
        heartbeat_stop: Optional[threading.Event] = None
        try:
            logger.info(f"Running OmniGAIA sample {sample.sample_id}: {sample.question}")
            sample_started_at = _utc_now_iso()
            _mark_result_running(
                result_item,
                started_at=sample_started_at,
                t_sample_start=t_sample_start,
                status_message="Sample started; workforce inference is running.",
            )
            _save_result_item(result_item, output_dir)
            _save_summary([*results, result_item], output_dir, run_metadata)
            heartbeat_stop = _start_result_heartbeat(
                result_item,
                output_dir,
                t_sample_start=t_sample_start,
                started_at=sample_started_at,
                workforce=workforce,
            )
            task = _build_task(sample)
            if workforce.is_running():
                workforce.stop()
            effective_max_replanning_tries = int(
                runtime_budget.get(
                    "max_replanning_tries",
                    args.max_replanning_tries,
                )
            )
            processed_task = workforce.process_task(
                task,
                max_replanning_tries=effective_max_replanning_tries,
                runtime_budget=runtime_budget,
                runtime_options=runtime_options,
            )
            if heartbeat_stop is not None:
                heartbeat_stop.set()
                heartbeat_stop = None
            raw_answer = workforce.get_workforce_final_answer(processed_task) or ""
            bmeg_summary = workforce.get_bmeg_summary()
            evidence_memory = workforce.shared_sample_memory.evidence_memory
            evidence_memory_summary = (
                evidence_memory.summarize(
                    query=sample.question,
                    topk=args.evidence_topk,
                )
                if args.enable_evidence_memory
                else ""
            )
            support_evidence_summary = _evidence_summary_text(
                bmeg_summary,
                evidence_memory_summary,
            )
            normalized_answer = normalize_final_answer(
                raw_answer,
                question=sample.question,
            )
            (
                final_answer,
                final_valid,
                final_answer_validated,
                invalid_reason,
                verifier_decision,
            ) = _final_answer_from_llm_only(
                raw_answer=raw_answer,
                question=sample.question,
            )
            trajectory = _make_json_safe(workforce.get_overall_task_solve_trajectory())
            messages = _flatten_messages(trajectory)
            worker_calls = _count_worker_calls(trajectory)
            cache_stats = workforce.shared_sample_memory.tool_cache_summary()

            result_item["raw_predicted_answer"] = raw_answer
            result_item["raw_prediction"] = raw_answer
            result_item["normalized_prediction"] = normalized_answer
            result_item["final_prediction"] = final_answer
            result_item["predicted_answer"] = final_answer
            result_item["final_answer_validated"] = final_answer_validated
            result_item["valid_run"] = final_valid
            result_item["invalid_reason"] = invalid_reason
            result_item["verifier_decision"] = verifier_decision
            result_item["search_budget_used"] = bmeg_summary.get("search_budget", {})
            result_item["evidence_graph_summary"] = bmeg_summary.get(
                "evidence_graph",
                {},
            )
            evidence_nodes = (
                evidence_memory.to_list() if args.enable_evidence_memory else []
            )
            result_item["evidence_nodes_count"] = len(evidence_nodes)
            result_item["evidence_memory_summary"] = evidence_memory_summary
            result_item["result_detail_mode"] = args.result_detail_mode
            if args.result_detail_mode == "full":
                result_item["evidence_nodes"] = evidence_nodes
                result_item["trajectory"] = trajectory
                result_item["messages"] = messages
                result_item["trace_file"] = ""
            else:
                result_item["trace_file"] = _save_trace_artifact(
                    result_item,
                    output_dir,
                    trajectory=trajectory,
                    messages=messages,
                    evidence_nodes=evidence_nodes,
                )
            result_item["tool_call_num"] = _count_tool_calls(messages)
            result_item["tool_calls_total"] = result_item["tool_call_num"]
            result_item["worker_calls"] = worker_calls
            result_item["tool_cache_hits"] = cache_stats.get("hits", 0)
            result_item["tool_cache_misses"] = cache_stats.get("misses", 0)
            result_item["latency_seconds"] = round(time.time() - t_sample_start, 2)
            _evaluate_result_item(result_item, args)
            result_item["run_status"] = "completed"
            result_item["progress_status"] = "Sample completed."
            result_item["last_updated_at"] = _utc_now_iso()
        except Exception as exc:
            if heartbeat_stop is not None:
                heartbeat_stop.set()
                heartbeat_stop = None
            logger.exception(f"Failed to process sample {sample.sample_id}")
            result_item["error"] = str(exc)
            result_item["latency_seconds"] = round(time.time() - t_sample_start, 2)
            result_item["llm_eval_response"] = f"Runner error before evaluator: {exc}"
            result_item["valid_run"] = False
            result_item["invalid_reason"] = "runner_error"
            result_item["run_status"] = "error"
            result_item["progress_status"] = "Sample failed."
            result_item["last_updated_at"] = _utc_now_iso()
        finally:
            if heartbeat_stop is not None:
                heartbeat_stop.set()

        results.append(result_item)
        _save_result_item(result_item, output_dir)
        _save_summary(results, output_dir, run_metadata)

    # Log summary metrics
    rollout_results = _load_rollout_result_items(output_dir)
    n = len(rollout_results)
    valid = sum(
        1 for r in rollout_results if r.get("error") is None and r.get("valid_run")
    )
    tc_total = sum(r.get("tool_call_num", 0) or 0 for r in rollout_results)
    latencies = sorted(
        r.get("latency_seconds", 0)
        for r in rollout_results
        if r.get("latency_seconds") is not None
    )
    median_lat = latencies[len(latencies) // 2] if latencies else 0
    valid_rate = valid / n if n else 0
    logger.success(
        f"Run complete: {n} samples, valid_run_rate={valid}/{n}={valid_rate:.0%}, "
        f"tool_calls={tc_total}, median_latency={median_lat:.1f}s"
    )

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run owl workforce on OmniGAIA data.")
    parser.add_argument(
        "--eval_set",
        type=str,
        default=None,
        choices=["smoke3", "dev12", "dev20", "omnigaia120"],
        help="Load task indices from a config file instead of --idx.",
    )
    parser.add_argument(
        "--input_file",
        type=str,
        default=DEFAULT_INPUT_FILE,
        help="Path to the OmniGAIA metadata JSON file.",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=DEFAULT_DATA_ROOT,
        help="Root directory containing OmniGAIA media folders.",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=str(CURRENT_DIR / "results" / "omnigaia" / "workforce_omnigaia"),
        help=(
            "Directory where rollout results are saved as <sample_id>.json plus "
            "summary.json."
        ),
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default=DEFAULT_LOCAL_MODEL_NAME,
        help="Qwen model name passed to the workforce builder.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8901,
        help="Local OpenAI-compatible server port when no api_base_url is given.",
    )
    parser.add_argument(
        "--api_base_url",
        type=str,
        default=DEFAULT_LOCAL_API_BASE_URL,
        help="Optional OpenAI-compatible base URL for the Qwen endpoint.",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=DEFAULT_LOCAL_API_KEY,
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
        default=DEFAULT_MODEL_MAX_TOKENS,
        help="Maximum completion tokens for each Qwen request.",
    )
    parser.add_argument(
        "--model_timeout",
        type=float,
        default=DEFAULT_MODEL_TIMEOUT,
        help="Timeout in seconds for each Qwen request.",
    )
    parser.add_argument(
        "--eval_mode",
        type=str,
        default="llm",
        choices=["none", "em", "llm"],
        help=(
            "Evaluation mode after each sample: none disables scoring, em runs "
            "normalized exact match only, llm adds OmniGAIA-style LLM equivalence."
        ),
    )
    parser.add_argument(
        "--eval_model_name",
        type=str,
        default=None,
        help="OpenAI-compatible model name for LLM equivalence. Defaults to --model_name.",
    )
    parser.add_argument(
        "--eval_api_base_url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL for LLM equivalence. Defaults to --api_base_url.",
    )
    parser.add_argument(
        "--eval_api_key",
        type=str,
        default=None,
        help="API key for LLM equivalence. Defaults to --api_key.",
    )
    parser.add_argument(
        "--eval_timeout",
        type=float,
        default=DEFAULT_EVAL_TIMEOUT,
        help="Timeout in seconds for each LLM equivalence request.",
    )
    parser.add_argument(
        "--eval_max_retries",
        type=int,
        default=DEFAULT_EVAL_MAX_RETRIES,
        help="Maximum retries for each LLM equivalence request.",
    )
    parser.add_argument(
        "--eval_max_tokens",
        type=int,
        default=DEFAULT_EVAL_MAX_TOKENS,
        help="Maximum completion tokens for each LLM equivalence request.",
    )
    parser.add_argument(
        "--health_check_timeout",
        type=float,
        default=30.0,
        help="Timeout in seconds for the preflight models.list() health check.",
    )
    parser.add_argument(
        "--skip_web_preflight",
        action="store_true",
        help=(
            "Skip the external web/proxy preflight. Use only for offline or "
            "non-web runs; OmniGAIA web-search runs should keep this enabled."
        ),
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
        default=str(CURRENT_DIR / "skills"),
        help="Optional directory containing markdown skills to append to system prompts.",
    )
    parser.add_argument(
        "--enabled_skills",
        type=str,
        default=None,
        help="Optional comma-separated allowlist of skill targets to enable.",
    )
    parser.add_argument(
        "--disabled_skills",
        type=str,
        default=None,
        help="Optional comma-separated skill targets to disable.",
    )
    parser.add_argument(
        "--skill_ablation_tag",
        type=str,
        default="default",
        help="Free-form label recorded alongside the run for skill ablations.",
    )
    parser.add_argument(
        "--emit_skill_observability",
        action="store_true",
        help="Append active/disabled skill metadata to system prompts.",
    )
    parser.add_argument(
        "--mcp_config",
        type=str,
        default=None,
        help="Optional MCP toolkit config JSON for extra multimodal tools.",
    )
    parser.add_argument(
        "--level",
        type=str,
        default=None,
        help="Optional difficulty filter: Easy, Medium, or Hard.",
    )
    parser.add_argument(
        "--max_items",
        type=int,
        default=None,
        help="Optional cap on how many samples to run.",
    )
    parser.add_argument(
        "--idx",
        type=str,
        default=None,
        help="Comma-separated indices after filtering, for example: 0,1,2",
    )
    parser.add_argument(
        "--max_replanning_tries",
        type=int,
        default=3,
        help="Maximum whole-task replans for owl workforce after the initial attempt.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Only render prompts and resolved media paths without running inference.",
    )
    parser.add_argument(
        "--eval_existing_only",
        action="store_true",
        help="Re-score existing <sample_id>.json files under --output_path without running inference.",
    )
    parser.add_argument(
        "--allow_missing_media",
        action="store_true",
        help="Allow loading samples even if local media files are not present.",
    )
    parser.add_argument(
        "--clear_tmp",
        action="store_true",
        help="Delete owl's local tmp cache directory before inference starts.",
    )
    parser.add_argument("--enable_answer_verifier", action="store_true")
    parser.add_argument(
        "--verifier_mode",
        type=str,
        default="llm",
        choices=["rule", "llm", "off"],
    )
    parser.add_argument("--max_verify_rounds", type=int, default=1)
    parser.add_argument("--extra_evidence_tool_calls", type=int, default=2)
    parser.add_argument("--enable_budget_router", action="store_true")
    parser.add_argument(
        "--budget_mode",
        type=str,
        default="heuristic",
        choices=["heuristic", "off"],
    )
    parser.add_argument("--enable_tool_cache", action="store_true")
    parser.add_argument("--tool_cache_dir", type=str, default=".cache/owl")
    parser.add_argument("--tool_cache_ttl_seconds", type=int, default=86400)
    parser.add_argument("--enable_evidence_memory", action="store_true")
    parser.add_argument("--evidence_topk", type=int, default=8)
    parser.add_argument(
        "--result_detail_mode",
        type=str,
        default="compact",
        choices=["compact", "full"],
        help=(
            "compact keeps <sample_id>.json concise and writes trajectory/messages/"
            "evidence_nodes to traces/<sample_id>.trace.json; full preserves the "
            "legacy inline debug fields."
        ),
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.model_api_config = _load_api_config(args.api_config)
    _apply_api_config_defaults(args, args.model_api_config)

    # Resolve eval_set -> idx override
    if args.eval_set:
        if args.eval_set == "smoke3":
            eval_indices = [0, 1, 2]
        else:
            eval_cfg_path = CURRENT_DIR / "config_base" / f"{args.eval_set}.json"
            if not eval_cfg_path.exists():
                eval_cfg_path = CURRENT_DIR / "config" / f"{args.eval_set}.json"
            if not eval_cfg_path.exists():
                raise FileNotFoundError(f"Eval config not found: {eval_cfg_path}")
            with eval_cfg_path.open("r") as f:
                eval_cfg = json.load(f)
            eval_indices = eval_cfg["indices"]
        args.idx = ",".join(str(i) for i in eval_indices)
        logger.info(f"--eval_set {args.eval_set} resolved to idx={eval_indices}")

    try:
        _resolve_output_dir(args.output_path)
    except ValueError as exc:
        parser.error(str(exc))

    idx = _parse_idx(args.idx)
    _prewarm_tiktoken_cache()

    resolved_input_file, resolved_data_root = resolve_omnigaia_runtime_paths(
        args.input_file,
        args.data_root,
    )
    if resolved_input_file:
        args.input_file = resolved_input_file
    if resolved_data_root:
        args.data_root = resolved_data_root
    if not args.input_file:
        parser.error(
            "Cannot resolve OmniGAIA metadata file. Provide --input_file or set "
            "OMNIGAIA_INPUT_FILE."
        )
    if not args.data_root:
        parser.error(
            "Cannot resolve OmniGAIA data root. Provide --data_root or set "
            "OMNIGAIA_DATA_ROOT."
        )

    needs_runtime_health_check = not args.dry_run and not (
        args.eval_existing_only and args.eval_mode in {"none", "em"}
    )
    if needs_runtime_health_check:
        _health_check_and_lock_runtime(args)
    else:
        logger.info("Skipping runtime health check.")

    if args.eval_existing_only:
        _evaluate_existing_results(args)
        return

    samples = load_omnigaia_samples(
        input_file=args.input_file,
        data_root=args.data_root,
        level=args.level,
        max_items=args.max_items,
        idx=idx,
        require_media=not args.allow_missing_media,
    )

    logger.info(f"Loaded {len(samples)} OmniGAIA samples.")
    _run_samples(args, samples)


if __name__ == "__main__":
    main()
