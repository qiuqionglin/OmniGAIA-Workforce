"""Native Qwen Omni multimodal preflight for local media evidence."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from camel.utils.qwen_runtime import create_qwen_client, file_to_data_url


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
MEDIA_SUFFIXES = IMAGE_SUFFIXES | AUDIO_SUFFIXES | VIDEO_SUFFIXES
MEDIA_AGENT_TARGETS = {
    "image_visual_ocr_agent",
    "audio_agent",
    "video_agent",
}
DEFAULT_MAX_BYTES = 18 * 1024 * 1024
PATH_RE = re.compile(
    r"(?P<path>/(?:public|etc|home|tmp)/[^\s'\"<>),;\]]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class NativeMultimodalConfig:
    model_name: Optional[str] = None
    api_base_url: Optional[str] = None
    api_key: Optional[str] = None
    timeout: Optional[float] = None
    max_bytes: int = DEFAULT_MAX_BYTES


def native_multimodal_enabled() -> bool:
    return str(os.environ.get("OWL_NATIVE_MULTIMODAL_FIRST", "1")).strip() not in {
        "0",
        "false",
        "False",
        "no",
    }


def extract_local_media_paths(text: str, target: str = "") -> List[str]:
    wanted_suffixes = MEDIA_SUFFIXES
    if target == "image_visual_ocr_agent":
        wanted_suffixes = IMAGE_SUFFIXES
    elif target == "audio_agent":
        wanted_suffixes = AUDIO_SUFFIXES
    elif target == "video_agent":
        wanted_suffixes = VIDEO_SUFFIXES

    paths: List[str] = []
    for match in PATH_RE.finditer(str(text or "")):
        raw = match.group("path").rstrip(".,:;)`")
        path = Path(raw).expanduser()
        suffix = path.suffix.lower()
        if suffix not in wanted_suffixes:
            continue
        if not path.exists() or not path.is_file():
            continue
        resolved = str(path.resolve())
        if resolved not in paths:
            paths.append(resolved)
    return paths


def _media_content_item(path: str) -> Dict[str, Any]:
    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return {
            "type": "image_url",
            "image_url": {"url": file_to_data_url(path, "image/jpeg")},
        }
    if suffix in AUDIO_SUFFIXES:
        audio_format = suffix.lstrip(".") or "wav"
        return {
            "type": "input_audio",
            "input_audio": {
                "data": file_to_data_url(path, "audio/wav"),
                "format": audio_format,
            },
        }
    if suffix in VIDEO_SUFFIXES:
        return {
            "type": "video_url",
            "video_url": {"url": file_to_data_url(path, "video/mp4")},
        }
    raise ValueError(f"Unsupported native multimodal suffix: {path}")


def _build_prompt(task_text: str, target: str, paths: Iterable[str]) -> str:
    role_hint = {
        "image_visual_ocr_agent": "Inspect the image visually and perform OCR on visible text.",
        "audio_agent": "Transcribe and analyze spoken or audible content.",
        "video_agent": "Inspect the video directly, including visual text, scenes, timestamps, and spoken clues when possible.",
    }.get(target, "Analyze the local multimodal evidence directly.")
    path_lines = "\n".join(f"- {path}" for path in paths)
    return f"""You are the native multimodal preflight for OWL.
{role_hint}

Task:
{task_text}

Local media paths:
{path_lines}

Return only one JSON object with these fields:
- evidence_status: "final" if you extracted enough facts for this subtask, "partial" if you found reusable clues but key facts are missing, or "failed" if the media could not be analyzed.
- raw_observation: all observations (facts, OCR text, transcript snippets, timestamps, entity names, etc.) merged into one text block. Do not separate by type.
- missing_facts: facts still needed, otherwise [].
- can_finalize: true only if facts are sufficient for this subtask.
- failure_reason: short reason only when evidence_status is "failed".
Favor recall over brevity for local media extraction. Do not do web research. Do not guess missing facts."""


def _extract_json_payload(text: str) -> Dict[str, Any]:
    raw = str(text or "").strip()
    candidates = [raw]
    if "```" in raw:
        fenced = re.findall(r"```(?:json)?\s*(.*?)```", raw, flags=re.DOTALL | re.I)
        candidates.extend(item.strip() for item in fenced if item.strip())
    match = re.search(r"(\{.*\})", raw, flags=re.DOTALL)
    if match:
        candidates.append(match.group(1))
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
            if isinstance(payload, dict):
                return payload
        except Exception:
            continue
    return {
        "evidence_status": "partial" if raw else "failed",
        "raw_observation": raw if raw else "",
        "missing_facts": ["native multimodal response was not structured"] if not raw else [],
        "can_finalize": False,
        "failure_reason": "" if raw else "empty native multimodal response",
    }


def _normalize_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return [value]
    text = str(value).strip()
    return [text] if text else []


def normalize_native_result(
    payload: Dict[str, Any],
    *,
    target: str,
    paths: List[str],
) -> Dict[str, Any]:
    status = str(payload.get("evidence_status") or "").strip().lower()
    if status not in {"final", "partial", "failed"}:
        status = "final" if payload.get("can_finalize") else "partial"

    missing = _normalize_list(payload.get("missing_facts"))

    can_finalize = bool(payload.get("can_finalize"))
    if status == "final" and not can_finalize:
        can_finalize = True
    if status == "failed":
        can_finalize = False

    return {
        "evidence_status": status,
        "raw_observation": str(payload.get("raw_observation") or "").strip(),
        "missing_facts": missing,
        "can_finalize": bool(can_finalize and status == "final"),
        "failure_reason": str(payload.get("failure_reason") or "").strip(),
        "native_multimodal": True,
        "agent_target": target,
    }


def should_finalize_native_result(payload: Dict[str, Any]) -> bool:
    return (
        payload.get("evidence_status") == "final"
        and bool(payload.get("can_finalize"))
    )


def has_reusable_native_evidence(payload: Dict[str, Any]) -> bool:
    if should_finalize_native_result(payload):
        return True

    status = str(payload.get("evidence_status") or "").strip().lower()
    if status != "partial":
        return False

    return bool(payload.get("raw_observation"))


def analyze_local_media_for_task(
    task_text: str,
    *,
    target: str,
    config: NativeMultimodalConfig,
) -> Optional[Dict[str, Any]]:
    if not native_multimodal_enabled() or target not in MEDIA_AGENT_TARGETS:
        return None

    paths = extract_local_media_paths(task_text, target)
    if not paths:
        return None

    too_large = [
        path for path in paths if Path(path).stat().st_size > int(config.max_bytes)
    ]
    if too_large:
        return normalize_native_result(
            {
                "evidence_status": "partial",
                "facts": [],
                "missing_facts": [
                    "native multimodal skipped oversized local media; use MCP extraction fallback"
                ],
                "evidence_refs": paths,
                "confidence": "low",
                "can_finalize": False,
            },
            target=target,
            paths=paths,
        )

    prompt = _build_prompt(task_text, target, paths)
    content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]
    content.extend(_media_content_item(path) for path in paths)
    try:
        client = create_qwen_client(
            model_name=config.model_name,
            api_base_url=config.api_base_url,
            api_key=config.api_key,
            timeout=config.timeout,
        )
        response = client.chat.completions.create(
            model=config.model_name or os.environ.get("OWL_QWEN_MODEL_NAME") or "qwen3-omni-flash",
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=int(os.environ.get("OWL_NATIVE_MULTIMODAL_MAX_TOKENS", "6000")),
        )
        raw = response.choices[0].message.content or ""
        payload = _extract_json_payload(raw)
        return normalize_native_result(payload, target=target, paths=paths)
    except Exception as exc:
        return normalize_native_result(
            {
                "evidence_status": "failed",
                "facts": [],
                "missing_facts": ["native multimodal API call failed"],
                "evidence_refs": paths,
                "confidence": "low",
                "can_finalize": False,
                "failure_reason": f"native multimodal API call failed: {exc}",
            },
            target=target,
            paths=paths,
        )
