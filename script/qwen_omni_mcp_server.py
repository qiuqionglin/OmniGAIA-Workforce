#!/usr/bin/env python3
"""MCP wrapper for the configured Qwen-Omni multimodal endpoint."""

import json
import sys
from pathlib import Path
from typing import Annotated, Any, Dict, List

from mcp.server.fastmcp import FastMCP
from pydantic import Field


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camel.toolkits.audio_analysis_toolkit import AudioAnalysisToolkit
from camel.toolkits.video_analysis_toolkit import VideoAnalysisToolkit
from camel.utils.qwen_runtime import (
    create_qwen_client,
    file_to_data_url,
    resolve_qwen_runtime_config,
)


mcp = FastMCP("qwen-omni-local")
_AUDIO_TOOLKIT: AudioAnalysisToolkit | None = None
_VIDEO_TOOLKIT: VideoAnalysisToolkit | None = None

EVIDENCE_SYSTEM_PROMPT = (
    "Task: {question}\n\n"
    "Extract reusable evidence from the provided media. "
    "Return only one JSON object with these fields: "
    "evidence_status ('final' | 'partial' | 'failed'), "
    "raw_observation (all observed facts merged into one text block), "
    "missing_facts (facts still needed), "
    "can_finalize (true if facts are sufficient), "
    "failure_reason (short reason when evidence_status is 'failed'). "
    "Do not invent external facts. Partial evidence is useful."
)


def _json_payload(**payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _existing_path(raw_path: str) -> tuple[Path, List[str]]:
    path = Path(raw_path).expanduser().resolve()
    failures: List[str] = []
    if not path.exists() or not path.is_file():
        failures.append(f"file not found: {path}")
    return path, failures


def _qwen_client_and_model():
    runtime = resolve_qwen_runtime_config()
    return (
        create_qwen_client(
            model_name=runtime.model_name,
            api_base_url=runtime.api_base_url,
            api_key=runtime.api_key,
            timeout=runtime.timeout or 120,
            max_retries=0,
        ),
        runtime.model_name,
    )


def _audio_toolkit() -> AudioAnalysisToolkit:
    global _AUDIO_TOOLKIT
    if _AUDIO_TOOLKIT is None:
        _AUDIO_TOOLKIT = AudioAnalysisToolkit(cache_dir=str(PROJECT_ROOT / "tmp" / "audio"))
    return _AUDIO_TOOLKIT


def _video_toolkit() -> VideoAnalysisToolkit:
    global _VIDEO_TOOLKIT
    if _VIDEO_TOOLKIT is None:
        _VIDEO_TOOLKIT = VideoAnalysisToolkit(download_directory=str(PROJECT_ROOT / "tmp" / "video"))
    return _VIDEO_TOOLKIT


def _read_audio_bytes(audio_path: str) -> bytes:
    import time
    for attempt in range(3):
        try:
            with open(audio_path, "rb") as f:
                return f.read()
        except Exception as e:
            if attempt == 2:
                raise ValueError(f"Failed to read audio after 3 attempts: {e}")
            time.sleep(0.5 * (attempt + 1))


def _get_audio_format(audio_path: str) -> str:
    path_without_fragment = audio_path.rsplit("#", 1)[0]
    suffix = path_without_fragment.rsplit(".", 1)[-1].lower() if "." in path_without_fragment else "wav"
    if suffix == "m4a":
        return "mp4"
    return suffix


def bytes_to_data_url(data: bytes, mime_type: str) -> str:
    import base64
    encoded = base64.b64encode(data).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


@mcp.tool(
    description=(
        "Highest-priority Qwen-Omni native image evidence tool. "
        "Inspect a local image/screenshot/frame and return OCR, visual facts, "
        "evidence refs, confidence, failures, and can_finalize."
    ),
)
def qwen_omni_image_evidence(
    image_path: Annotated[str, Field(description="Absolute local image path.")],
    question: Annotated[str, Field(description="Visual question or extraction task.")],
) -> str:
    path, failures = _existing_path(image_path)
    if failures:
        return _json_payload(
            modality="image",
            raw_observation="",
            missing_facts=["image file not found or not accessible"],
            evidence_status="failed",
            can_finalize=False,
            failure_reason="; ".join(failures),
        )

    try:
        client, model = _qwen_client_and_model()
        system_prompt = EVIDENCE_SYSTEM_PROMPT.format(question=question)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract evidence from this image."},
                        {
                            "type": "image_url",
                            "image_url": {"url": file_to_data_url(str(path), "image/jpeg")},
                        },
                    ],
                },
            ],
            temperature=0,
            max_tokens=1200,
        )
        raw_observation = (response.choices[0].message.content or "").strip()
    except Exception as exc:
        raw_observation = ""
        failures.append(f"qwen_omni_image failed: {type(exc).__name__}: {exc}")

    return _json_payload(
        modality="image",
        raw_observation=raw_observation,
        missing_facts=[],
        evidence_status="final" if raw_observation else "failed",
        can_finalize=bool(raw_observation),
        failure_reason="; ".join(failures) if failures else "",
    )


@mcp.tool(
    description=(
        "Highest-priority Qwen-Omni native audio evidence tool. "
        "Transcribe/analyze a local audio file or time-fragmented clip path."
    ),
)
def qwen_omni_audio_evidence(
    audio_path: Annotated[str, Field(description="Absolute local audio path, optionally with #t=start,end.")],
    question: Annotated[str, Field(description="Audio question or transcription task.")],
) -> str:
    path_without_fragment = str(audio_path).split("#", 1)[0]
    path, failures = _existing_path(path_without_fragment)
    if failures:
        return _json_payload(
            modality="audio",
            raw_observation="",
            missing_facts=["audio file not found or not accessible"],
            evidence_status="failed",
            can_finalize=False,
            failure_reason="; ".join(failures),
        )

    try:
        client, model = _qwen_client_and_model()
        audio_bytes = _read_audio_bytes(audio_path)
        audio_format = _get_audio_format(audio_path)
        audio_data_url = bytes_to_data_url(audio_bytes, f"audio/{audio_format}")
        system_prompt = EVIDENCE_SYSTEM_PROMPT.format(question=question)
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract evidence from this audio."},
                        {"type": "audio_url", "audio_url": {"url": audio_data_url}},
                    ],
                },
            ],
            temperature=0,
            max_tokens=1200,
        )
        raw_observation = (response.choices[0].message.content or "").strip()
    except Exception as exc:
        raw_observation = ""
        failures.append(f"qwen_omni_audio failed: {type(exc).__name__}: {exc}")

    return _json_payload(
        modality="audio",
        raw_observation=raw_observation,
        missing_facts=[],
        evidence_status="final" if raw_observation else "failed",
        can_finalize=bool(raw_observation),
        failure_reason="; ".join(failures) if failures else "",
    )


@mcp.tool(
    description=(
        "Highest-priority Qwen-Omni native video evidence tool. "
        "Analyze the whole local video directly with Qwen's native multimodal "
        "video input for visual text, events, timestamps, and spoken clues. "
        "This tool does not run transcript, frame, or screenshot fallbacks."
    ),
)
def qwen_omni_video_evidence(
    video_path: Annotated[str, Field(description="Absolute local video path.")],
    question: Annotated[str, Field(description="Video question or evidence extraction task.")],
) -> str:
    path, path_failures = _existing_path(video_path)
    if path_failures:
        return _json_payload(
            modality="video",
            raw_observation="",
            missing_facts=["video file not found or not accessible"],
            evidence_status="failed",
            can_finalize=False,
            failure_reason="; ".join(path_failures),
        )

    try:
        system_prompt = EVIDENCE_SYSTEM_PROMPT.format(question=question)
        payload = _video_toolkit().collect_native_video_evidence(
            str(path), question, system_prompt=system_prompt
        )
    except Exception as exc:
        payload = {
            "modality": "video",
            "raw_observation": "",
            "missing_facts": [],
            "evidence_status": "failed",
            "can_finalize": False,
            "failure_reason": f"qwen_omni_video failed: {type(exc).__name__}: {exc}",
        }

    # Merge failures from both sources
    all_failures = list(path_failures)
    existing_missing = payload.get("missing_facts") or []
    if isinstance(existing_missing, list):
        all_failures.extend(existing_missing)
    else:
        all_failures.append(str(existing_missing))

    return _json_payload(
        modality=payload.get("modality", "video"),
        raw_observation=payload.get("raw_observation") or "",
        missing_facts=all_failures,
        evidence_status=payload.get("evidence_status") or "partial",
        can_finalize=bool(payload.get("can_finalize")),
        failure_reason=payload.get("failure_reason") or "",
    )


if __name__ == "__main__":
    mcp.run()
