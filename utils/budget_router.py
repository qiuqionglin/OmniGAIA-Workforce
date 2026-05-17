"""Heuristic runtime budget routing for OmniGAIA inference.

The router intentionally ignores benchmark difficulty labels when sizing a
run. Those labels are useful for selecting an eval split, but the agent should
budget from the actual task evidence it sees.
"""

from __future__ import annotations

import os
import re
from typing import Any


DEFAULT_SKILLS = [
    "planner",
    "coordinator",
    "answerer",
    "web_agent",
    "document_table_agent",
    "reasoning_coding_agent",
]


def _get_modalities(sample: Any) -> set[str]:
    modalities: set[str] = set()
    omni_inputs = getattr(sample, "omni_modal_input", None) or []
    for item in omni_inputs:
        text = str(item).lower()
        if any(token in text for token in (".png", ".jpg", ".jpeg", "image")):
            modalities.add("image")
        if any(token in text for token in (".mp3", ".wav", ".flac", "audio")):
            modalities.add("audio")
        if any(token in text for token in (".mp4", ".mov", ".avi", "video")):
            modalities.add("video")
        if any(
            token in text
            for token in (".pdf", ".docx", ".xlsx", ".csv", "document", "table")
        ):
            modalities.add("document")
    return modalities


def _get_task_text(sample: Any) -> str:
    fields = (
        getattr(sample, "question", ""),
        getattr(sample, "task", ""),
        getattr(sample, "prompt", ""),
    )
    return " ".join(str(field or "") for field in fields).strip()


def infer_task_difficulty(sample: Any) -> str:
    """Infer task difficulty from task text and evidence shape.

    This is deliberately metadata-free: do not read ``sample.level`` here.
    """

    text = _get_task_text(sample)
    lowered = text.lower()
    modalities = _get_modalities(sample)
    words = re.findall(r"[A-Za-z0-9一-鿿]+", text)
    score = 0

    if modalities:
        score += 1
    if len(modalities) >= 2:
        score += 2
    if "video" in modalities:
        score += 1
    if "document" in modalities:
        score += 1

    verification_markers = (
        "according to",
        "official",
        "verify",
        "confirm",
        "published",
        "source",
        "cite",
        "evidence",
        "search",
        "验证",
        "官方",
        "来源",
        "确认",
    )
    reasoning_markers = (
        "calculate",
        "difference",
        "between",
        "compare",
        "timeline",
        "first",
        "earliest",
        "latest",
        "sample size",
        "methodology",
        "coordinates",
        "distance",
        "how many",
        "多少",
        "计算",
        "比较",
        "最早",
        "最新",
        "坐标",
        "距离",
    )
    if any(marker in lowered for marker in verification_markers):
        score += 1
    if any(marker in lowered for marker in reasoning_markers):
        score += 1
    if sum(1 for marker in reasoning_markers if marker in lowered) >= 2:
        score += 1

    if len(words) > 35:
        score += 1
    if len(words) > 70:
        score += 1
    if len(re.findall(r"\b\d{3,4}\b|%", text)) >= 2:
        score += 1

    if score >= 5:
        return "hard"
    if score >= 3:
        return "medium"
    return "easy"


def infer_runtime_budget(sample: Any) -> dict[str, Any]:
    inferred_difficulty = infer_task_difficulty(sample)
    modalities = _get_modalities(sample)

    budget: dict[str, Any] = {
        "web_tool_calls": 4,
        "web_timeout": 120,
        "max_replanning_tries": 3,
        "enabled_skills": list(DEFAULT_SKILLS),
        "extra_evidence_tool_calls": 2,
        "modalities": sorted(modalities),
        "inferred_difficulty": inferred_difficulty,
        "difficulty_source": "agent_heuristic",
    }

    if "image" in modalities:
        budget["enabled_skills"].append("image_visual_ocr_agent")
    if "audio" in modalities:
        budget["enabled_skills"].append("audio_agent")
    if "video" in modalities:
        budget["enabled_skills"].append("video_agent")
        # Video tasks often produce frames (inspected by image agent) and
        # audio tracks (inspected by audio agent). Enable both for video.
        if "image_visual_ocr_agent" not in budget["enabled_skills"]:
            budget["enabled_skills"].append("image_visual_ocr_agent")
        if "audio_agent" not in budget["enabled_skills"]:
            budget["enabled_skills"].append("audio_agent")
    if "document" in modalities:
        budget["enabled_skills"].append("document_table_agent")

    if inferred_difficulty == "medium" or len(modalities) >= 2:
        budget["web_tool_calls"] = 6
        budget["web_timeout"] = 150

    if inferred_difficulty == "hard":
        budget["web_tool_calls"] = 8
        budget["web_timeout"] = 180
        budget["max_replanning_tries"] = 3

    budget["enabled_skills"] = sorted(set(budget["enabled_skills"]))
    return budget


def apply_runtime_budget(budget: dict[str, Any]) -> None:
    os.environ["OWL_WEB_RESEARCH_MAX_TOOL_CALLS"] = str(budget["web_tool_calls"])
    os.environ["OWL_WEB_RESEARCH_SUBTASK_TIMEOUT"] = str(budget["web_timeout"])
    os.environ["OWL_WEB_SEARCH_BUDGET"] = str(budget["web_tool_calls"])
    os.environ["OWL_MAX_REPLANNING_TRIES"] = str(budget["max_replanning_tries"])
    os.environ["OWL_EXTRA_EVIDENCE_TOOL_CALLS"] = str(
        budget["extra_evidence_tool_calls"]
    )
