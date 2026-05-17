import json
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence


VALID_LEVELS = {"Easy", "Medium", "Hard"}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_OMNIGAIA_ROOT_CANDIDATES = (
    PROJECT_ROOT / "data" / "OmniGAIA",
    Path.home() / "code" / "OmniGAIA" / "data",
)


@dataclass(frozen=True)
class OmniGAIAMediaInput:
    media_type: str
    media_id: str
    relative_path: str
    absolute_path: Path


@dataclass(frozen=True)
class OmniGAIASample:
    sample_id: str
    question: str
    answer: str
    level: str
    category: Optional[str]
    omni_modal_input: List[OmniGAIAMediaInput]
    raw_item: Dict[str, Any]


def _normalize_level(level: Optional[str]) -> Optional[str]:
    if level is None:
        return None
    normalized = level.strip().capitalize()
    if normalized not in VALID_LEVELS:
        raise ValueError(
            f"Unsupported level {level!r}. Expected one of {sorted(VALID_LEVELS)}."
        )
    return normalized


def _resolve_data_root(input_file: Path, data_root: Optional[Path]) -> Path:
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    return input_file.expanduser().resolve().parent


def resolve_omnigaia_runtime_paths(
    input_file: Optional[str] = None,
    data_root: Optional[str] = None,
) -> tuple[Optional[str], Optional[str]]:
    if input_file:
        input_path = Path(input_file).expanduser().resolve()
        resolved_root = (
            Path(data_root).expanduser().resolve()
            if data_root
            else input_path.parent
        )
        return str(input_path), str(resolved_root)

    env_input = os.environ.get("OMNIGAIA_INPUT_FILE")
    env_root = os.environ.get("OMNIGAIA_DATA_ROOT")
    if env_input:
        input_path = Path(env_input).expanduser().resolve()
        resolved_root = (
            Path(env_root).expanduser().resolve()
            if env_root
            else input_path.parent
        )
        return str(input_path), str(resolved_root)

    for root_candidate in _DEFAULT_OMNIGAIA_ROOT_CANDIDATES:
        metadata_path = root_candidate / "test_metadata.json"
        if metadata_path.exists():
            return str(metadata_path), str(root_candidate.resolve())

    if data_root:
        resolved_root = Path(data_root).expanduser().resolve()
        metadata_path = resolved_root / "test_metadata.json"
        if metadata_path.exists():
            return str(metadata_path), str(resolved_root)
        return None, str(resolved_root)

    return None, None


def _load_json_items(input_file: Path) -> List[Dict[str, Any]]:
    with input_file.open("r", encoding="utf-8") as f:
        items = json.load(f)

    if not isinstance(items, list):
        raise ValueError(f"Expected a JSON list in {input_file}, got {type(items).__name__}.")

    return items


def _resolve_media_inputs(
    item: Dict[str, Any],
    data_root: Path,
    require_media: bool,
) -> List[OmniGAIAMediaInput]:
    resolved_inputs: List[OmniGAIAMediaInput] = []
    omni_modal_input = item.get("omni_modal_input") or []

    if not isinstance(omni_modal_input, list):
        raise ValueError(
            f"Sample {item.get('id')} has invalid omni_modal_input: "
            f"{type(omni_modal_input).__name__}."
        )

    for media in omni_modal_input:
        if not isinstance(media, dict):
            raise ValueError(
                f"Sample {item.get('id')} contains a non-dict media entry: {media!r}."
            )

        relative_path = media.get("path")
        media_type = media.get("type")
        media_id = media.get("id")
        if not relative_path or not media_type or not media_id:
            raise ValueError(
                f"Sample {item.get('id')} contains an incomplete media entry: {media!r}."
            )

        absolute_path = (data_root / relative_path).resolve()
        if require_media and not absolute_path.exists():
            raise FileNotFoundError(
                f"Missing media file for sample {item.get('id')}: {absolute_path}"
            )

        resolved_inputs.append(
            OmniGAIAMediaInput(
                media_type=media_type,
                media_id=media_id,
                relative_path=relative_path,
                absolute_path=absolute_path,
            )
        )

    return resolved_inputs


def load_omnigaia_samples(
    input_file: str,
    data_root: Optional[str] = None,
    level: Optional[str] = None,
    max_items: Optional[int] = None,
    idx: Optional[Sequence[int]] = None,
    require_media: bool = False,
) -> List[OmniGAIASample]:
    input_path = Path(input_file).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"OmniGAIA metadata file not found: {input_path}")

    resolved_level = _normalize_level(level)
    resolved_data_root = _resolve_data_root(input_path, Path(data_root) if data_root else None)
    items = _load_json_items(input_path)

    if resolved_level is not None:
        items = [item for item in items if item.get("Level") == resolved_level]

    if idx is not None:
        items = [items[i] for i in idx]

    if max_items is not None:
        if max_items < 0:
            raise ValueError("max_items must be non-negative.")
        items = items[:max_items]

    samples: List[OmniGAIASample] = []
    for item in items:
        raw_item = deepcopy(item)
        resolved_inputs = _resolve_media_inputs(raw_item, resolved_data_root, require_media)
        sample_id = str(raw_item.get("id", len(samples)))
        question = str(raw_item.get("question", "")).strip()
        answer = str(raw_item.get("answer", "")).strip()
        sample_level = _normalize_level(str(raw_item.get("Level", "")).strip() or None)

        if sample_level is None:
            raise ValueError(f"Sample {sample_id} is missing a valid Level field.")
        if not question:
            raise ValueError(f"Sample {sample_id} is missing question text.")

        samples.append(
            OmniGAIASample(
                sample_id=sample_id,
                question=question,
                answer=answer,
                level=sample_level,
                category=raw_item.get("category"),
                omni_modal_input=resolved_inputs,
                raw_item=raw_item,
            )
        )

    return samples


def attach_resolved_media_paths(
    item: Dict[str, Any],
    data_root: str,
    require_media: bool = False,
) -> Dict[str, Any]:
    resolved_item = deepcopy(item)
    resolved_inputs = _resolve_media_inputs(
        resolved_item,
        Path(data_root).expanduser().resolve(),
        require_media=require_media,
    )

    updated_media: List[Dict[str, Any]] = []
    for original, resolved in zip(resolved_item.get("omni_modal_input", []), resolved_inputs):
        updated_entry = dict(original)
        updated_entry["resolved_path"] = str(resolved.absolute_path)
        updated_media.append(updated_entry)

    resolved_item["omni_modal_input"] = updated_media
    return resolved_item


def summarize_media_inputs(inputs: Iterable[OmniGAIAMediaInput]) -> str:
    lines = []
    for media in inputs:
        lines.append(
            f"- {media.media_type}: id={media.media_id}, path={media.absolute_path}"
        )
    return "\n".join(lines)
