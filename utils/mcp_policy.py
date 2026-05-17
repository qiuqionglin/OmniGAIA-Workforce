"""Pure helpers for OWL MCP quality and tool-selection policy."""

from __future__ import annotations

from typing import Any, Iterable, List


MCP_POLICY_FIELDS = (
    "quality",
    "tool_allowlist",
    "tool_blocklist",
    "tool_priority",
    "allow_low_quality",
)


def normalize_string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def normalize_quality(value: Any) -> str:
    quality = str(value or "medium").strip().lower()
    if quality not in {"high", "medium", "low"}:
        return "medium"
    return quality


def server_policy(cfg: dict) -> dict[str, Any]:
    priority = normalize_string_list(cfg.get("tool_priority"))
    return {
        "quality": normalize_quality(cfg.get("quality")),
        "tool_allowlist": set(normalize_string_list(cfg.get("tool_allowlist"))),
        "tool_blocklist": set(normalize_string_list(cfg.get("tool_blocklist"))),
        "tool_priority": priority,
        "tool_priority_index": {name: idx for idx, name in enumerate(priority)},
        "allow_low_quality": bool(cfg.get("allow_low_quality", False)),
    }


def cfg_quality_enabled(cfg: dict) -> bool:
    policy = server_policy(cfg)
    return policy["quality"] != "low" or bool(policy["allow_low_quality"])


def strip_mcp_policy_fields(cfg: dict) -> dict:
    filtered_cfg = dict(cfg)
    for field in MCP_POLICY_FIELDS:
        filtered_cfg.pop(field, None)
    return filtered_cfg


def tool_name(tool: Any) -> str:
    try:
        if hasattr(tool, "get_function_name"):
            return tool.get_function_name()
    except Exception:
        return ""
    return ""


def filter_tools_by_policy(
    tools: Iterable[Any],
    policy: dict[str, Any],
) -> list[Any]:
    allowlist = policy.get("tool_allowlist") or set()
    blocklist = policy.get("tool_blocklist") or set()
    filtered: list[Any] = []
    for tool in tools:
        name = tool_name(tool)
        if not name:
            continue
        if allowlist and name not in allowlist:
            continue
        if name in blocklist:
            continue
        filtered.append(tool)
    return filtered
