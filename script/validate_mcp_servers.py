#!/usr/bin/env python
from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from camel.toolkits import MCPToolkit


DATA_ROOT = PROJECT_DIR / "data" / "OmniGAIA"
SAMPLE_IMAGE = next(iter(sorted((DATA_ROOT / "images").glob("*.jpg"))), None)
SAMPLE_AUDIO = next(iter(sorted((DATA_ROOT / "audios").glob("*.wav"))), None)
SAMPLE_VIDEO = next(iter(sorted((DATA_ROOT / "videos").glob("*"))), None)
SAMPLE_TEXT_URL = "https://example.com"
SAMPLE_QUERY = "OpenAI"
FILESYSTEM_ROOT = str(DATA_ROOT)
MINIMAL_PDF_B64 = "JVBERi0xLjQKMSAwIG9iajw8Pj5lbmRvYmoKdHJhaWxlcjw8Pj4KJSVFT0Y="
RUNTIME_MCP_CONFIG_DIR_ENV = "OWL_MCP_RUNTIME_CONFIG_DIR"

SERVER_SMOKE_OVERRIDES: Dict[str, Dict[str, Dict[str, Any]]] = {
    "omnigaia_media_helper": {
        "search_web_pages": {"query": "OpenAI official site"},
        "search_web_pages_strict": {"query": "OpenAI official site"},
    },
    "fetch_local": {
        "fetch": {"url": SAMPLE_TEXT_URL, "max_length": 2000},
    },
    "playwright_local": {
        "browser_navigate": {"url": SAMPLE_TEXT_URL},
    },
    "pdfkit_registry": {
        "basestation.create_autofill_job": {
            "instructions": "Return the original form unchanged.",
            "formFile": MINIMAL_PDF_B64,
        }
    },
    "lenny_podcast_registry": {
        "getEpisodes": {},
        "getSearch": {"q": "OpenAI"},
    },
    "llmse_registry": {
        "classify_url": {"url": "https://example.com"},
    },
    "nothumansearch_registry": {
        "search_agents": {"limit": 3},
    },
}


@dataclass
class ValidationResult:
    name: str
    section: str
    source: str
    enabled_in_template: bool
    free_tier: str
    install_hint: str
    agent_roles: List[str]
    connect_ok: bool
    handshake_ok: bool
    tool_names: List[str]
    smoke_ok: bool
    smoke_tool: Optional[str]
    smoke_args: Dict[str, Any]
    smoke_output_preview: str
    error: Optional[str]
    notes: str


def _truncate(text: Any, limit: int = 280) -> str:
    if text is None:
        return ""
    raw = str(text).replace("\n", " ").strip()
    return raw[:limit]


def _build_temp_config(name: str, section: str, cfg: dict) -> Path:
    payload = {"mcpServers": {}, "mcpWebServers": {}}
    clean_cfg = dict(cfg)
    clean_cfg.pop("enabled", None)
    clean_cfg.pop("notes", None)
    clean_cfg.pop("agent_roles", None)
    clean_cfg.pop("roles", None)
    clean_cfg.pop("allowed_agents", None)
    clean_cfg.pop("role_allowlist", None)
    payload[section][name] = clean_cfg

    runtime_dir = Path(
        os.environ.get(
            RUNTIME_MCP_CONFIG_DIR_ENV,
            str(PROJECT_DIR / "tmp" / "mcp_configs"),
        )
    ).expanduser()
    runtime_dir.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(
        prefix=f"validate_{name.replace('/', '_')}_",
        suffix=".json",
        dir=str(runtime_dir),
    )
    os.close(fd)
    output_path = Path(path)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def _normalize_roles(cfg: dict) -> List[str]:
    for key in ("agent_roles", "roles", "allowed_agents", "role_allowlist"):
        value = cfg.get(key)
        if isinstance(value, list):
            return [str(item) for item in value]
        if isinstance(value, str) and value.strip():
            return [item.strip() for item in value.split(",") if item.strip()]
    return []


def _sample_value(param_name: str, tool_name: str, schema: dict) -> Optional[Any]:
    name = param_name.lower()
    description = str(schema.get("description", "")).lower()
    combined = f"{tool_name.lower()} {name} {description}"

    if any(token in combined for token in ("image_path", "image file", "input image")):
        return str(SAMPLE_IMAGE) if SAMPLE_IMAGE else None
    if any(token in combined for token in ("audio_path", "audio file", "wav")):
        return str(SAMPLE_AUDIO) if SAMPLE_AUDIO else None
    if any(token in combined for token in ("video_path", "video file")):
        return str(SAMPLE_VIDEO) if SAMPLE_VIDEO else None
    if any(token in combined for token in ("directory", "folder")):
        return FILESYSTEM_ROOT
    if name in {"path", "file_path", "filepath"}:
        if "image" in combined and SAMPLE_IMAGE:
            return str(SAMPLE_IMAGE)
        if "audio" in combined and SAMPLE_AUDIO:
            return str(SAMPLE_AUDIO)
        if "video" in combined and SAMPLE_VIDEO:
            return str(SAMPLE_VIDEO)
        return FILESYSTEM_ROOT
    if name in {"url", "uri", "page_url", "link", "website"}:
        return SAMPLE_TEXT_URL
    if name in {"query", "q", "keyword", "keywords", "search", "topic", "term"}:
        return SAMPLE_QUERY
    if name in {"entity", "organization", "brand", "name"}:
        return "OpenAI"
    if "official domain" in combined:
        return "OpenAI"
    if name in {"count", "max_results", "limit", "top_k", "num_results", "n"}:
        return 3
    if name in {"start", "start_time", "start_seconds", "start_sec"}:
        return 0
    if name in {"end", "end_time", "end_seconds", "end_sec"}:
        return 5
    if name in {"timestamp", "time", "second", "seconds"}:
        return 1
    if name in {"format", "output_format"}:
        return "markdown"
    if schema.get("type") == "boolean":
        return False
    if schema.get("type") == "integer":
        return 1
    if schema.get("type") == "number":
        return 1.0
    return None


def _preferred_tools(tool_names: List[str]) -> List[str]:
    priority = [
        "resolve_official_domain",
        "search_official_pages",
        "search_web_pages_strict",
        "search_and_fetch_pages",
        "search_web_pages",
        "fetch_url_text",
        "list_directory",
        "read_text_file",
        "get_file_info",
        "extract_document_text",
        "ocr_image",
        "search",
        "find",
        "lookup",
        "list",
        "ping",
        "health",
    ]
    ordered = [name for name in priority if name in tool_names]
    ordered.extend(name for name in tool_names if name not in ordered)
    return ordered


async def _call_tool(tool, kwargs: Dict[str, Any]) -> Any:
    if tool.is_async:
        return await tool.async_call(**kwargs)
    return tool(**kwargs)


async def _validate_entry(
    name: str,
    section: str,
    cfg: dict,
    connect_timeout: float,
    smoke_timeout: float,
) -> ValidationResult:
    temp_config = _build_temp_config(name, section, cfg)
    toolkit = MCPToolkit(config_path=str(temp_config))
    connect_ok = False
    handshake_ok = False
    tool_names: List[str] = []
    smoke_ok = False
    smoke_tool = None
    smoke_args: Dict[str, Any] = {}
    smoke_output_preview = ""
    error = None

    try:
        await asyncio.wait_for(toolkit.connect(), timeout=connect_timeout)
        connect_ok = toolkit.is_connected()
        handshake_ok = connect_ok
        tools = toolkit.get_tools()
        tool_names = [tool.get_function_name() for tool in tools]

        preferred = _preferred_tools(tool_names)
        selected_tool = None
        selected_args: Dict[str, Any] = {}
        override_map = SERVER_SMOKE_OVERRIDES.get(name, {})
        if override_map:
            preferred = list(override_map.keys()) + [
                tool_name for tool_name in preferred if tool_name not in override_map
            ]
        for tool_name in preferred:
            tool = next((item for item in tools if item.get_function_name() == tool_name), None)
            if tool is None:
                continue
            if tool_name in override_map:
                selected_tool = tool
                selected_args = dict(override_map[tool_name])
                break
            schema = tool.get_openai_tool_schema()["function"]["parameters"]
            properties = schema.get("properties", {})
            required = schema.get("required", [])
            candidate_args: Dict[str, Any] = {}
            can_fill = True
            for param_name in required:
                value = _sample_value(param_name, tool_name, properties.get(param_name, {}))
                if value is None:
                    can_fill = False
                    break
                candidate_args[param_name] = value
            if can_fill:
                selected_tool = tool
                selected_args = candidate_args
                break

        if selected_tool is not None:
            smoke_tool = selected_tool.get_function_name()
            smoke_args = selected_args
            result = await asyncio.wait_for(
                _call_tool(selected_tool, selected_args),
                timeout=smoke_timeout,
            )
            smoke_output_preview = _truncate(result)
            smoke_ok = bool(smoke_output_preview) and "Failed to call MCP tool" not in smoke_output_preview
        else:
            error = "No smokeable tool found with current argument heuristics."
    except BaseException as exc:
        error = _truncate(exc, limit=500)
    finally:
        try:
            await toolkit.disconnect()
        except Exception:
            pass
        temp_config.unlink(missing_ok=True)

    source = "registry" if name not in {"omnigaia_media_helper", "filesystem"} else "local"
    install_hint = "remote" if section == "mcpWebServers" else cfg.get("command", "")
    free_tier = "unknown"
    notes = cfg.get("notes", "")
    lowered_notes = notes.lower()
    if "free-no-auth" in lowered_notes or "free and no auth" in lowered_notes:
        free_tier = "free-no-auth"
    elif "requires" in lowered_notes or "api key" in lowered_notes:
        free_tier = "auth-required"
    elif "free" in lowered_notes:
        free_tier = "free"

    return ValidationResult(
        name=name,
        section=section,
        source=source,
        enabled_in_template=bool(cfg.get("enabled", False)),
        free_tier=free_tier,
        install_hint=install_hint,
        agent_roles=_normalize_roles(cfg),
        connect_ok=connect_ok,
        handshake_ok=handshake_ok,
        tool_names=tool_names,
        smoke_ok=smoke_ok,
        smoke_tool=smoke_tool,
        smoke_args=smoke_args,
        smoke_output_preview=smoke_output_preview,
        error=error,
        notes=notes,
    )


def _load_entries(config_path: Path, include_disabled: bool) -> List[Tuple[str, str, dict]]:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    entries: List[Tuple[str, str, dict]] = []
    for section in ("mcpServers", "mcpWebServers"):
        for name, cfg in data.get(section, {}).items():
            if not isinstance(cfg, dict):
                continue
            if not include_disabled and cfg.get("enabled", True) is False:
                continue
            entries.append((name, section, cfg))
    return entries


def _write_markdown(results: List[ValidationResult], output_path: Path) -> None:
    lines = [
        "# MCP Validation Report",
        "",
        "| Name | Section | Connect | Handshake | Tools | Smoke | Smoke Tool | Notes |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in results:
        lines.append(
            "| {name} | {section} | {connect} | {handshake} | {tool_count} | {smoke} | {smoke_tool} | {notes} |".format(
                name=item.name,
                section=item.section,
                connect="yes" if item.connect_ok else "no",
                handshake="yes" if item.handshake_ok else "no",
                tool_count=len(item.tool_names),
                smoke="yes" if item.smoke_ok else "no",
                smoke_tool=item.smoke_tool or "",
                notes=_truncate(item.error or item.notes, 80),
            )
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _aggregate_in_subprocesses(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = _load_entries(config_path, include_disabled=args.include_disabled)
    results: List[ValidationResult] = []
    for name, _, _ in entries:
        if args.only and name not in args.only:
            continue
        server_output_dir = output_dir / name.replace("/", "_")
        server_output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--config",
            str(config_path),
            "--output_dir",
            str(server_output_dir),
            "--connect_timeout",
            str(args.connect_timeout),
            "--smoke_timeout",
            str(args.smoke_timeout),
            "--subprocess_mode",
            "--only",
            name,
        ]
        if args.include_disabled:
            command.append("--include_disabled")
        subprocess.run(command, check=False)

        server_report = server_output_dir / "mcp_validation_report.json"
        if not server_report.exists():
            continue
        payload = json.loads(server_report.read_text(encoding="utf-8"))
        for row in payload:
            results.append(ValidationResult(**row))

    json_path = output_dir / "mcp_validation_report.json"
    md_path = output_dir / "mcp_validation_report.md"
    json_path.write_text(
        json.dumps([asdict(item) for item in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_markdown(results, md_path)
    print(json_path)
    print(md_path)
    return 0


async def _run(args: argparse.Namespace) -> int:
    config_path = Path(args.config).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = _load_entries(config_path, include_disabled=args.include_disabled)
    results: List[ValidationResult] = []
    for name, section, cfg in entries:
        if args.only and name not in args.only:
            continue
        result = await _validate_entry(
            name=name,
            section=section,
            cfg=cfg,
            connect_timeout=args.connect_timeout,
            smoke_timeout=args.smoke_timeout,
        )
        results.append(result)
        print(
            f"[validate] {name}: connect={result.connect_ok} "
            f"tools={len(result.tool_names)} smoke={result.smoke_ok}"
        )

    json_path = output_dir / "mcp_validation_report.json"
    md_path = output_dir / "mcp_validation_report.md"
    json_path.write_text(
        json.dumps([asdict(item) for item in results], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _write_markdown(results, md_path)
    print(json_path)
    print(md_path)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate owl_mcp MCP servers.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_DIR / "config_base" / "mcp_servers.omnigaia.json"),
    )
    parser.add_argument(
        "--output_dir",
        default=str(PROJECT_DIR / "results" / "mcp_validation"),
    )
    parser.add_argument("--include_disabled", action="store_true")
    parser.add_argument("--connect_timeout", type=float, default=25.0)
    parser.add_argument("--smoke_timeout", type=float, default=30.0)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--subprocess_mode", action="store_true")
    args = parser.parse_args()
    if args.subprocess_mode:
        return asyncio.run(_run(args))
    return _aggregate_in_subprocesses(args)


if __name__ == "__main__":
    raise SystemExit(main())
