from __future__ import annotations

import atexit
import asyncio
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from camel.logger import get_logger
from camel.toolkits import FunctionTool, MCPToolkit

from .mcp_manager import get_global_mcp_manager
from .mcp_policy import (
    cfg_quality_enabled as _cfg_quality_enabled,
    filter_tools_by_policy as _filter_tools_by_policy,
    server_policy as _server_policy,
    strip_mcp_policy_fields as _strip_mcp_policy_fields,
    tool_name as _tool_name,
)


logger = get_logger(__name__)
_CONNECTED_MCP_TOOLKITS: List[MCPToolkit] = []
_TEMP_MCP_CONFIGS: List[Path] = []
_RUNTIME_MCP_CONFIG_DIR_ENV = "OWL_MCP_RUNTIME_CONFIG_DIR"
LOCAL_NO_PROXY_HOSTS = ("localhost", "127.0.0.1", "::1")
VISUAL_MCP_KEYWORDS = (
    "image",
    "vision",
    "visual",
    "frame",
    "frames",
    "contact sheet",
    "screenshot",
    "screen",
    "photo",
    "picture",
    "ocr",
    "pdf",
    "page snapshot",
    "bounding box",
)


def _runtime_mcp_config_dir() -> Path:
    configured_dir = os.environ.get(_RUNTIME_MCP_CONFIG_DIR_ENV)
    if configured_dir:
        runtime_dir = Path(configured_dir).expanduser()
    else:
        runtime_dir = Path(__file__).resolve().parents[1] / "tmp" / "mcp_configs"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    return runtime_dir


def _normalize_roles(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        values = [item.strip().lower() for item in value.split(",") if item.strip()]
        return values
    if isinstance(value, list):
        return [str(item).strip().lower() for item in value if str(item).strip()]
    return []


def _cfg_matches_role(cfg: dict, role: Optional[str]) -> bool:
    if role is None:
        return True

    configured_roles = _normalize_roles(
        cfg.get("agent_roles")
        or cfg.get("roles")
        or cfg.get("allowed_agents")
        or cfg.get("role_allowlist")
    )
    if not configured_roles:
        return True
    return role.lower() in configured_roles


def _find_chrome_executable() -> Optional[str]:
    env_candidates = [
        os.environ.get("CHROME_PATH"),
        os.environ.get("CHROME_BIN"),
        os.environ.get("GOOGLE_CHROME_SHIM"),
    ]
    command_candidates = [
        shutil.which("google-chrome"),
        shutil.which("google-chrome-stable"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
    ]
    path_candidates = [
        Path("/opt/google/chrome/chrome"),
        Path("/usr/bin/google-chrome"),
        Path("/usr/bin/google-chrome-stable"),
        Path("/usr/bin/chromium"),
        Path("/usr/bin/chromium-browser"),
    ]
    home = Path.home()
    glob_candidates = [
        *home.glob(".cache/puppeteer/chrome/linux-*/chrome-linux64/chrome"),
        *home.glob(".cache/ms-playwright/chromium-*/chrome-linux*/chrome"),
    ]

    candidates = [
        *(Path(p).expanduser() for p in env_candidates if p),
        *(Path(p).expanduser() for p in command_candidates if p),
        *path_candidates,
        *sorted(glob_candidates, reverse=True),
    ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def _patch_chrome_devtools_config(name: str, cfg: dict) -> None:
    args = cfg.get("args")
    if not isinstance(args, list):
        return
    args_text = " ".join(str(arg) for arg in args).lower()
    if "chrome-devtools-mcp" not in args_text and "chrome_devtools" not in name.lower():
        return
    if any(str(arg).startswith(("--executablePath", "--executable-path", "-e")) for arg in args):
        return

    chrome_path = _find_chrome_executable()
    if not chrome_path:
        logger.warning(
            "No Chrome/Chromium executable found for MCP server '%s'. "
            "Set CHROME_PATH to avoid chrome-devtools startup failures.",
            name,
        )
        return
    args.extend(["--executablePath", chrome_path])
    logger.info(
        "Using Chrome executable for MCP server '%s': %s",
        name,
        chrome_path,
    )


def _env_value(*names: str) -> Optional[str]:
    for name in names:
        value = os.environ.get(name)
        if value is not None and str(value).strip():
            return str(value)
    return None


def _set_if_blank(env: Dict[str, str], key: str, value: Optional[str]) -> None:
    if not value:
        return
    current = env.get(key)
    if current is None or not str(current).strip():
        env[key] = value


def _merge_no_proxy(value: Optional[str]) -> str:
    values = [
        item.strip()
        for item in str(value or "").split(",")
        if item.strip()
    ]
    for host in LOCAL_NO_PROXY_HOSTS:
        if host not in values:
            values.append(host)
    return ",".join(values)


def _inject_web_mcp_proxy_env(cfg: dict) -> None:
    """Let web MCP subprocesses inherit the runtime web proxy safely."""
    proxy = _env_value("OWL_PROXY")
    http_proxy = (
        _env_value("OWL_HTTP_PROXY")
        or proxy
        or _env_value("HTTP_PROXY", "http_proxy")
    )
    https_proxy = (
        _env_value("OWL_HTTPS_PROXY")
        or proxy
        or _env_value("HTTPS_PROXY", "https_proxy")
        or http_proxy
    )
    all_proxy = (
        _env_value("OWL_ALL_PROXY")
        or proxy
        or _env_value("ALL_PROXY", "all_proxy")
    )

    env = cfg.get("env")
    if not isinstance(env, dict):
        env = {}
    else:
        env = dict(env)

    for key in ("HTTP_PROXY", "http_proxy"):
        _set_if_blank(env, key, http_proxy)
    for key in ("HTTPS_PROXY", "https_proxy"):
        _set_if_blank(env, key, https_proxy)
    for key in ("ALL_PROXY", "all_proxy"):
        _set_if_blank(env, key, all_proxy)

    no_proxy = (
        env.get("NO_PROXY")
        or env.get("no_proxy")
        or _env_value("NO_PROXY", "no_proxy")
    )
    merged_no_proxy = _merge_no_proxy(no_proxy)
    env["NO_PROXY"] = merged_no_proxy
    env["no_proxy"] = merged_no_proxy
    cfg["env"] = env


def _materialize_enabled_config(
    config_path: Path,
    role: Optional[str] = None,
) -> Optional[Path]:
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Failed to read MCP config %s: %s", config_path, exc)
        return None

    filtered = {"mcpServers": {}, "mcpWebServers": {}}
    for section in ("mcpServers", "mcpWebServers"):
        raw_section = data.get(section, {})
        if not isinstance(raw_section, dict):
            continue
        for name, cfg in raw_section.items():
            if not isinstance(cfg, dict):
                continue
            if cfg.get("enabled", True) is False:
                logger.info("Skipping disabled MCP server '%s' from %s", name, section)
                continue
            if not _cfg_quality_enabled(cfg):
                logger.info(
                    "Skipping low-quality MCP server '%s' from %s. Set "
                    "allow_low_quality=true to opt in explicitly.",
                    name,
                    section,
                )
                continue
            if not _cfg_matches_role(cfg, role):
                logger.info(
                    "Skipping MCP server '%s' for role '%s' from %s",
                    name,
                    role,
                    section,
                )
                continue
            filtered_cfg = _strip_mcp_policy_fields(cfg)
            filtered_cfg.pop("enabled", None)
            filtered_cfg.pop("notes", None)
            filtered_cfg.pop("agent_roles", None)
            filtered_cfg.pop("roles", None)
            filtered_cfg.pop("allowed_agents", None)
            filtered_cfg.pop("role_allowlist", None)
            if section == "mcpServers":
                if role is not None and role.lower() == "web":
                    _inject_web_mcp_proxy_env(filtered_cfg)
                _patch_chrome_devtools_config(name, filtered_cfg)
            filtered[section][name] = filtered_cfg

    if not filtered["mcpServers"] and not filtered["mcpWebServers"]:
        logger.info(
            "No enabled MCP servers matched role '%s' in %s",
            role,
            config_path,
        )
        return None

    return _write_temp_config_payload(
        filtered,
        prefix="owl_mcp_enabled_",
    )


def _write_temp_config_payload(
    payload: dict,
    prefix: str = "owl_mcp_",
) -> Path:
    runtime_dir = _runtime_mcp_config_dir()
    fd, temp_path = tempfile.mkstemp(
        prefix=prefix,
        suffix=".json",
        dir=str(runtime_dir),
    )
    os.close(fd)
    temp_config_path = Path(temp_path)
    temp_config_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    _TEMP_MCP_CONFIGS.append(temp_config_path)
    return temp_config_path


def _run_async(coro):
    try:
        return asyncio.run(coro)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(coro)
        finally:
            loop.close()


def _is_visual_mcp_tool(tool: FunctionTool) -> bool:
    try:
        schema = tool.get_openai_tool_schema()
    except Exception:
        return False

    function_schema = schema.get("function", {})
    properties = function_schema.get("parameters", {}).get("properties", {})
    searchable_text = " ".join(
        [
            function_schema.get("name", ""),
            function_schema.get("description", ""),
            " ".join(properties.keys()),
        ]
    ).lower()
    return any(keyword in searchable_text for keyword in VISUAL_MCP_KEYWORDS)


def summarize_mcp_capabilities(tools: List[FunctionTool]) -> str:
    if not tools:
        return ""

    visual_tools: List[str] = []
    other_tools: List[str] = []
    for tool in tools:
        try:
            name = tool.get_function_name()
        except Exception:
            continue
        if _is_visual_mcp_tool(tool):
            visual_tools.append(name)
        else:
            other_tools.append(name)

    summary_lines = [
        "Additional MCP tool capabilities are available.",
        "- If a MCP tool returns image, audio, or resource output, it will be saved to a local file path under tmp/mcp_outputs and the tool result will include that path.",
        "- When a MCP tool returns a local image path, inspect it with ask_question_about_image before drawing conclusions.",
    ]
    if any("video" in name for name in visual_tools + other_tools):
        summary_lines.append(
            "- For narrow video questions, prefer MCP video-frame/contact-sheet tools first, then inspect the generated image paths with ask_question_about_image."
        )
    if any("audio" in name for name in other_tools):
        summary_lines.append(
            "- For short spoken segments, prefer extracting an audio clip first and then pass the returned WAV path to ask_question_about_audio."
        )
    if any("fetch_url" in name or "url_text" in name for name in other_tools):
        summary_lines.append(
            "- After search identifies a concrete candidate URL, use the MCP webpage text fetcher for a cheap text snapshot before escalating to heavy browser interaction."
        )
    if any("official_domain" in name or "official_pages" in name for name in other_tools):
        summary_lines.append(
            "- For named entities, prefer resolving an official or canonical domain first and then search within that domain before broad web search."
        )
    if any("strict" in name and "search" in name for name in other_tools):
        summary_lines.append(
            "- Strict MCP search tools can enforce domain or result-quality constraints; prefer them once you already have a stable entity clue."
        )
    if any("search_and_fetch" in name or "search_web_pages" in name for name in other_tools):
        summary_lines.append(
            "- For web research, start with search_web_pages or search_and_fetch_pages for source discovery; if page fetching or crawling fails, use the returned search snippets and then fetch_url_text on the best concrete URL."
        )
    if visual_tools:
        summary_lines.append(
            "- Visual MCP tools available: "
            + ", ".join(visual_tools[:12])
            + "."
        )
    if other_tools:
        summary_lines.append(
            "- Other MCP tools available: "
            + ", ".join(other_tools[:12])
            + "."
        )
    return "\n".join(summary_lines)


def load_mcp_tools(
    config_path: Optional[str],
    role: Optional[str] = None,
) -> Tuple[List[FunctionTool], List[MCPToolkit], str]:
    if not config_path:
        return [], [], ""

    resolved_path = Path(config_path).expanduser().resolve()
    if not resolved_path.exists():
        logger.warning("MCP config file does not exist: %s", resolved_path)
        return [], [], ""

    effective_config_path = _materialize_enabled_config(resolved_path, role=role)
    if effective_config_path is None:
        return [], [], ""

    try:
        original_config = json.loads(resolved_path.read_text(encoding="utf-8"))
        effective_config = json.loads(
            effective_config_path.read_text(encoding="utf-8")
        )
    except Exception as exc:
        logger.warning(
            "Failed to read effective MCP config %s: %s",
            effective_config_path,
            exc,
        )
        return [], [], ""

    server_policies: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for section in ("mcpServers", "mcpWebServers"):
        raw_section = original_config.get(section, {})
        if not isinstance(raw_section, dict):
            continue
        for server_name, server_cfg in raw_section.items():
            if isinstance(server_cfg, dict):
                server_policies[(section, server_name)] = _server_policy(server_cfg)

    tools: List[FunctionTool] = []
    connected_toolkits: List[MCPToolkit] = []

    for section in ("mcpServers", "mcpWebServers"):
        section_cfg = effective_config.get(section, {})
        if not isinstance(section_cfg, dict):
            continue

        for server_name, server_cfg in section_cfg.items():
            if not isinstance(server_cfg, dict):
                continue

            server_payload = {"mcpServers": {}, "mcpWebServers": {}}
            server_payload[section][server_name] = server_cfg
            server_config_path = _write_temp_config_payload(
                server_payload,
                prefix=f"owl_mcp_{server_name}_",
            )

            toolkit = MCPToolkit(config_path=str(server_config_path))
            try:
                connected_toolkit = _run_async(toolkit.connect())
            except BaseException as exc:
                logger.warning(
                    "Failed to connect MCP server '%s' from %s for role '%s': %s",
                    server_name,
                    resolved_path,
                    role,
                    exc,
                )
                continue

            if connected_toolkit is None or not toolkit.is_connected():
                logger.warning(
                    "MCP server '%s' from %s did not connect for role '%s'",
                    server_name,
                    resolved_path,
                    role,
                )
                continue

            server_tools = toolkit.get_tools()
            if not server_tools:
                logger.warning(
                    "No MCP tools discovered from server '%s' in %s for role '%s'",
                    server_name,
                    resolved_path,
                    role,
                )
                try:
                    _run_async(toolkit.disconnect())
                except BaseException:
                    logger.warning(
                        "Failed to disconnect empty MCP toolkit '%s' cleanly.",
                        server_name,
                    )
                continue

            policy = server_policies.get((section, server_name), _server_policy({}))
            server_tools = _filter_tools_by_policy(server_tools, policy)
            if not server_tools:
                logger.warning(
                    "No MCP tools remained after policy filtering from server "
                    "'%s' in %s for role '%s'",
                    server_name,
                    resolved_path,
                    role,
                )
                try:
                    _run_async(toolkit.disconnect())
                except BaseException:
                    logger.warning(
                        "Failed to disconnect policy-filtered MCP toolkit '%s' cleanly.",
                        server_name,
                    )
                continue

            for tool in server_tools:
                tool_name = _tool_name(tool)
                try:
                    setattr(tool, "_owl_tool_source", "mcp")
                    setattr(tool, "_owl_tool_role", role or "")
                    setattr(tool, "_owl_mcp_config_path", str(server_config_path))
                    setattr(tool, "_owl_mcp_server_name", server_name)
                    setattr(tool, "_owl_mcp_quality", policy["quality"])
                    setattr(
                        tool,
                        "_owl_mcp_tool_priority",
                        policy["tool_priority_index"].get(tool_name, 10_000),
                    )
                except Exception:
                    continue

            tools.extend(server_tools)
            connected_toolkits.append(toolkit)
            _CONNECTED_MCP_TOOLKITS.append(toolkit)
            get_global_mcp_manager().register(toolkit)

    if not tools:
        logger.warning(
            "No MCP tools discovered from %s for role '%s'",
            resolved_path,
            role,
        )
        return [], [], ""

    logger.info(
        "Loaded %s MCP tools from %s for role '%s' across %s servers",
        len(tools),
        resolved_path,
        role,
        len(connected_toolkits),
    )
    return tools, connected_toolkits, summarize_mcp_capabilities(tools)


@atexit.register
def _disconnect_mcp_toolkits() -> None:
    _CONNECTED_MCP_TOOLKITS.clear()
    get_global_mcp_manager().close_all_sync(timeout_seconds=5.0)
    while _TEMP_MCP_CONFIGS:
        temp_path = _TEMP_MCP_CONFIGS.pop()
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            logger.warning("Failed to remove temporary MCP config %s", temp_path)
