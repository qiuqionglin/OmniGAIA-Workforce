# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
import inspect
import json
import os
import base64
import mimetypes
import re
import keyword
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Set,
    Union,
)
from urllib.parse import urlparse

if TYPE_CHECKING:
    from mcp import ListToolsResult, Tool

from camel.logger import get_logger
from camel.toolkits import BaseToolkit, FunctionTool

logger = get_logger(__name__)


def _sanitize_filename(value: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._")
    return sanitized or "artifact"


def _suffix_from_mime_type(mime_type: Optional[str], fallback: str) -> str:
    if not mime_type:
        return fallback
    manual_map = {
        "image/svg+xml": ".svg",
        "application/json": ".json",
        "text/plain": ".txt",
        "text/html": ".html",
        "text/markdown": ".md",
        "audio/mpeg": ".mp3",
        "audio/wav": ".wav",
    }
    if mime_type in manual_map:
        return manual_map[mime_type]
    guessed = mimetypes.guess_extension(mime_type)
    return guessed or fallback


class _MCPServer(BaseToolkit):
    r"""Internal class that provides an abstraction layer to interact with
    external tools using the Model Context Protocol (MCP). It supports two
    modes of connection:

    1. stdio mode: Connects via standard input/output streams for local
       command-line interactions.

    2. SSE mode (HTTP Server-Sent Events): Connects via HTTP for persistent,
       event-based interactions.

    Attributes:
        command_or_url (str): URL for SSE mode or command executable for stdio
            mode. (default: :obj:`'None'`)
        args (List[str]): List of command-line arguments if stdio mode is used.
            (default: :obj:`'None'`)
        env (Dict[str, str]): Environment variables for the stdio mode command.
            (default: :obj:`'None'`)
        timeout (Optional[float]): Connection timeout. (default: :obj:`'None'`)
    """

    def __init__(
        self,
        command_or_url: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        cache_dir: Optional[str] = None,
        headers: Optional[Dict[str, str]] = None,
        transport: Optional[str] = None,
        sse_read_timeout: Optional[float] = None,
        name: Optional[str] = None,
    ):
        from mcp import Tool
        from mcp.client.session import ClientSession

        super().__init__(timeout=timeout)

        self.command_or_url = command_or_url
        self.args = args or []
        self.env = env or {}
        self.headers = headers or {}
        self.transport = (transport or "auto").lower()
        self.sse_read_timeout = sse_read_timeout or 120.0
        self.name = name or command_or_url
        self.cache_dir = Path(cache_dir or "tmp/mcp_outputs").expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._mcp_tools: List[Tool] = []
        self._session: Optional['ClientSession'] = None
        self._exit_stack = AsyncExitStack()
        self._is_connected = False

    async def connect(self):
        r"""Explicitly connect to the MCP server.

        Returns:
            _MCPServer: The connected server instance
        """
        from mcp.client.session import ClientSession
        from mcp.client.sse import sse_client
        from mcp.client.stdio import StdioServerParameters, stdio_client
        from mcp.client.streamable_http import streamablehttp_client

        if self._is_connected:
            logger.warning("Server is already connected")
            return self

        try:
            if urlparse(self.command_or_url).scheme in ("http", "https"):
                transports = (
                    ["streamable-http", "sse"]
                    if self.transport in {"auto", "http"}
                    else [self.transport]
                )
                last_exc = None
                read_stream = None
                write_stream = None
                for transport in transports:
                    try:
                        if transport == "streamable-http":
                            (
                                read_stream,
                                write_stream,
                                _,
                            ) = await self._exit_stack.enter_async_context(
                                streamablehttp_client(
                                    self.command_or_url,
                                    headers=self.headers or None,
                                    timeout=self.timeout or 15,
                                    sse_read_timeout=self.sse_read_timeout,
                                )
                            )
                        elif transport == "sse":
                            (
                                read_stream,
                                write_stream,
                            ) = await self._exit_stack.enter_async_context(
                                sse_client(
                                    self.command_or_url,
                                    headers=self.headers or None,
                                    timeout=self.timeout or 15,
                                    sse_read_timeout=self.sse_read_timeout,
                                )
                            )
                        else:
                            raise ValueError(
                                f"Unsupported MCP web transport '{transport}'"
                            )
                        break
                    except Exception as exc:
                        last_exc = exc
                        logger.warning(
                            "Failed to connect to MCP server '%s' via %s: %s",
                            self.name,
                            transport,
                            exc,
                        )
                        await self._exit_stack.aclose()
                        self._exit_stack = AsyncExitStack()
                if read_stream is None or write_stream is None:
                    raise RuntimeError(
                        f"All transports failed for MCP server '{self.name}': {last_exc}"
                    )
            else:
                server_parameters = StdioServerParameters(
                    command=self.command_or_url, args=self.args, env=self.env
                )
                (
                    read_stream,
                    write_stream,
                ) = await self._exit_stack.enter_async_context(
                    stdio_client(server_parameters)
                )

            self._session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await self._session.initialize()
            list_tools_result = await self.list_mcp_tools()
            self._mcp_tools = list_tools_result.tools
            self._is_connected = True
            return self
        except Exception as e:
            # Ensure resources are cleaned up on connection failure
            await self.disconnect()
            logger.warning(f"Failed to connect to MCP server '{self.name}': {e}")

    async def disconnect(self):
        r"""Explicitly disconnect from the MCP server."""
        self._is_connected = False
        exit_stack = self._exit_stack
        self._exit_stack = AsyncExitStack()
        self._session = None
        try:
            await exit_stack.aclose()
        except RuntimeError as exc:
            if "cancel scope" in str(exc):
                logger.debug(
                    "Ignoring MCP disconnect cancel-scope cleanup issue for '%s': %s",
                    self.name,
                    exc,
                )
                return
            raise

    @asynccontextmanager
    async def connection(self):
        r"""Async context manager for establishing and managing the connection
        with the MCP server. Automatically selects SSE or stdio mode based
        on the provided `command_or_url`.

        Yields:
            _MCPServer: Instance with active connection ready for tool
                interaction.
        """
        try:
            await self.connect()
            yield self
        finally:
            await self.disconnect()

    async def list_mcp_tools(self) -> Union[str, "ListToolsResult"]:
        r"""Retrieves the list of available tools from the connected MCP
        server.

        Returns:
            ListToolsResult: Result containing available MCP tools.
        """
        if not self._session:
            return "MCP Client is not connected. Call `connection()` first."
        try:
            return await self._session.list_tools()
        except Exception as e:
            return f"Failed to list MCP tools: {e!s}"

    def _artifact_path(
        self,
        *,
        prefix: str,
        suffix: str,
        index: int,
    ) -> Path:
        timestamp = int(time.time() * 1000)
        filename = f"{_sanitize_filename(prefix)}_{timestamp}_{index}{suffix}"
        return self.cache_dir / filename

    def _save_base64_artifact(
        self,
        *,
        data: str,
        mime_type: Optional[str],
        prefix: str,
        index: int,
        fallback_suffix: str,
    ) -> str:
        suffix = _suffix_from_mime_type(mime_type, fallback_suffix)
        path = self._artifact_path(prefix=prefix, suffix=suffix, index=index)
        path.write_bytes(base64.b64decode(data))
        return str(path)

    def _save_text_artifact(
        self,
        *,
        text: str,
        mime_type: Optional[str],
        prefix: str,
        index: int,
    ) -> str:
        suffix = _suffix_from_mime_type(mime_type, ".txt")
        path = self._artifact_path(prefix=prefix, suffix=suffix, index=index)
        path.write_text(text, encoding="utf-8")
        return str(path)

    def generate_function_from_mcp_tool(self, mcp_tool: "Tool") -> Callable:
        r"""Dynamically generates a Python callable function corresponding to
        a given MCP tool.

        Args:
            mcp_tool (Tool): The MCP tool definition received from the MCP
                server.

        Returns:
            Callable: A dynamically created async Python function that wraps
                the MCP tool.
        """
        func_name = mcp_tool.name
        func_desc = mcp_tool.description or "No description provided."
        parameters_schema = mcp_tool.inputSchema.get("properties", {})
        required_params = mcp_tool.inputSchema.get("required", [])

        type_map = {
            "string": str,
            "integer": int,
            "number": float,
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        annotations = {}  # used to type hints
        defaults: Dict[str, Any] = {}  # store default values
        parameter_aliases: Dict[str, str] = {}

        func_params = []
        for param_name, param_schema in parameters_schema.items():
            param_type = param_schema.get("type", "Any")
            param_type = type_map.get(param_type, Any)

            safe_param_name = re.sub(r"\W|^(?=\d)", "_", param_name)
            if keyword.iskeyword(safe_param_name):
                safe_param_name = f"{safe_param_name}_param"
            if not safe_param_name:
                safe_param_name = "param"
            while safe_param_name in parameter_aliases:
                safe_param_name = f"{safe_param_name}_arg"

            annotations[safe_param_name] = param_type
            if param_name not in required_params:
                defaults[safe_param_name] = None
            parameter_aliases[safe_param_name] = param_name

            func_params.append(safe_param_name)

        async def dynamic_function(**kwargs):
            r"""Auto-generated function for MCP Tool interaction.

            Args:
                kwargs: Keyword arguments corresponding to MCP tool parameters.

            Returns:
                str: The textual result returned by the MCP tool.
            """
            from mcp.types import CallToolResult

            translated_kwargs = {
                parameter_aliases.get(key, key): value
                for key, value in kwargs.items()
            }

            missing_params: Set[str] = set(required_params) - set(
                translated_kwargs.keys()
            )
            if missing_params:
                logger.warning(
                    f"Missing required parameters: {missing_params}"
                )
                return "Missing required parameters."

            if not self._session:
                logger.warning(
                    "MCP Client is not connected. Call `connection()` first."
                )
                return (
                    "MCP Client is not connected. Call `connection()` first."
                )

            try:
                result: CallToolResult = await self._session.call_tool(
                    func_name, translated_kwargs
                )
            except Exception as e:
                logger.warning(f"Failed to call MCP tool '{func_name}': {e!s}")
                return f"Failed to call MCP tool '{func_name}': {e!s}"

            if not result.content or len(result.content) == 0:
                return "No data available for this request."

            content_summaries: List[str] = []
            for index, content in enumerate(result.content):
                try:
                    if content.type == "text":
                        content_summaries.append(content.text)
                    elif content.type == "image":
                        local_path = self._save_base64_artifact(
                            data=content.data,
                            mime_type=content.mimeType,
                            prefix=f"{func_name}_image",
                            index=index,
                            fallback_suffix=".png",
                        )
                        content_summaries.append(
                            "MCP image content saved to "
                            f"{local_path} (mime={content.mimeType}). "
                            "Use ask_question_about_image on this path if "
                            "you need visual analysis."
                        )
                    elif content.type == "audio":
                        local_path = self._save_base64_artifact(
                            data=content.data,
                            mime_type=content.mimeType,
                            prefix=f"{func_name}_audio",
                            index=index,
                            fallback_suffix=".bin",
                        )
                        content_summaries.append(
                            "MCP audio content saved to "
                            f"{local_path} (mime={content.mimeType})."
                        )
                    elif content.type == "resource":
                        resource = content.resource
                        mime_type = getattr(resource, "mimeType", None)
                        if hasattr(resource, "text"):
                            local_path = self._save_text_artifact(
                                text=resource.text,
                                mime_type=mime_type,
                                prefix=f"{func_name}_resource",
                                index=index,
                            )
                            content_summaries.append(
                                "MCP resource saved to "
                                f"{local_path} (mime={mime_type or 'text/plain'})."
                            )
                        elif hasattr(resource, "blob"):
                            local_path = self._save_base64_artifact(
                                data=resource.blob,
                                mime_type=mime_type,
                                prefix=f"{func_name}_resource",
                                index=index,
                                fallback_suffix=".bin",
                            )
                            content_summaries.append(
                                "MCP binary resource saved to "
                                f"{local_path} (mime={mime_type or 'application/octet-stream'})."
                            )
                        else:
                            content_summaries.append(
                                "MCP resource received but could not be materialized."
                            )
                    elif content.type == "resource_link":
                        content_summaries.append(
                            "MCP resource link: "
                            f"name={content.name}, uri={content.uri}, "
                            f"mime={content.mimeType or 'unknown'}."
                        )
                    else:
                        content_summaries.append(
                            f"Received MCP content of type '{content.type}'."
                        )
                except (AttributeError, ValueError, TypeError) as e:
                    logger.warning(
                        "Issue processing content from MCP tool response: "
                        f"{e!s}"
                    )
                    content_summaries.append(
                        "Issue processing one MCP content item."
                    )

            structured_content = getattr(result, "structuredContent", None)
            if structured_content is None:
                structured_content = getattr(result, "structured_content", None)
            if structured_content:
                content_summaries.append(
                    "Structured content: "
                    f"{json.dumps(structured_content, ensure_ascii=False)}"
                )

            if result.isError:
                content_summaries.insert(
                    0,
                    f"MCP tool '{func_name}' returned an error payload.",
                )

            return "\n".join(
                summary for summary in content_summaries if summary
            )

        dynamic_function.__name__ = func_name
        dynamic_function.__doc__ = func_desc
        dynamic_function.__annotations__ = annotations

        sig = inspect.Signature(
            parameters=[
                inspect.Parameter(
                    name=param,
                    kind=inspect.Parameter.KEYWORD_ONLY,
                    default=defaults.get(param, inspect.Parameter.empty),
                    annotation=annotations[param],
                )
                for param in func_params
            ]
        )
        dynamic_function.__signature__ = sig  # type: ignore[attr-defined]

        return dynamic_function

    def _build_tool_schema(self, mcp_tool: "Tool") -> Dict[str, Any]:
        input_schema = mcp_tool.inputSchema
        properties = input_schema.get("properties", {})
        required = input_schema.get("required", [])

        parameters = {
            "type": "object",
            "properties": properties,
            "required": required,
        }

        return {
            "type": "function",
            "function": {
                "name": mcp_tool.name,
                "description": mcp_tool.description
                or "No description provided.",
                "parameters": parameters,
            },
        }

    def get_tools(self) -> List[FunctionTool]:
        r"""Returns a list of FunctionTool objects representing the
        functions in the toolkit. Each function is dynamically generated
        based on the MCP tool definitions received from the server.

        Returns:
            List[FunctionTool]: A list of FunctionTool objects
                representing the functions in the toolkit.
        """
        return [
            FunctionTool(
                self.generate_function_from_mcp_tool(mcp_tool),
                openai_tool_schema=self._build_tool_schema(mcp_tool),
            )
            for mcp_tool in self._mcp_tools
        ]


class MCPToolkit(BaseToolkit):
    r"""MCPToolkit provides a unified interface for managing multiple
    MCP server connections and their tools.

    This class handles the lifecycle of multiple MCP server connections and
    offers a centralized configuration mechanism for both local and remote
    MCP services.

    Args:
        servers (Optional[List[_MCPServer]]): List of _MCPServer
            instances to manage.
        config_path (Optional[str]): Path to a JSON configuration file
            defining MCP servers.

    Note:
        Either `servers` or `config_path` must be provided. If both are
        provided, servers from both sources will be combined.

    Attributes:
        servers (List[_MCPServer]): List of _MCPServer instances being managed.
    """

    def __init__(
        self,
        servers: Optional[List[_MCPServer]] = None,
        config_path: Optional[str] = None,
    ):
        super().__init__()

        if servers and config_path:
            logger.warning(
                "Both servers and config_path are provided. "
                "Servers from both sources will be combined."
            )

        self.servers = servers or []

        if config_path:
            self.servers.extend(self._load_servers_from_config(config_path))

        self._exit_stack = AsyncExitStack()
        self._connected = False

    def _load_servers_from_config(self, config_path: str) -> List[_MCPServer]:
        r"""Loads MCP server configurations from a JSON file.

        Args:
            config_path (str): Path to the JSON configuration file.

        Returns:
            List[_MCPServer]: List of configured _MCPServer instances.
        """
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError as e:
                    logger.warning(
                        f"Invalid JSON in config file '{config_path}': {e!s}"
                    )
                    return []
        except FileNotFoundError:
            logger.warning(f"Config file not found: '{config_path}'")
            return []

        all_servers = []

        # Process local MCP servers
        mcp_servers = data.get("mcpServers", {})
        if not isinstance(mcp_servers, dict):
            logger.warning("'mcpServers' is not a dictionary, skipping...")
            mcp_servers = {}

        for name, cfg in mcp_servers.items():
            if not isinstance(cfg, dict):
                logger.warning(
                    f"Configuration for server '{name}' must be a dictionary"
                )
                continue

            if "command" not in cfg:
                logger.warning(
                    f"Missing required 'command' field for server '{name}'"
                )
                continue

            server = _MCPServer(
                command_or_url=cfg["command"],
                args=cfg.get("args", []),
                env={**os.environ, **cfg.get("env", {})},
                timeout=cfg.get("timeout", None),
                cache_dir=cfg.get("cache_dir"),
                name=name,
            )
            all_servers.append(server)

        # Process remote MCP web servers
        mcp_web_servers = data.get("mcpWebServers", {})
        if not isinstance(mcp_web_servers, dict):
            logger.warning("'mcpWebServers' is not a dictionary, skipping...")
            mcp_web_servers = {}

        for name, cfg in mcp_web_servers.items():
            if not isinstance(cfg, dict):
                logger.warning(
                    f"Configuration for web server '{name}' must"
                    "be a dictionary"
                )
                continue

            if "url" not in cfg:
                logger.warning(
                    f"Missing required 'url' field for web server '{name}'"
                )
                continue

            server = _MCPServer(
                command_or_url=cfg["url"],
                timeout=cfg.get("timeout", None),
                cache_dir=cfg.get("cache_dir"),
                headers=cfg.get("headers"),
                transport=cfg.get("transport"),
                sse_read_timeout=cfg.get("sse_read_timeout"),
                name=name,
            )
            all_servers.append(server)

        return all_servers

    async def connect(self):
        r"""Explicitly connect to all MCP servers.

        Returns:
            MCPToolkit: The connected toolkit instance
        """
        if self._connected:
            logger.warning("MCPToolkit is already connected")
            return self

        self._exit_stack = AsyncExitStack()
        try:
            # Sequentially connect to each server
            for server in self.servers:
                await server.connect()
            self._connected = True
            return self
        except Exception as e:
            # Ensure resources are cleaned up on connection failure
            await self.disconnect()
            logger.warning(
                f"Failed to connect to one or more MCP servers: {e}"
            )

    async def disconnect(self):
        r"""Explicitly disconnect from all MCP servers."""
        if not self._connected:
            return

        for server in self.servers:
            try:
                await server.disconnect()
            except Exception as exc:
                logger.debug(
                    "Ignoring MCP server disconnect issue for '%s': %s",
                    server.name,
                    exc,
                )
        self._connected = False
        exit_stack = self._exit_stack
        self._exit_stack = AsyncExitStack()
        try:
            await exit_stack.aclose()
        except RuntimeError as exc:
            if "cancel scope" not in str(exc):
                raise
            logger.debug("Ignoring MCP toolkit cancel-scope cleanup issue: %s", exc)

    @asynccontextmanager
    async def connection(self) -> AsyncGenerator["MCPToolkit", None]:
        r"""Async context manager that simultaneously establishes connections
        to all managed MCP server instances.

        Yields:
            MCPToolkit: Self with all servers connected.
        """
        try:
            await self.connect()
            yield self
        finally:
            await self.disconnect()

    def is_connected(self) -> bool:
        r"""Checks if all the managed servers are connected.

        Returns:
            bool: True if connected, False otherwise.
        """
        return self._connected

    def get_tools(self) -> List[FunctionTool]:
        r"""Aggregates all tools from the managed MCP server instances.

        Returns:
            List[FunctionTool]: Combined list of all available function tools.
        """
        all_tools = []
        for server in self.servers:
            all_tools.extend(server.get_tools())
        return all_tools
