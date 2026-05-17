"""Centralized MCP toolkit lifecycle helpers."""

from __future__ import annotations

import asyncio
import logging
from typing import Any


logger = logging.getLogger(__name__)


class MCPManager:
    def __init__(self, config_path: str | None = None, timeout_seconds: int = 120):
        self.config_path = config_path
        self.timeout_seconds = timeout_seconds
        self.toolkits: list[Any] = []

    async def __aenter__(self):
        await self.start()
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.close_all()

    async def start(self):
        return self

    def register(self, toolkit: Any) -> None:
        if toolkit not in self.toolkits:
            self.toolkits.append(toolkit)

    async def call_with_timeout(self, coro):
        return await asyncio.wait_for(coro, timeout=self.timeout_seconds)

    async def close_toolkit(self, toolkit: Any) -> None:
        try:
            if hasattr(toolkit, "disconnect"):
                result = toolkit.disconnect()
                if asyncio.iscoroutine(result):
                    await result
            elif hasattr(toolkit, "close"):
                result = toolkit.close()
                if asyncio.iscoroutine(result):
                    await result
        except Exception as exc:
            logger.warning("Failed to disconnect MCP toolkit cleanly: %s", exc)

    async def close_all(self) -> None:
        while self.toolkits:
            toolkit = self.toolkits.pop()
            await self.close_toolkit(toolkit)

    def close_all_sync(self, timeout_seconds: float = 5.0) -> None:
        async def _close():
            await asyncio.wait_for(self.close_all(), timeout=timeout_seconds)

        try:
            asyncio.run(_close())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(_close())
            finally:
                loop.close()
        except Exception as exc:
            logger.warning("Failed to disconnect MCP toolkits cleanly: %s", exc)


GLOBAL_MCP_MANAGER = MCPManager()


def get_global_mcp_manager() -> MCPManager:
    return GLOBAL_MCP_MANAGER
