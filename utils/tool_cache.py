"""Persistent JSON cache for deterministic or repeatable tool calls."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any


class ToolCache:
    def __init__(
        self,
        root: str = ".cache/owl",
        enabled: bool = True,
        ttl_seconds: int | None = None,
    ):
        self.root = Path(root)
        self.enabled = enabled
        self.ttl_seconds = ttl_seconds
        self.hits = 0
        self.misses = 0
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, namespace: str, payload: dict[str, Any]) -> Path:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        namespace_dir = self.root / namespace
        namespace_dir.mkdir(parents=True, exist_ok=True)
        return namespace_dir / f"{digest}.json"

    def get(self, namespace: str, payload: dict[str, Any]) -> Any | None:
        if not self.enabled:
            return None
        path = self._path(namespace, payload)
        if not path.exists():
            self.misses += 1
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if self.ttl_seconds is not None:
                created_at = data.get("_created_at", 0)
                if time.time() - created_at > self.ttl_seconds:
                    self.misses += 1
                    return None
            self.hits += 1
            return data.get("value")
        except Exception:
            self.misses += 1
            return None

    def set(self, namespace: str, payload: dict[str, Any], value: Any) -> None:
        if not self.enabled:
            return
        path = self._path(namespace, payload)
        data = {
            "_created_at": time.time(),
            "namespace": namespace,
            "payload": payload,
            "value": value,
        }
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

    def delete(self, namespace: str, payload: dict[str, Any]) -> None:
        if not self.enabled:
            return
        path = self._path(namespace, payload)
        if path.exists():
            path.unlink()
