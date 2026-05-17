#!/usr/bin/env python3
"""Small MCP wrapper for local Ollama vision models."""

import base64
import os
from pathlib import Path
from typing import Annotated

import requests
from mcp.server.fastmcp import FastMCP
from pydantic import Field


mcp = FastMCP("ollama-vision-local")


@mcp.tool(
    description="Analyze a local image with the configured Ollama vision model.",
)
def analyze_image_with_ollama(
    image_path: Annotated[str, Field(description="Absolute local image path.")],
    question: Annotated[str, Field(description="Visual question or extraction task.")],
) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.exists() or not path.is_file():
        return f"Ollama vision unavailable: image not found: {path}"

    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
    model = os.environ.get("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
    try:
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        response = requests.post(
            f"{host}/api/generate",
            json={
                "model": model,
                "prompt": (
                    "Inspect the image and answer with concise visual evidence. "
                    "Return observed text, objects, layout, uncertainty, and facts. "
                    f"Task: {question}"
                ),
                "images": [encoded],
                "stream": False,
                "options": {"temperature": 0},
            },
            timeout=float(os.environ.get("OLLAMA_VISION_TIMEOUT", "60")),
        )
        response.raise_for_status()
        payload = response.json()
        text = str(payload.get("response") or "").strip()
        return text or "Ollama vision returned an empty response."
    except Exception as exc:
        return (
            "Ollama vision unavailable: "
            f"host={host}, model={model}, error={type(exc).__name__}: {exc}"
        )


if __name__ == "__main__":
    mcp.run()
