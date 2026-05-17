# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0.
# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from camel.toolkits import BaseToolkit, FunctionTool
from camel.utils.qwen_runtime import file_to_data_url


IMAGE_PATH_KEYS = {
    "image",
    "image_path",
    "image_file",
    "file",
    "file_path",
    "input",
    "input_path",
    "path",
}
QUESTION_KEYS = {"question", "query", "prompt", "task", "instruction", "text"}
PATH_RE = re.compile(r"(/(?:public|etc|home|tmp)/[^\s'\"<>),;\]]+)")


def _tool_name(tool: Any) -> str:
    try:
        if hasattr(tool, "get_function_name"):
            return str(tool.get_function_name())
    except Exception:
        return ""
    return ""


def _server_name(tool: Any) -> str:
    return str(getattr(tool, "_owl_mcp_server_name", "") or "").lower()


def _collapse_text(value: Any, limit: int = 6000) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def _run_async_from_sync(coro_factory: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    result_box: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            result_box["result"] = asyncio.run(coro_factory())
        except BaseException as exc:
            result_box["error"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()
    if "error" in result_box:
        raise result_box["error"]
    return result_box.get("result")


def _extract_paths(text: str) -> List[str]:
    paths: List[str] = []
    for match in PATH_RE.finditer(text or ""):
        path = match.group(1).rstrip(".,:;)")
        if path not in paths:
            paths.append(path)
    return paths


class ImageVisualEvidenceToolkit(BaseToolkit):
    r"""High-level visual evidence pipeline for OCR and image understanding."""

    def __init__(
        self,
        *,
        mcp_tools: Optional[Iterable[FunctionTool]] = None,
        qwen_provider: Optional[Any] = None,
        deepseek_provider: Optional[Any] = None,
    ) -> None:
        super().__init__()
        self.mcp_tools = list(mcp_tools or [])
        self.qwen_provider = qwen_provider
        self.deepseek_provider = deepseek_provider

    def _call_tool_sync(self, tool: FunctionTool, **kwargs: Any) -> Any:
        result = tool(**kwargs)
        if not inspect.isawaitable(result):
            return result
        close = getattr(result, "close", None)
        if callable(close):
            close()
        return self._call_mcp_tool_oneoff(tool, **kwargs)

    def _call_mcp_tool_oneoff(self, tool: FunctionTool, **kwargs: Any) -> Any:
        config_path = getattr(tool, "_owl_mcp_config_path", None)
        server_name = getattr(tool, "_owl_mcp_server_name", None)
        tool_name = _tool_name(tool)
        if not config_path or not server_name or not tool_name:
            raise RuntimeError(f"Cannot reconnect MCP tool '{tool_name}' without server metadata")

        async def _invoke() -> Any:
            from camel.toolkits import MCPToolkit

            source = json.loads(Path(config_path).read_text(encoding="utf-8"))
            selected: Dict[str, Any] = {"mcpServers": {}, "mcpWebServers": {}}
            for section in ("mcpServers", "mcpWebServers"):
                servers = source.get(section, {})
                if isinstance(servers, dict) and server_name in servers:
                    selected[section][server_name] = servers[server_name]
                    break
            else:
                raise RuntimeError(f"MCP server '{server_name}' was not found in {config_path}")

            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
                json.dump(selected, tmp)
                tmp_path = tmp.name
            toolkit = MCPToolkit(config_path=tmp_path)
            try:
                async with toolkit.connection():
                    tools = {candidate.get_function_name(): candidate for candidate in toolkit.get_tools()}
                    candidate = tools.get(tool_name)
                    if candidate is None:
                        raise RuntimeError(f"MCP tool '{tool_name}' was not exposed by '{server_name}'")
                    return await candidate.async_call(**kwargs)
            finally:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass

        return _run_async_from_sync(_invoke)

    def _schema_properties(self, tool: FunctionTool) -> Dict[str, Any]:
        try:
            schema = getattr(tool, "openai_tool_schema", None) or tool.get_openai_tool_schema()
            return schema.get("function", {}).get("parameters", {}).get("properties", {}) or {}
        except Exception:
            return {}

    def _schema_required(self, tool: FunctionTool) -> List[str]:
        try:
            schema = getattr(tool, "openai_tool_schema", None) or tool.get_openai_tool_schema()
            return schema.get("function", {}).get("parameters", {}).get("required", []) or []
        except Exception:
            return []

    def _build_kwargs(self, tool: FunctionTool, image_path: str, question: str) -> Optional[Dict[str, Any]]:
        properties = self._schema_properties(tool)
        required = set(self._schema_required(tool))
        kwargs: Dict[str, Any] = {}
        for key in properties:
            lowered = key.lower()
            if lowered in IMAGE_PATH_KEYS or ("image" in lowered and "path" in lowered):
                kwargs[key] = image_path
            elif lowered in QUESTION_KEYS or "prompt" in lowered or "question" in lowered:
                kwargs[key] = question
            elif lowered in {"max_width", "width"}:
                kwargs[key] = 1600
            elif lowered in {"max_height", "height"}:
                kwargs[key] = 1600
            elif lowered in {"columns"}:
                kwargs[key] = 3
            elif lowered in {"thumb_width"}:
                kwargs[key] = 420
            elif key in required:
                return None
        if not properties:
            return None
        if any(key in kwargs for key in properties if key.lower() in IMAGE_PATH_KEYS or "image" in key.lower() or "path" in key.lower()):
            return kwargs
        return None

    def _rank_tools(
        self,
        server_marker: str,
        name_markers: Iterable[str],
        limit: int = 3,
    ) -> List[FunctionTool]:
        markers = tuple(marker.lower() for marker in name_markers)
        ranked: List[tuple[int, str, FunctionTool]] = []
        for tool in self.mcp_tools:
            name = _tool_name(tool).lower()
            server = _server_name(tool)
            score = 0
            if server_marker and server_marker in server:
                score += 100
            score += sum(10 for marker in markers if marker in name)
            if score:
                ranked.append((score, name, tool))
        ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [tool for _, _, tool in ranked[:limit]]

    def _run_tool_stage(
        self,
        *,
        stage: str,
        tools: List[FunctionTool],
        image_path: str,
        question: str,
        failures: List[str],
    ) -> List[Dict[str, str]]:
        outputs: List[Dict[str, str]] = []
        for tool in tools:
            name = _tool_name(tool)
            kwargs = self._build_kwargs(tool, image_path, question)
            if kwargs is None:
                failures.append(f"{stage}:{name} skipped due to unsupported schema")
                continue
            try:
                result = self._call_tool_sync(tool, **kwargs)
            except Exception as exc:
                failures.append(f"{stage}:{name} failed: {type(exc).__name__}: {exc}")
                continue
            text = _collapse_text(result)
            if text:
                lowered = text.lower()
                if any(
                    marker in lowered
                    for marker in (
                        "unavailable",
                        "failed",
                        "error:",
                        "traceback",
                        "not found",
                    )
                ):
                    failures.append(f"{stage}:{name} returned failure text: {text[:400]}")
                    continue
                outputs.append({"tool": name, "text": text})
        if not outputs and tools:
            failures.append(f"{stage} produced no usable output")
        return outputs

    def _call_openai_compatible_image(self, provider: Any, image_path: str, question: str) -> str:
        if provider is None:
            return ""
        from openai import OpenAI

        client = OpenAI(
            api_key=getattr(provider, "api_key"),
            base_url=getattr(provider, "api_base_url"),
            timeout=getattr(provider, "timeout", None) or 120,
            max_retries=1,
        )
        response = client.chat.completions.create(
            model=getattr(provider, "model"),
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Extract visual evidence from this image. Return concise JSON-like text "
                                "with observed_text, objects, layout, facts, uncertainty, and missing_facts. "
                                f"Question: {question}"
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": file_to_data_url(image_path, "image/jpeg")},
                        },
                    ],
                }
            ],
            temperature=0,
            max_tokens=1200,
        )
        return _collapse_text(response.choices[0].message.content)

    def _call_text_consolidator(
        self,
        provider: Any,
        *,
        question: str,
        image_path: str,
        ocr_text: List[str],
        semantic: str,
        failures: List[str],
    ) -> str:
        if provider is None:
            return ""
        from openai import OpenAI

        client = OpenAI(
            api_key=getattr(provider, "api_key"),
            base_url=getattr(provider, "api_base_url"),
            timeout=getattr(provider, "timeout", None) or 120,
            max_retries=1,
        )
        response = client.chat.completions.create(
            model=getattr(provider, "model"),
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Consolidate visual evidence into a concise JSON object with fields "
                        "visible_text, visual_facts, missing_facts, confidence, can_finalize. "
                        "Do not invent external facts.\n"
                        f"Question: {question}\nImage: {image_path}\n"
                        f"OCR text: {json.dumps(ocr_text, ensure_ascii=False)}\n"
                        f"Vision semantic: {semantic}\n"
                        f"Failures: {json.dumps(failures[-8:], ensure_ascii=False)}"
                    ),
                }
            ],
            temperature=0,
            max_tokens=1000,
        )
        return _collapse_text(response.choices[0].message.content)

    def image_visual_evidence(
        self,
        image_path: str,
        question: str,
        regions: Optional[str] = None,
        mode: str = "auto",
    ) -> str:
        """Inspect a local image and extract structured visual evidence.

        Args:
            image_path: Absolute path to a local image file (jpg, png, webp, etc.).
            question: The specific question or information to extract from the image.
            regions: Optional comma-separated list of crop regions, e.g. "0,0,400,300".
            mode: Analysis mode - "auto", "ocr", "layout", or "semantic".

        Returns:
            A JSON string containing:
            - preprocessed_paths: paths to resized/cropped versions of the image
            - ocr_text: extracted text snippets from the image
            - layout: structural layout description (headings, tables, etc.)
            - semantic: high-level answer to the question based on image content
            - evidence_refs: paths/URLs of all image files used
            - confidence: "low", "medium", or "high"
            - failures: list of failure reasons if any stage failed
            - can_finalize: whether the result is sufficient to answer the question
        """
        failures: List[str] = []
        source_path = str(Path(image_path).expanduser())
        if not Path(source_path).exists():
            return json.dumps(
                {
                    "preprocessed_paths": [],
                    "ocr_text": [],
                    "layout": [],
                    "semantic": "",
                    "evidence_refs": [source_path],
                    "confidence": "low",
                    "failures": [f"image file not found: {source_path}"],
                    "can_finalize": False,
                },
                ensure_ascii=False,
            )

        preprocessed_paths: List[str] = []
        evidence_refs: List[str] = [str(Path(source_path).resolve())]
        ocr_text: List[str] = []
        layout: List[str] = []
        semantic_parts: List[str] = []
        current_path = str(Path(source_path).resolve())
        if regions:
            question = f"{question}\nRequested regions: {regions}"

        imagesorcery_outputs = self._run_tool_stage(
            stage="imagesorcery",
            tools=self._rank_tools("imagesorcery", ("resize", "crop", "rotate", "ocr", "detect", "read", "extract"), limit=4),
            image_path=current_path,
            question=question,
            failures=failures,
        )
        for output in imagesorcery_outputs:
            text = output["text"]
            paths = [path for path in _extract_paths(text) if Path(path).exists()]
            for path in paths:
                if path not in evidence_refs:
                    evidence_refs.append(path)
                if Path(path).suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    preprocessed_paths.append(path)
            if any(marker in output["tool"].lower() for marker in ("ocr", "text", "read")):
                ocr_text.append(text)
        if preprocessed_paths:
            current_path = preprocessed_paths[-1]

        paddle_outputs = self._run_tool_stage(
            stage="paddleocr",
            tools=self._rank_tools("paddle", ("ocr", "layout", "table", "parse", "read", "text"), limit=4),
            image_path=current_path,
            question=question,
            failures=failures,
        )
        for output in paddle_outputs:
            text = output["text"]
            if any(marker in output["tool"].lower() for marker in ("layout", "table", "parse", "structure")):
                layout.append(text)
            else:
                ocr_text.append(text)

        ollama_outputs = self._run_tool_stage(
            stage="ollama_vision",
            tools=self._rank_tools("ollama", ("vision", "image", "analyze", "describe"), limit=2),
            image_path=current_path,
            question=question,
            failures=failures,
        )
        semantic_parts.extend(output["text"] for output in ollama_outputs)

        deepseek_summary = ""
        try:
            deepseek_summary = self._call_text_consolidator(
                self.deepseek_provider,
                question=question,
                image_path=current_path,
                ocr_text=ocr_text,
                semantic="\n".join(semantic_parts),
                failures=failures,
            )
            if deepseek_summary:
                semantic_parts.append(f"DeepSeek consolidation: {deepseek_summary}")
        except Exception as exc:
            failures.append(f"deepseek_api failed: {type(exc).__name__}: {exc}")

        useful = bool(ocr_text or layout or semantic_parts)
        payload = {
            "preprocessed_paths": preprocessed_paths,
            "ocr_text": ocr_text[:12],
            "layout": layout[:6],
            "semantic": "\n".join(semantic_parts)[-6000:],
            "evidence_refs": evidence_refs,
            "confidence": "medium" if useful else "low",
            "failures": failures[-12:],
            "can_finalize": useful and mode != "force_partial",
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def qwen_native_multimodal_preflight(
        self,
        image_path: str,
        question: str,
    ) -> str:
        """Use the configured Qwen-compatible multimodal API as image fallback."""
        source_path = str(Path(image_path).expanduser())
        failures: List[str] = []
        if not Path(source_path).exists():
            failures.append(f"image file not found: {source_path}")
            semantic = ""
        else:
            try:
                semantic = self._call_openai_compatible_image(
                    self.qwen_provider,
                    str(Path(source_path).resolve()),
                    question,
                )
            except Exception as exc:
                semantic = ""
                failures.append(f"qwen_native_multimodal_preflight failed: {type(exc).__name__}: {exc}")
        payload = {
            "semantic": semantic,
            "evidence_refs": [str(Path(source_path).resolve())] if Path(source_path).exists() else [source_path],
            "confidence": "medium" if semantic else "low",
            "failures": failures,
            "can_finalize": bool(semantic),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def get_tools(self) -> List[FunctionTool]:
        return [
            FunctionTool(self.image_visual_evidence),
            FunctionTool(self.qwen_native_multimodal_preflight),
        ]
