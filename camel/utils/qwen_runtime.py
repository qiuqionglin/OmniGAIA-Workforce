import base64
import mimetypes
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, Optional

import httpx

from camel.types import ModelPlatformType


DEFAULT_QWEN_MODEL_NAME = "qwen3-omni-flash"
DEFAULT_QWEN_API_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DEFAULT_LOCAL_API_KEY = "EMPTY"
LOCAL_NO_PROXY_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0", "::1")
QWEN_MODEL_ALIASES = {
    "Qwen3-Omni-Flash": "qwen3-omni-flash",
    "qwen3-omni-flash": "qwen3-omni-flash",
    "qwen3-omni-flash-latest": "qwen3-omni-flash",
    "Qwen3-Omni-Flash-Latest": "qwen3-omni-flash",
    "Qwen-Omni-Turbo": "qwen-omni-turbo",
}


def _first_non_empty(*values: Optional[str]) -> Optional[str]:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and value.strip() == "":
            continue
        return value
    return None


def _candidate_model_names(model_name: str) -> list[str]:
    candidates: list[str] = []
    for candidate in (
        model_name,
        QWEN_MODEL_ALIASES.get(model_name),
        QWEN_MODEL_ALIASES.get(model_name.lower()),
    ):
        if candidate and candidate not in candidates:
            candidates.append(candidate)
    return candidates


@lru_cache(maxsize=16)
def _fetch_remote_model_map(
    api_base_url: str,
    api_key: str,
    timeout: Optional[float],
) -> Dict[str, str]:
    from openai import OpenAI

    with create_openai_http_client(timeout=timeout) as http_client:
        client = OpenAI(
            api_key=api_key,
            base_url=api_base_url,
            timeout=timeout,
            max_retries=0,
            http_client=http_client,
        )
        return {model.id.lower(): model.id for model in client.models.list().data}


def resolve_qwen_model_name(
    model_name: str,
    api_base_url: Optional[str],
    api_key: Optional[str],
    timeout: Optional[float],
) -> str:
    candidates = _candidate_model_names(model_name)
    if not api_base_url or not api_key or is_local_api_base_url(api_base_url):
        return candidates[0]

    try:
        remote_model_map = _fetch_remote_model_map(api_base_url, api_key, timeout)
        for candidate in candidates:
            remote_model = remote_model_map.get(candidate.lower())
            if remote_model:
                return remote_model
    except Exception:
        pass

    return candidates[0]


def is_local_api_base_url(api_base_url: Optional[str]) -> bool:
    if not api_base_url:
        return False

    lowered = api_base_url.lower()
    return any(
        host in lowered
        for host in (
            "localhost",
            "127.0.0.1",
            "0.0.0.0",
            "::1",
        )
    )


def build_local_api_base_url(port: int, host: str = "localhost") -> str:
    return f"http://{host}:{port}/v1"


def create_openai_http_client(
    timeout: Optional[float] = None,
) -> httpx.Client:
    return httpx.Client(trust_env=False, timeout=timeout)


def create_openai_async_http_client(
    timeout: Optional[float] = None,
) -> httpx.AsyncClient:
    return httpx.AsyncClient(trust_env=False, timeout=timeout)


def _ensure_local_no_proxy() -> None:
    for key in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(key, "")
        entries = [entry.strip() for entry in current.split(",") if entry.strip()]
        updated = False
        for host in LOCAL_NO_PROXY_HOSTS:
            if host not in entries:
                entries.append(host)
                updated = True
        if updated:
            os.environ[key] = ",".join(entries)


@dataclass(frozen=True)
class QwenRuntimeConfig:
    model_name: str
    api_base_url: str
    api_key: str
    temperature: float = 0.0
    timeout: Optional[float] = None
    model_platform: ModelPlatformType = (
        ModelPlatformType.OPENAI_COMPATIBLE_MODEL
    )

    def as_model_factory_kwargs(
        self,
        model_config_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "model_platform": self.model_platform,
            "model_type": self.model_name,
            "model_config_dict": model_config_dict
            or {"temperature": self.temperature},
            "api_key": self.api_key,
            "url": self.api_base_url,
            "timeout": self.timeout,
        }


def resolve_qwen_runtime_config(
    model_name: Optional[str] = None,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    *,
    port: Optional[int] = None,
    host: str = "localhost",
    temperature: float = 0.0,
    timeout: Optional[float] = None,
) -> QwenRuntimeConfig:
    preliminary_model_name = _first_non_empty(
        model_name,
        os.environ.get("OWL_QWEN_MODEL_NAME"),
        os.environ.get("QWEN_MODEL_NAME"),
        DEFAULT_QWEN_MODEL_NAME,
    )

    default_local_url = build_local_api_base_url(port=port, host=host) if port else None
    resolved_api_base_url = _first_non_empty(
        api_base_url,
        os.environ.get("OWL_QWEN_API_BASE_URL"),
        os.environ.get("OPENAI_COMPATIBILITY_API_BASE_URL"),
        os.environ.get("QWEN_API_BASE_URL"),
        default_local_url,
        DEFAULT_QWEN_API_BASE_URL,
    )

    default_api_key = (
        DEFAULT_LOCAL_API_KEY
        if is_local_api_base_url(resolved_api_base_url)
        else None
    )
    resolved_api_key = _first_non_empty(
        api_key,
        os.environ.get("OWL_QWEN_API_KEY"),
        os.environ.get("OPENAI_COMPATIBILITY_API_KEY"),
        os.environ.get("QWEN_API_KEY"),
        default_api_key,
    )

    if resolved_api_key is None:
        raise ValueError(
            "A Qwen API key is required. Set OWL_QWEN_API_KEY, "
            "OPENAI_COMPATIBILITY_API_KEY, or QWEN_API_KEY. "
            "For local OpenAI-compatible servers, you can use a placeholder "
            f"such as {DEFAULT_LOCAL_API_KEY!r}."
        )

    if is_local_api_base_url(resolved_api_base_url):
        _ensure_local_no_proxy()

    resolved_timeout = timeout
    if resolved_timeout is None:
        timeout_env = os.environ.get("OWL_QWEN_TIMEOUT") or os.environ.get(
            "MODEL_TIMEOUT"
        )
        if timeout_env:
            resolved_timeout = float(timeout_env)

    resolved_model_name = resolve_qwen_model_name(
        preliminary_model_name,
        resolved_api_base_url,
        resolved_api_key,
        resolved_timeout,
    )

    return QwenRuntimeConfig(
        model_name=resolved_model_name,
        api_base_url=resolved_api_base_url,
        api_key=resolved_api_key,
        temperature=temperature,
        timeout=resolved_timeout,
    )


def create_qwen_model_backend(
    model_name: Optional[str] = None,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    *,
    port: Optional[int] = None,
    host: str = "localhost",
    model_config_dict: Optional[Dict[str, Any]] = None,
    temperature: float = 0.0,
    timeout: Optional[float] = None,
):
    from camel.models import ModelFactory

    runtime_config = resolve_qwen_runtime_config(
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        host=host,
        temperature=temperature,
        timeout=timeout,
    )
    return ModelFactory.create(
        **runtime_config.as_model_factory_kwargs(
            model_config_dict=model_config_dict
        )
    )


def create_qwen_client(
    model_name: Optional[str] = None,
    api_base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    *,
    port: Optional[int] = None,
    host: str = "localhost",
    temperature: float = 0.0,
    timeout: Optional[float] = None,
    max_retries: int = 0,
):
    from openai import OpenAI

    runtime_config = resolve_qwen_runtime_config(
        model_name=model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        port=port,
        host=host,
        temperature=temperature,
        timeout=timeout,
    )
    return OpenAI(
        api_key=runtime_config.api_key,
        base_url=runtime_config.api_base_url,
        timeout=runtime_config.timeout,
        max_retries=max_retries,
        http_client=create_openai_http_client(timeout=runtime_config.timeout),
    )


def bytes_to_data_url(data: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(data).decode("utf-8")
    return f"data:{mime_type};base64,{encoded}"


def guess_mime_type(file_path: str, default_mime: str) -> str:
    mime_type, _ = mimetypes.guess_type(file_path)
    return mime_type or default_mime


def file_to_data_url(file_path: str, default_mime: str) -> str:
    with open(file_path, "rb") as f:
        data = f.read()
    return bytes_to_data_url(
        data=data,
        mime_type=guess_mime_type(file_path, default_mime),
    )
