import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from camel.models import ModelFactory
from camel.types import ModelPlatformType


SUPPORTED_MEDIA_PLATFORMS = {
    ModelPlatformType.OPENAI_COMPATIBLE_MODEL,
    ModelPlatformType.QWEN,
}
PLACEHOLDER_SECRETS = {
    "",
    "EMPTY",
    "TODO",
    "YOUR_BRAVE_API_KEY",
    "YOUR_FIRECRAWL_API_KEY",
}


def _parse_platform(raw_platform: str) -> ModelPlatformType:
    normalized = raw_platform.strip()
    if normalized.startswith("ModelPlatformType."):
        normalized = normalized.split(".", 1)[1]

    for platform in ModelPlatformType:
        if normalized == platform.name or normalized == platform.value:
            return platform

    lowered = normalized.lower()
    for platform in ModelPlatformType:
        if lowered == platform.name.lower() or lowered == platform.value.lower():
            return platform

    allowed = ", ".join(platform.value for platform in ModelPlatformType)
    raise ValueError(f"Unknown model platform {raw_platform!r}. Allowed: {allowed}")


def _require_string(mapping: Mapping[str, Any], key: str, context: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}.{key} must be a non-empty string.")
    return value.strip()


def _usable_secret(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    if not stripped or stripped in PLACEHOLDER_SECRETS or stripped.startswith("YOUR_"):
        return None
    return stripped


@dataclass(frozen=True)
class ModelProviderConfig:
    name: str
    platform: ModelPlatformType
    model: str
    api_base_url: str
    api_key: str
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    timeout: Optional[float] = None
    context_window: Optional[int] = None
    model_config: Optional[Dict[str, Any]] = None

    @classmethod
    def from_mapping(
        cls,
        name: str,
        payload: Mapping[str, Any],
    ) -> "ModelProviderConfig":
        context = f"providers.{name}"
        platform = _parse_platform(_require_string(payload, "platform", context))
        model = _require_string(payload, "model", context)
        api_base_url = _require_string(payload, "api_base_url", context)
        api_key = _require_string(payload, "api_key", context)
        model_config = payload.get("model_config")
        if model_config is not None and not isinstance(model_config, dict):
            raise ValueError(f"{context}.model_config must be an object when set.")

        return cls(
            name=name,
            platform=platform,
            model=model,
            api_base_url=api_base_url,
            api_key=api_key,
            temperature=float(payload.get("temperature", 0.0)),
            max_tokens=(
                int(payload["max_tokens"])
                if payload.get("max_tokens") is not None
                else None
            ),
            timeout=(
                float(payload["timeout"])
                if payload.get("timeout") is not None
                else None
            ),
            context_window=(
                int(payload["context_window"])
                if payload.get("context_window") is not None
                else None
            ),
            model_config=dict(model_config) if model_config is not None else None,
        )

    def build_model_config(
        self,
        fallback_max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        config: Dict[str, Any] = (
            dict(self.model_config) if self.model_config is not None else {}
        )
        config.setdefault("temperature", self.temperature)

        max_tokens = self.max_tokens if self.max_tokens is not None else fallback_max_tokens
        if max_tokens is not None:
            config.setdefault("max_tokens", max_tokens)

        return config

    def create_model(
        self,
        *,
        fallback_max_tokens: Optional[int] = None,
        fallback_timeout: Optional[float] = None,
        fallback_context_window: Optional[int] = None,
    ):
        model = ModelFactory.create(
            model_platform=self.platform,
            model_type=self.model,
            model_config_dict=self.build_model_config(
                fallback_max_tokens=fallback_max_tokens
            ),
            api_key=self.api_key,
            url=self.api_base_url,
            timeout=self.timeout if self.timeout is not None else fallback_timeout,
        )
        context_window = (
            self.context_window
            if self.context_window is not None
            else fallback_context_window
        )
        if context_window is not None:
            model._custom_token_limit = context_window
        return model


@dataclass(frozen=True)
class ModelApiConfig:
    path: Path
    default_provider: str
    media_provider: str
    providers: Dict[str, ModelProviderConfig]
    agents: Dict[str, str]
    eval_provider: Optional[str] = None
    web: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_path(cls, path: Path) -> "ModelApiConfig":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError(f"{path} must contain a JSON object.")
        return cls.from_mapping(payload, path=path)

    @classmethod
    def from_mapping(
        cls,
        payload: Mapping[str, Any],
        *,
        path: Path,
    ) -> "ModelApiConfig":
        providers_payload = payload.get("providers")
        if not isinstance(providers_payload, dict) or not providers_payload:
            raise ValueError("providers must be a non-empty object.")

        providers = {
            name: ModelProviderConfig.from_mapping(name, provider_payload)
            for name, provider_payload in providers_payload.items()
        }

        default_provider = _require_string(
            payload,
            "default_provider",
            "model_api_config",
        )
        media_provider = str(payload.get("media_provider") or default_provider).strip()
        if not media_provider:
            raise ValueError("media_provider must be a non-empty string when set.")

        agents_payload = payload.get("agents", {})
        if agents_payload is None:
            agents_payload = {}
        if not isinstance(agents_payload, dict):
            raise ValueError("agents must be an object when set.")
        agents = {str(role): str(provider) for role, provider in agents_payload.items()}

        eval_payload = payload.get("eval", {})
        if eval_payload is None:
            eval_payload = {}
        if not isinstance(eval_payload, dict):
            raise ValueError("eval must be an object when set.")
        eval_provider = eval_payload.get("provider")
        if eval_provider is not None:
            eval_provider = str(eval_provider).strip() or None

        web_payload = payload.get("web", {})
        if web_payload is None:
            web_payload = {}
        if not isinstance(web_payload, dict):
            raise ValueError("web must be an object when set.")

        config = cls(
            path=path,
            default_provider=default_provider,
            media_provider=media_provider,
            providers=providers,
            agents=agents,
            eval_provider=eval_provider,
            web=dict(web_payload),
        )
        config.validate()
        return config

    def validate(self) -> None:
        for provider_name in [self.default_provider, self.media_provider]:
            self.get_provider(provider_name)
        if self.eval_provider:
            self.get_provider(self.eval_provider)

        for role, provider_name in self.agents.items():
            if not role.strip():
                raise ValueError("agents contains an empty role name.")
            self.get_provider(provider_name)

        media_config = self.get_provider(self.media_provider)
        if media_config.platform not in SUPPORTED_MEDIA_PLATFORMS:
            allowed = ", ".join(platform.value for platform in SUPPORTED_MEDIA_PLATFORMS)
            raise ValueError(
                f"media_provider {self.media_provider!r} must use one of: {allowed}"
            )

    def get_provider(self, provider_name: str) -> ModelProviderConfig:
        try:
            return self.providers[provider_name]
        except KeyError as exc:
            raise ValueError(f"Unknown provider {provider_name!r}.") from exc

    def provider_for_agent(self, agent_role: str) -> ModelProviderConfig:
        provider_name = self.agents.get(agent_role, self.default_provider)
        return self.get_provider(provider_name)

    def provider_for_eval(self) -> ModelProviderConfig:
        return self.get_provider(self.eval_provider or self.default_provider)

    def media_provider_config(self) -> ModelProviderConfig:
        return self.get_provider(self.media_provider)

    def create_model_for_agent(
        self,
        agent_role: str,
        *,
        fallback_max_tokens: Optional[int] = None,
        fallback_timeout: Optional[float] = None,
        fallback_context_window: Optional[int] = None,
    ):
        return self.provider_for_agent(agent_role).create_model(
            fallback_max_tokens=fallback_max_tokens,
            fallback_timeout=fallback_timeout,
            fallback_context_window=fallback_context_window,
        )

    def create_media_model(
        self,
        *,
        fallback_max_tokens: Optional[int] = None,
        fallback_timeout: Optional[float] = None,
        fallback_context_window: Optional[int] = None,
    ):
        return self.media_provider_config().create_model(
            fallback_max_tokens=fallback_max_tokens,
            fallback_timeout=fallback_timeout,
            fallback_context_window=fallback_context_window,
        )

    def context_window_for_agent(
        self,
        agent_role: str,
        fallback_context_window: int,
    ) -> int:
        provider = self.provider_for_agent(agent_role)
        return provider.context_window or fallback_context_window

    def default_provider_config(self) -> ModelProviderConfig:
        return self.get_provider(self.default_provider)

    def runtime_provider_configs(self) -> List[ModelProviderConfig]:
        ordered_names = [
            self.default_provider,
            self.media_provider,
            *self.agents.values(),
        ]
        if self.eval_provider:
            ordered_names.append(self.eval_provider)

        providers: List[ModelProviderConfig] = []
        seen: set[str] = set()
        for provider_name in ordered_names:
            if provider_name in seen:
                continue
            seen.add(provider_name)
            providers.append(self.get_provider(provider_name))
        return providers

    def apply_runtime_environment(self) -> None:
        media_config = self.media_provider_config()
        qwen_env = {
            "OWL_QWEN_MODEL_NAME": media_config.model,
            "OWL_QWEN_API_BASE_URL": media_config.api_base_url,
            "OWL_QWEN_API_KEY": media_config.api_key,
        }
        if media_config.timeout is not None:
            qwen_env["OWL_QWEN_TIMEOUT"] = str(media_config.timeout)
        for key, value in qwen_env.items():
            if value and not os.environ.get(key):
                os.environ[key] = str(value)

        brave_api_key = _usable_secret(
            self.web.get("brave_api_key") or self.web.get("BRAVE_API_KEY")
        )
        if brave_api_key and not os.environ.get("BRAVE_API_KEY"):
            os.environ["BRAVE_API_KEY"] = brave_api_key

        firecrawl_api_key = _usable_secret(
            self.web.get("firecrawl_api_key") or self.web.get("FIRECRAWL_API_KEY")
        )
        if firecrawl_api_key and not os.environ.get("FIRECRAWL_API_KEY"):
            os.environ["FIRECRAWL_API_KEY"] = firecrawl_api_key

    def redacted_summary(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "default_provider": self.default_provider,
            "media_provider": self.media_provider,
            "providers": {
                name: {
                    "platform": provider.platform.value,
                    "model": provider.model,
                    "api_base_url": provider.api_base_url,
                    "has_api_key": bool(provider.api_key),
                }
                for name, provider in self.providers.items()
            },
            "agents": dict(self.agents),
            "eval_provider": self.eval_provider,
            "web": {
                "has_brave_api_key": bool(
                    _usable_secret(
                        self.web.get("brave_api_key") or self.web.get("BRAVE_API_KEY")
                    )
                ),
                "has_firecrawl_api_key": bool(
                    _usable_secret(
                        self.web.get("firecrawl_api_key")
                        or self.web.get("FIRECRAWL_API_KEY")
                    )
                ),
            },
        }


def default_model_api_config_path(project_dir: Path) -> Path:
    config_path = project_dir / "config" / "model_api_config.local.json"
    if config_path.exists():
        return config_path
    return project_dir / "config_base" / "model_api_config.local.json"
