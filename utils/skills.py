from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from pydantic import BaseModel, Field

from camel.agents import ChatAgent
from camel.models import BaseModelBackend

from .structured_output import parse_structured_output


SKILL_ROUTING_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "that",
    "this",
    "from",
    "into",
    "then",
    "than",
    "your",
    "have",
    "when",
    "what",
    "which",
    "their",
    "them",
    "will",
    "would",
    "could",
    "should",
    "about",
    "using",
    "use",
    "need",
    "task",
    "asks",
    "asked",
}

WORKER_SKILL_TARGETS = (
    "web_agent",
    "image_visual_ocr_agent",
    "audio_agent",
    "video_agent",
    "document_table_agent",
    "reasoning_coding_agent",
)
RUNTIME_SKILL_TARGETS = (
    "planner",
    "coordinator",
    "answerer",
    *WORKER_SKILL_TARGETS,
)

DEFAULT_SKILL_ROUTER_SYSTEM_PROMPT = """
You are a routing agent for an OWL workforce.
Your only job is to decide which runtime skill blocks should be active for each target agent on the current sample.

Rules:
- You must route skills from the available skill catalog only.
- For each target, you may only activate `common` and that target's own skill file.
- Never activate another target's skill file for the wrong target.
- Planner, coordinator, and answerer usually keep their own target skill unless there is a strong reason not to.
- Worker targets may return an empty list if they are not needed for this sample.
- Use local media clues, resolved entities, official domains, and search stagnation signals when deciding.
- Prefer the smallest useful active skill list for each target.
- Return only the structured routing decision.
""".strip()


class SkillRoutingDecision(BaseModel):
    planner: List[str] = Field(default_factory=list)
    coordinator: List[str] = Field(default_factory=list)
    answerer: List[str] = Field(default_factory=list)
    web_agent: List[str] = Field(default_factory=list)
    image_visual_ocr_agent: List[str] = Field(default_factory=list)
    audio_agent: List[str] = Field(default_factory=list)
    video_agent: List[str] = Field(default_factory=list)
    document_table_agent: List[str] = Field(default_factory=list)
    reasoning_coding_agent: List[str] = Field(default_factory=list)


def _tokenize_routing_text(text: str) -> List[str]:
    tokens: List[str] = []
    for token in re.findall(r"[a-z0-9]+(?:[._/-][a-z0-9]+)?", str(text or "").lower()):
        if len(token) < 3 or token in SKILL_ROUTING_STOPWORDS:
            continue
        tokens.append(token)
    return tokens


def _score_skill_text(skill_text: str, routing_text: str) -> float:
    route_tokens = _tokenize_routing_text(routing_text)
    if not route_tokens:
        return 0.0
    skill_tokens = set(_tokenize_routing_text(skill_text))
    if not skill_tokens:
        return 0.0

    score = 0.0
    for token in route_tokens:
        if token in skill_tokens:
            score += 1.0

    lowered_skill = skill_text.lower()
    bigrams = {
        " ".join(route_tokens[idx : idx + 2])
        for idx in range(max(len(route_tokens) - 1, 0))
    }
    score += 2.0 * sum(1 for phrase in bigrams if phrase and phrase in lowered_skill)
    return score


def _contains_any(text: str, markers: Iterable[str]) -> bool:
    lowered = (text or "").lower()
    return any(marker in lowered for marker in markers)


def _slugify_target(target: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", target.strip().lower()).strip("_")


def _normalize_target_set(
    targets: Optional[Iterable[str]],
) -> Optional[Set[str]]:
    if targets is None:
        return None

    normalized = {
        _slugify_target(target)
        for target in targets
        if isinstance(target, str) and target.strip()
    }
    return normalized or None


@dataclass
class SkillManager:
    skills_dir: Optional[Path] = None
    enabled_targets: Optional[Set[str]] = None
    disabled_targets: Set[str] = field(default_factory=set)
    selection_tag: str = "default"
    emit_observability: bool = False
    _cache: Dict[str, str] = field(default_factory=dict)
    _route_cache: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)

    @classmethod
    def from_path(
        cls,
        skills_dir: Optional[str],
        *,
        enabled_targets: Optional[Iterable[str]] = None,
        disabled_targets: Optional[Iterable[str]] = None,
        selection_tag: Optional[str] = None,
        emit_observability: bool = False,
    ) -> "SkillManager":
        if not skills_dir:
            return cls(
                enabled_targets=_normalize_target_set(enabled_targets),
                disabled_targets=_normalize_target_set(disabled_targets) or set(),
                selection_tag=selection_tag or "default",
                emit_observability=emit_observability,
            )
        path = Path(skills_dir).expanduser().resolve()
        if not path.exists() or not path.is_dir():
            return cls(
                enabled_targets=_normalize_target_set(enabled_targets),
                disabled_targets=_normalize_target_set(disabled_targets) or set(),
                selection_tag=selection_tag or "default",
                emit_observability=emit_observability,
            )
        return cls(
            skills_dir=path,
            enabled_targets=_normalize_target_set(enabled_targets),
            disabled_targets=_normalize_target_set(disabled_targets) or set(),
            selection_tag=selection_tag or "default",
            emit_observability=emit_observability,
        )

    def is_enabled(self) -> bool:
        return self.skills_dir is not None

    def is_target_enabled(self, target: str) -> bool:
        slug = _slugify_target(target)
        if slug in self.disabled_targets:
            return False
        if self.enabled_targets is None:
            return True
        return slug in self.enabled_targets

    def load(self, target: str) -> str:
        if not self.skills_dir:
            return ""

        slug = _slugify_target(target)
        if slug in self._cache:
            return self._cache[slug]

        skill_path = self.skills_dir / f"{slug}.md"
        if not skill_path.exists():
            self._cache[slug] = ""
            return ""

        content = skill_path.read_text(encoding="utf-8").strip()
        self._cache[slug] = content
        return content

    def available_targets(self, *, include_common: bool = False) -> List[str]:
        if not self.skills_dir:
            return ["common"] if include_common and self.is_target_enabled("common") else []

        targets: List[str] = []
        for path in sorted(self.skills_dir.glob("*.md")):
            slug = _slugify_target(path.stem)
            if slug == "readme":
                continue
            if slug == "common":
                continue
            if self.is_target_enabled(slug):
                targets.append(slug)
        if include_common and self.is_target_enabled("common"):
            return ["common", *targets]
        return targets

    def route_task_skills(
        self,
        task_content: str,
        additional_info: str = "",
        *,
        blackboard: Optional[Dict[str, Any]] = None,
        targets: Optional[Iterable[str]] = None,
    ) -> Dict[str, List[str]]:
        if not self.skills_dir:
            return {}

        blackboard = blackboard or {}
        target_list = [
            _slugify_target(target)
            for target in (targets or self.available_targets(include_common=False))
            if _slugify_target(target) != "common"
        ]
        cache_key = "||".join(
            [
                self.selection_tag,
                task_content or "",
                additional_info or "",
                str(blackboard.get("resolved_entities", [])),
                str(blackboard.get("official_domains", [])),
                str(blackboard.get("local_clues", [])),
                str(blackboard.get("search_stagnation_count", 0)),
                ",".join(target_list),
            ]
        )
        if cache_key in self._route_cache:
            return self._route_cache[cache_key]

        task_text = " ".join(
            part
            for part in (
                task_content,
                additional_info,
                " ".join(blackboard.get("resolved_entities", [])),
                " ".join(blackboard.get("official_domains", [])),
                " ".join(blackboard.get("local_clues", [])),
                " ".join(blackboard.get("failed_queries", [])[-2:]),
                " ".join(blackboard.get("active_mcp_tools", [])),
            )
            if part
        ).strip()

        has_local_media = _contains_any(
            task_text,
            (
                "local media",
                "local image",
                "local audio",
                "local video",
                "provided image",
                "provided audio",
                "provided video",
                "image path",
                "audio path",
                "video path",
                "/home/",
                ".jpg",
                ".jpeg",
                ".png",
                ".wav",
                ".mp3",
                ".mp4",
                ".pdf",
            ),
        )
        has_image_need = _contains_any(
            task_text,
            (
                "image",
                "screenshot",
                "frame",
                "contact sheet",
                "ocr",
                "visual",
                "chart",
                "graph",
                "poster",
                "photo",
                "picture",
                ".jpg",
                ".jpeg",
                ".png",
                ".webp",
            ),
        )
        has_audio_need = _contains_any(
            task_text,
            (
                "audio",
                "spoken",
                "speech",
                "transcript",
                "sound",
                "voice",
                "clip",
                ".wav",
                ".mp3",
                ".m4a",
                ".flac",
            ),
        )
        has_video_need = _contains_any(
            task_text,
            (
                "video",
                "frame",
                "contact sheet",
                "timestamp",
                "scene",
                ".mp4",
                ".mkv",
                ".avi",
                ".webm",
            ),
        )
        has_document_need = _contains_any(
            task_text,
            (
                "document",
                "pdf",
                "docx",
                "spreadsheet",
                "excel",
                "csv",
                "table",
                "json",
                "zip",
                "archive file",
                "report",
                ".pdf",
                ".docx",
                ".xlsx",
                ".xls",
                ".csv",
                ".json",
                ".zip",
            ),
        )
        has_web_need = _contains_any(
            task_text,
            (
                "search",
                "website",
                "official",
                "verify",
                "online",
                "web",
                "url",
                "archive",
                "wikipedia",
                "canonical domain",
            ),
        ) or bool(blackboard.get("resolved_entities")) or bool(blackboard.get("official_domains"))
        has_reasoning_need = _contains_any(
            task_text,
            (
                "aggregate",
                "aggregation",
                "arithmetic",
                "average",
                "business day",
                "compute",
                "calculate",
                "count",
                "date math",
                "deterministic",
                "difference",
                "distance",
                "bearing",
                "earliest possible date",
                "formula",
                "haversine",
                "mean",
                "median",
                "pandas",
                "post-process",
                "python",
                "round to",
                "sort",
                "sorting",
                "statistics",
                "sum",
                "unit conversion",
                "working day",
            ),
        )
        has_prior_evidence = any(
            bool(blackboard.get(key))
            for key in ("local_clues", "resolved_entities", "official_domains")
        )
        has_primary_media_extraction_need = (
            has_image_need or has_audio_need or has_video_need
        ) and not has_prior_evidence
        stagnation_count = int(blackboard.get("search_stagnation_count", 0) or 0)

        routes: Dict[str, List[str]] = {}
        for target in target_list:
            if not self.is_target_enabled(target):
                routes[target] = []
                continue

            active_targets: List[str] = []
            skill_text = self.load(target)
            score = _score_skill_text(skill_text, task_text)

            if target in {"planner", "coordinator", "answerer"}:
                active_targets.append(target)
            elif target == "web_agent":
                if has_web_need or score >= 2.0 or stagnation_count > 0:
                    active_targets.append(target)
            elif target == "image_visual_ocr_agent":
                if has_image_need or score >= 2.0:
                    active_targets.append(target)
            elif target == "audio_agent":
                if has_audio_need or score >= 2.0:
                    active_targets.append(target)
            elif target == "video_agent":
                if has_video_need or score >= 2.0:
                    active_targets.append(target)
            elif target == "document_table_agent":
                if (
                    has_document_need
                    or (has_local_media and not (has_image_need or has_audio_need or has_video_need))
                    or bool(blackboard.get("local_clues"))
                    or score >= 2.0
                ):
                    active_targets.append(target)
            elif target == "reasoning_coding_agent":
                if has_reasoning_need and not has_primary_media_extraction_need:
                    active_targets.append(target)
            elif score > 0:
                active_targets.append(target)

            if active_targets and self.is_target_enabled("common"):
                active_targets.insert(0, "common")
            routes[target] = active_targets

        self._route_cache[cache_key] = routes
        return routes

    def compose_prompt_for_routes(
        self,
        base_prompt: str,
        target: str,
        active_targets: Iterable[str],
    ) -> str:
        base_prompt = (base_prompt or "").strip()
        sections: List[str] = [base_prompt] if base_prompt else []
        skill_blocks = [
            self.load(active_target)
            for active_target in active_targets
            if self.load(active_target)
        ]

        if skill_blocks:
            sections.append("Additional operating skills:")
            sections.extend(skill_blocks)

        if self.emit_observability:
            active_display = ", ".join(active_targets) or "(none)"
            sections.append("Skill routing observability:")
            sections.append(f"- Skill selection tag: {self.selection_tag}")
            sections.append(f"- Runtime target: {_slugify_target(target)}")
            sections.append(f"- Active skill targets: {active_display}")

        return "\n\n".join(section for section in sections if section).strip()

    def describe_selection(
        self,
        target: str,
        *,
        include_common: bool = True,
    ) -> Dict[str, object]:
        active_targets: list[str] = []
        disabled_targets: list[str] = []

        if include_common:
            if self.is_target_enabled("common"):
                active_targets.append("common")
            else:
                disabled_targets.append("common")

        slug = _slugify_target(target)
        if self.is_target_enabled(slug):
            active_targets.append(slug)
        else:
            disabled_targets.append(slug)

        return {
            "selection_tag": self.selection_tag,
            "active_targets": active_targets,
            "disabled_targets": disabled_targets,
        }

    def render_selection_trace(
        self,
        target: str,
        *,
        include_common: bool = True,
    ) -> str:
        metadata = self.describe_selection(target, include_common=include_common)
        active_targets = ", ".join(metadata["active_targets"]) or "(none)"
        disabled_targets = ", ".join(metadata["disabled_targets"]) or "(none)"
        return "\n".join(
            [
                f"- Skill selection tag: {metadata['selection_tag']}",
                f"- Active skill targets: {active_targets}",
                f"- Disabled skill targets: {disabled_targets}",
            ]
        )

    def compose_prompt(
        self,
        base_prompt: str,
        target: str,
        *,
        include_common: bool = True,
    ) -> str:
        base_prompt = base_prompt.strip()
        sections: list[str] = [base_prompt]

        skill_blocks: list[str] = []
        if include_common:
            common = self.load("common") if self.is_target_enabled("common") else ""
            if common:
                skill_blocks.append(common)

        target_skill = self.load(target) if self.is_target_enabled(target) else ""
        if target_skill:
            skill_blocks.append(target_skill)

        if not skill_blocks and not self.emit_observability:
            return base_prompt

        if skill_blocks:
            sections.append("Additional operating skills:")
            sections.extend(skill_blocks)

        if self.emit_observability:
            sections.append("Skill routing observability:")
            sections.append(
                self.render_selection_trace(target, include_common=include_common)
            )
        return "\n\n".join(sections)


class SkillRoutingAgent:
    def __init__(
        self,
        model: BaseModelBackend,
        skill_manager: SkillManager,
        *,
        system_prompt: str = DEFAULT_SKILL_ROUTER_SYSTEM_PROMPT,
        targets: Optional[Iterable[str]] = None,
    ) -> None:
        self.skill_manager = skill_manager
        self.targets = tuple(
            _slugify_target(target)
            for target in (targets or RUNTIME_SKILL_TARGETS)
            if _slugify_target(target)
        )
        self.agent = ChatAgent(
            system_message=system_prompt,
            model=model,
            message_window_size=8,
            token_limit=getattr(model, "token_limit", None),
        )
        self._route_cache: Dict[str, Dict[str, List[str]]] = {}

    def _build_signature(
        self,
        task_content: str,
        additional_info: str,
        blackboard: Dict[str, Any],
        targets: List[str],
    ) -> str:
        signature_parts = [
            self.skill_manager.selection_tag,
            task_content or "",
            additional_info or "",
            str(blackboard.get("resolved_entities", [])),
            str(blackboard.get("official_domains", [])),
            str(blackboard.get("local_clues", [])),
            str(blackboard.get("failed_queries", [])[-2:]),
            str(blackboard.get("active_mcp_tools", [])),
            str(blackboard.get("search_stagnation_count", 0)),
            ",".join(targets),
        ]
        return "||".join(signature_parts)

    def _build_blackboard_summary(self, blackboard: Dict[str, Any]) -> str:
        lines: List[str] = []
        for key in (
            "resolved_entities",
            "official_domains",
            "local_clues",
            "failed_queries",
            "active_mcp_tools",
        ):
            value = blackboard.get(key, [])
            if value:
                if isinstance(value, list):
                    rendered = ", ".join(str(item) for item in value[-4:])
                else:
                    rendered = str(value)
                lines.append(f"- {key}: {rendered}")
        stagnation = blackboard.get("search_stagnation_count", 0)
        if stagnation:
            lines.append(f"- search_stagnation_count: {stagnation}")
        return "\n".join(lines) if lines else "- (no additional blackboard signals yet)"

    def _build_skill_catalog(self, targets: List[str]) -> str:
        catalog_parts: List[str] = []
        if self.skill_manager.is_target_enabled("common"):
            common_text = self.skill_manager.load("common")
            if common_text:
                catalog_parts.append(f"<skill name=\"common\">\n{common_text}\n</skill>")

        for target in targets:
            if not self.skill_manager.is_target_enabled(target):
                continue
            skill_text = self.skill_manager.load(target)
            if not skill_text:
                continue
            catalog_parts.append(f"<skill name=\"{target}\">\n{skill_text}\n</skill>")
        return "\n\n".join(catalog_parts)

    def _sanitize_routes(
        self,
        routes: Dict[str, List[str]],
        targets: List[str],
        *,
        fallback_routes: Dict[str, List[str]],
    ) -> Dict[str, List[str]]:
        sanitized: Dict[str, List[str]] = {}
        for target in targets:
            allowed = []
            if self.skill_manager.is_target_enabled("common"):
                allowed.append("common")
            if self.skill_manager.is_target_enabled(target):
                allowed.append(target)

            selected = []
            for item in routes.get(target, []):
                slug = _slugify_target(item)
                if slug in allowed and slug not in selected:
                    selected.append(slug)

            if not selected and target in {"planner", "coordinator", "answerer"}:
                selected = list(fallback_routes.get(target, []))

            sanitized[target] = selected
        return sanitized

    def route_task_skills(
        self,
        task_content: str,
        additional_info: str = "",
        *,
        blackboard: Optional[Dict[str, Any]] = None,
        targets: Optional[Iterable[str]] = None,
    ) -> Dict[str, List[str]]:
        blackboard = blackboard or {}
        target_list = [
            _slugify_target(target)
            for target in (targets or self.targets)
            if _slugify_target(target)
        ]
        fallback_routes = self.skill_manager.route_task_skills(
            task_content,
            additional_info,
            blackboard=blackboard,
            targets=target_list,
        )

        if not self.skill_manager.is_enabled():
            return fallback_routes

        signature = self._build_signature(
            task_content,
            additional_info,
            blackboard,
            target_list,
        )
        if signature in self._route_cache:
            return self._route_cache[signature]

        skill_catalog = self._build_skill_catalog(target_list)
        target_key_lines = "\n".join(f"- {target}" for target in target_list)
        prompt = f"""
Route runtime skills for the current sample.

<task>
{task_content}
</task>

<additional_info>
{additional_info}
</additional_info>

<blackboard>
{self._build_blackboard_summary(blackboard)}
</blackboard>

<targets>
{", ".join(target_list)}
</targets>

<skill_catalog>
{skill_catalog}
</skill_catalog>

Return a JSON object with these keys only:
- planner
- coordinator
- answerer
- web_agent
- image_visual_ocr_agent
- audio_agent
- video_agent
- document_table_agent
- reasoning_coding_agent
Required target keys for this call:
{target_key_lines}

Each value must be a list of zero, one, or two items chosen from:
- "common"
- the target's own name
        """.strip()

        try:
            self.agent.reset()
            response = self.agent.step(prompt, response_format=SkillRoutingDecision)
            decision = (
                getattr(response.msg, "parsed", None)
                if getattr(response.msg, "parsed", None) is not None
                else parse_structured_output(response.msg.content, SkillRoutingDecision)
            )
            routes = {
                target: list(getattr(decision, target, []))
                for target in target_list
            }
            sanitized = self._sanitize_routes(
                routes,
                target_list,
                fallback_routes=fallback_routes,
            )
        except Exception:
            sanitized = fallback_routes

        self._route_cache[signature] = sanitized
        return sanitized
