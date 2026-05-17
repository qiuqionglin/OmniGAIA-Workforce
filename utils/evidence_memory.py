"""Non-training structured evidence memory for multi-agent inference."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class EvidenceNode:
    task_id: str
    source: str
    modality: str
    claim: str
    confidence: float = 0.5
    ref: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if not data["timestamp"]:
            data["timestamp"] = time.time()
        return data


class EvidenceMemory:
    def __init__(self):
        self.nodes: list[EvidenceNode] = []

    def clear(self) -> None:
        self.nodes.clear()

    def add(self, node: EvidenceNode) -> None:
        for existing in self.nodes:
            if (
                existing.source == node.source
                and existing.claim == node.claim
                and existing.ref == node.ref
            ):
                return
        self.nodes.append(node)

    def add_claim(
        self,
        task_id: str,
        source: str,
        modality: str,
        claim: str,
        confidence: float = 0.5,
        ref: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not claim or not claim.strip():
            return
        self.add(
            EvidenceNode(
                task_id=task_id,
                source=source,
                modality=modality,
                claim=claim.strip(),
                confidence=confidence,
                ref=ref,
                timestamp=time.time(),
                metadata=metadata or {},
            )
        )

    def retrieve(
        self,
        query: str,
        modality: str | None = None,
        topk: int = 5,
    ) -> list[EvidenceNode]:
        query_terms = self._tokenize(query)
        scored: list[tuple[float, EvidenceNode]] = []
        for node in self.nodes:
            if modality and node.modality != modality:
                continue
            node_terms = self._tokenize(node.claim)
            overlap = len(query_terms & node_terms)
            score = overlap + float(node.confidence)
            if score > 0:
                scored.append((score, node))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [node for _, node in scored[:topk]]

    def summarize(self, query: str | None = None, topk: int = 8) -> str:
        nodes = self.retrieve(query, topk=topk) if query else self.nodes[:topk]
        lines = []
        for idx, node in enumerate(nodes, start=1):
            ref = f" ({node.ref})" if node.ref else ""
            lines.append(f"[{idx}] {node.claim}{ref}")
        return "\n".join(lines)

    def to_list(self) -> list[dict[str, Any]]:
        return [node.to_dict() for node in self.nodes]

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return set(re.findall(r"[A-Za-z0-9一-鿿]+", str(text or "").lower()))
