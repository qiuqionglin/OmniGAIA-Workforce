#!/usr/bin/env python3
"""Analyze OWL OmniGAIA rollout results."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sample_files(results_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in results_dir.glob("*.json")
        if path.name != "summary.json" and not path.name.endswith(".tmp")
    )


def load_results(path: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    root = Path(path)
    if root.is_dir():
        summary_path = root / "summary.json"
        summary = _load_json(summary_path) if summary_path.exists() else {}
        samples = [
            item
            for item in (_load_json(sample_path) for sample_path in _sample_files(root))
            if isinstance(item, dict)
        ]
        return summary, samples

    payload = _load_json(root)
    if isinstance(payload, list):
        return summarize_samples(payload), payload
    if isinstance(payload, dict) and "items" in payload:
        return payload, []
    raise ValueError(f"Unsupported results format: {root}")


def _search_used(value: Any) -> int:
    if isinstance(value, dict):
        return int(value.get("used", 0) or 0)
    return int(value or 0)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(samples)
    valid = sum(
        1
        for item in samples
        if item.get("error") is None and (item.get("valid_run") or item.get("predicted_answer"))
    )
    latencies = [
        float(item.get("latency_seconds"))
        for item in samples
        if item.get("latency_seconds") is not None
    ]
    invalid_counts = Counter(
        str(item.get("invalid_reason") or "")
        for item in samples
        if item.get("invalid_reason")
    )
    worker_totals: Counter[str] = Counter()
    for item in samples:
        for worker, count in (item.get("worker_calls") or {}).items():
            worker_totals[str(worker)] += int(count or 0)

    return {
        "total": total,
        "completed": total,
        "valid_run_rate": valid / total if total else 0.0,
        "em_accuracy": sum(item.get("em_score", 0) or 0 for item in samples) / total
        if total
        else 0.0,
        "llm_equal_accuracy": sum(item.get("llm_equal", 0) or 0 for item in samples)
        / total
        if total
        else 0.0,
        "tool_calls_total": sum(
            item.get("tool_calls_total", item.get("tool_call_num", 0)) or 0
            for item in samples
        ),
        "search_budget_used_total": sum(
            _search_used(item.get("search_budget_used", 0)) for item in samples
        ),
        "median_latency_seconds": statistics.median(latencies) if latencies else 0.0,
        "invalid_reason_counts": dict(invalid_counts),
        "worker_call_totals": dict(worker_totals),
        "tool_cache_hits": sum(item.get("tool_cache_hits", 0) or 0 for item in samples),
        "tool_cache_misses": sum(
            item.get("tool_cache_misses", 0) or 0 for item in samples
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze OWL rollout results.")
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()

    summary, samples = load_results(args.results_dir)
    if samples and not summary:
        summary = summarize_samples(samples)

    keys = [
        "total",
        "completed",
        "valid_run_rate",
        "em_accuracy",
        "llm_equal_accuracy",
        "tool_calls_total",
        "search_budget_used_total",
        "median_latency_seconds",
        "tool_cache_hits",
        "tool_cache_misses",
    ]
    print("Result summary:")
    for key in keys:
        if key in summary:
            print(f"{key}: {summary[key]}")
    print(f"invalid_reason_counts: {summary.get('invalid_reason_counts', {})}")
    print(f"worker_call_totals: {summary.get('worker_call_totals', {})}")


if __name__ == "__main__":
    main()
