#!/usr/bin/env python3
"""Compare baseline and optimized OWL OmniGAIA rollout results."""

from __future__ import annotations

import argparse
from typing import Any

from analyze_results import load_results, summarize_samples


METRICS = [
    "em_accuracy",
    "llm_equal_accuracy",
    "valid_run_rate",
    "tool_calls_total",
    "median_latency_seconds",
]


def _summary(path: str) -> dict[str, Any]:
    summary, samples = load_results(path)
    if not summary and samples:
        return summarize_samples(samples)
    return summary


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two OWL result dirs.")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--optimized", required=True)
    args = parser.parse_args()

    baseline = _summary(args.baseline)
    optimized = _summary(args.optimized)

    print("Metric comparison:")
    for metric in METRICS:
        base_value = baseline.get(metric, 0)
        opt_value = optimized.get(metric, 0)
        try:
            delta = opt_value - base_value
        except Exception:
            delta = 0
        sign = "+" if isinstance(delta, (int, float)) and delta >= 0 else ""
        print()
        print(f"{metric}:")
        print(f"  baseline: {_fmt(base_value)}")
        print(f"  optimized: {_fmt(opt_value)}")
        print(f"  delta: {sign}{_fmt(delta)}")

    print()
    print(f"baseline invalid_reason_counts: {baseline.get('invalid_reason_counts', {})}")
    print(f"optimized invalid_reason_counts: {optimized.get('invalid_reason_counts', {})}")


if __name__ == "__main__":
    main()
