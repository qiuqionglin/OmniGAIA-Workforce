#!/usr/bin/env python3
"""Analyze skill ablation results from a directory of result JSONs."""

import argparse
import csv
import json
import re
import statistics
import string
import sys
import unicodedata
from pathlib import Path


def normalize_number_str(number_str: str) -> float:
    for char in ["$", "%", ","]:
        number_str = number_str.replace(char, "")
    return float(number_str)


def is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except Exception:
        return False


def normalize_str(value: str) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = value.encode("ascii", "ignore").decode("ascii")
    value = value.strip().lower()
    value = "".join(char for char in value if char not in string.punctuation)
    value = re.sub(r"\s+", " ", value)
    return value


def is_correct(pred: str, gold: str) -> bool:
    pred = pred or ""
    gold = gold or ""
    if is_float(gold):
        try:
            return normalize_number_str(pred) == float(gold)
        except Exception:
            return False
    return normalize_str(pred) == normalize_str(gold)


def _load_samples(path: Path) -> tuple[dict, list[dict]]:
    if path.is_dir():
        summary_path = path / "summary.json"
        summary = (
            json.loads(summary_path.read_text(encoding="utf-8"))
            if summary_path.exists()
            else {}
        )
        samples = [
            json.loads(item_path.read_text(encoding="utf-8"))
            for item_path in sorted(path.glob("*.json"))
            if item_path.name != "summary.json" and not item_path.name.endswith(".tmp")
        ]
        return summary, [item for item in samples if isinstance(item, dict)]
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return {}, payload
    if isinstance(payload, dict) and "items" in payload:
        return payload, []
    return {}, []


def summarize_run(path: Path) -> dict:
    summary, data = _load_samples(path)
    if summary:
        metadata = summary.get("metadata", {})
        return {
            "tag": metadata.get("skill_ablation_tag", path.stem),
            "total": summary.get("total", 0),
            "correct": summary.get("em_correct", 0),
            "accuracy": summary.get("em_accuracy", 0.0),
            "valid_run_rate": summary.get("valid_run_rate", 0.0),
            "tool_call_num": summary.get("tool_calls_total", 0),
            "median_latency": summary.get("median_latency_seconds", 0.0),
            "path": str(path),
        }

    total = len(data)
    correct = 0
    valid = 0
    tool_calls = 0
    latencies = []

    for item in data:
        pred = str(item.get("predicted_answer", ""))
        gold = str(item.get("answer", ""))
        ok = is_correct(pred, gold)
        correct += int(ok)
        if item.get("error") is None and pred:
            valid += 1
        tool_calls += item.get("tool_call_num", 0)
        lat = item.get("latency_seconds")
        if lat is not None:
            latencies.append(lat)

    tag = ""
    if data:
        sc = data[0].get("skill_config", {})
        tag = sc.get("skill_ablation_tag", path.stem)

    return {
        "tag": tag,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "valid_run_rate": valid / total if total else 0.0,
        "tool_call_num": tool_calls,
        "median_latency": round(statistics.median(latencies), 2) if latencies else 0.0,
        "path": str(path),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze skill ablation results.")
    parser.add_argument(
        "--dir",
        type=str,
        required=True,
        help="Directory containing ablation result JSONs.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Optional CSV output path.",
    )
    args = parser.parse_args()

    result_dir = Path(args.dir)
    if not result_dir.is_dir():
        print(f"Error: {result_dir} is not a directory", file=sys.stderr)
        sys.exit(1)

    run_paths = [
        path
        for path in sorted(result_dir.iterdir())
        if path.is_dir()
        or (path.suffix == ".json" and not path.name.endswith("_config.json"))
    ]
    if not run_paths:
        print(f"No JSON files found in {result_dir}", file=sys.stderr)
        sys.exit(1)

    rows = [summarize_run(path) for path in run_paths]
    rows.sort(key=lambda r: (r["tag"] == "all_enabled", r["tag"]), reverse=True)

    # Print table
    header = f"{'Tag':<30} {'Acc':>6} {'Valid':>6} {'Tools':>7} {'Lat':>7}"
    print("=" * len(header))
    print(header)
    print("=" * len(header))

    baseline_acc = None
    for r in rows:
        if r["tag"] == "all_enabled":
            baseline_acc = r["accuracy"]
        delta = ""
        if baseline_acc is not None and r["tag"] != "all_enabled":
            d = r["accuracy"] - baseline_acc
            delta = f"({d:+.3f})"
        print(
            f"{r['tag']:<30} {r['accuracy']:>6.3f} {r['valid_run_rate']:>6.3f} "
            f"{r['tool_call_num']:>7} {r['median_latency']:>7.1f}s {delta}"
        )

    print("=" * len(header))

    # CSV output
    if args.csv:
        csv_path = Path(args.csv)
        with csv_path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["tag", "total", "correct", "accuracy", "valid_run_rate", "tool_call_num", "median_latency"],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nCSV saved to {csv_path}")


if __name__ == "__main__":
    main()
