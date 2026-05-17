"""Build the 120-sample OmniGAIA subset used for OWL evaluation."""

from __future__ import annotations

import argparse
import json
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any


OWL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = OWL_ROOT.parent / "OmniGAIA" / "data" / "test_metadata.json"
DEFAULT_OUTPUT = OWL_ROOT / "config_base" / "omnigaia120.json"


SUBSET_BUCKETS: "OrderedDict[str, list[int]]" = OrderedDict(
    [
        ("image", [4, 9, 13, 20, 21, 22, 24, 25, 29, 32, 37, 38, 40, 44, 52, 55, 58, 67, 71, 79]),
        ("video", [0, 3, 6, 8, 12, 14, 23, 34, 35, 36, 48, 49, 50, 60, 72, 74, 75, 81, 82, 91]),
        ("audio", [1, 10, 15, 17, 18, 26, 27, 45, 47, 84, 54, 56, 57, 63, 73]),
        ("document_table", [7, 16, 28, 61, 70, 131, 132, 147, 168, 194, 206, 207, 243, 276, 334]),
        ("web_verification", [46, 68, 97, 99, 100, 101, 102, 106, 107, 109, 110, 111, 113, 117, 118, 121, 122, 130, 135, 139]),
        ("programmatic_calculation", [30, 31, 33, 41, 42, 43, 51, 59, 62, 64, 65, 76, 78, 80, 83]),
        ("multimodal_mixed", [86, 94, 119, 127, 145, 164, 184, 193, 222, 238, 239, 245, 249, 261, 292]),
    ]
)

EXPECTED_COUNTS = {
    "image": 20,
    "video": 20,
    "audio": 15,
    "document_table": 15,
    "web_verification": 20,
    "programmatic_calculation": 15,
    "multimodal_mixed": 15,
}

CATEGORY_NOTES = {
    "image": "Image-led samples where visual recognition/OCR is the primary local clue; audio may provide secondary context.",
    "video": "Single-video samples where video frame/audio inspection is the primary local clue.",
    "audio": "Audio-led samples where speech/commentary identification is the primary local clue; images provide secondary context.",
    "document_table": "Samples that require extracting or verifying information from PDF, report, table, dataset, or similar document-like web sources.",
    "web_verification": "Samples emphasizing external web or page verification, with little or no deterministic code requirement.",
    "programmatic_calculation": "Samples emphasizing deterministic calculation, date arithmetic, geometry, ratios, or formula execution.",
    "multimodal_mixed": "Samples requiring integration across several local media inputs and external evidence.",
}


def _load_metadata(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def _media_types(item: dict[str, Any]) -> list[str]:
    return [str(media.get("type", "")) for media in item.get("omni_modal_input") or []]


def _validate(
    metadata: list[dict[str, Any]],
    metadata_path: Path,
    buckets: "OrderedDict[str, list[int]]",
) -> None:
    all_indices = [idx for indices in buckets.values() for idx in indices]
    duplicate_indices = sorted(
        idx for idx, count in Counter(all_indices).items() if count > 1
    )
    if duplicate_indices:
        raise ValueError(f"Duplicate sample indices: {duplicate_indices}")
    if len(all_indices) != 120:
        raise ValueError(f"Expected 120 samples, got {len(all_indices)}")

    for bucket, expected_count in EXPECTED_COUNTS.items():
        actual_count = len(buckets.get(bucket, []))
        if actual_count != expected_count:
            raise ValueError(
                f"Bucket {bucket!r} expected {expected_count}, got {actual_count}"
            )

    out_of_range = [idx for idx in all_indices if idx < 0 or idx >= len(metadata)]
    if out_of_range:
        raise ValueError(f"Out-of-range sample indices: {out_of_range}")

    data_root = metadata_path.parent
    missing_media: list[tuple[int, Any, str]] = []
    for idx in all_indices:
        item = metadata[idx]
        for media in item.get("omni_modal_input") or []:
            media_path = data_root / str(media.get("path", ""))
            if not media_path.exists():
                missing_media.append((idx, item.get("id"), str(media.get("path"))))
    if missing_media:
        raise FileNotFoundError(f"Missing selected media files: {missing_media[:10]}")


def build_config(metadata_path: Path) -> dict[str, Any]:
    metadata = _load_metadata(metadata_path)
    _validate(metadata, metadata_path, SUBSET_BUCKETS)

    all_indices = [idx for indices in SUBSET_BUCKETS.values() for idx in indices]
    selection: list[dict[str, Any]] = []
    for bucket, indices in SUBSET_BUCKETS.items():
        for idx in indices:
            item = metadata[idx]
            selection.append(
                {
                    "idx": idx,
                    "id": item.get("id"),
                    "subset_category": bucket,
                    "level": item.get("Level"),
                    "benchmark_category": item.get("category"),
                    "task_type": item.get("task_type"),
                    "media_types": _media_types(item),
                    "required_external_tools": item.get("required_external_tools") or [],
                }
            )

    selected_items = [metadata[idx] for idx in all_indices]
    return {
        "name": "omnigaia120",
        "description": "120-sample OmniGAIA subset for OWL runs, grouped by the requested task-evidence buckets.",
        "metadata_file": str(metadata_path),
        "indices": all_indices,
        "categories": SUBSET_BUCKETS,
        "category_counts": {bucket: len(indices) for bucket, indices in SUBSET_BUCKETS.items()},
        "category_notes": CATEGORY_NOTES,
        "selection": selection,
        "summary": {
            "total": len(all_indices),
            "levels": dict(Counter(item.get("Level") for item in selected_items)),
            "benchmark_categories": dict(
                Counter(item.get("category") for item in selected_items)
            ),
            "task_types": dict(Counter(item.get("task_type") for item in selected_items)),
        },
        "run_hint": (
            "python -u run_omnigaia_workforce.py --eval_set omnigaia120 "
            "--api_config config_base/model_api_config.local.json --skills_dir skills "
            "--mcp_config config_base/mcp_servers.omnigaia.json --output_path "
            "results/omnigaia/omnigaia120_<tag>"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    metadata_path = args.metadata.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    config = build_config(metadata_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote {output_path}")
    print(json.dumps(config["category_counts"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
