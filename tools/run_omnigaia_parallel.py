#!/usr/bin/env python3
"""Launch OmniGAIA samples as parallel OWL shards and aggregate results."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from collections import Counter
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any


OWL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVAL_CONFIG = OWL_ROOT / "config_base" / "omnigaia120.json"
DEFAULT_API_CONFIG = OWL_ROOT / "config_base" / "model_api_config.local.json"
DEFAULT_MCP_CONFIG = OWL_ROOT / "config_base" / "mcp_servers.omnigaia.json"
DEFAULT_OUTPUT_ROOT = OWL_ROOT / "results" / "omnigaia"
DEFAULT_LOG_DIR = OWL_ROOT / "logs"
DEFAULT_PYTHON = Path(os.environ.get("OWL_PYTHON", sys.executable))


def _now_for_name() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _split_round_robin(indices: list[int], workers: int) -> list[list[int]]:
    shards: list[list[int]] = [[] for _ in range(workers)]
    for offset, idx in enumerate(indices):
        shards[offset % workers].append(idx)
    return [shard for shard in shards if shard]


def _select_batch(
    eval_config: dict[str, Any],
    *,
    batch_id: int | None,
    batch_size: int,
) -> tuple[list[int], list[dict[str, Any]], int, int]:
    all_indices = [int(idx) for idx in eval_config["indices"]]
    selection = eval_config.get("selection", [])
    all_selection = selection if isinstance(selection, list) else []
    if batch_id is None:
        return all_indices, all_selection, 0, len(all_indices)
    if batch_id < 1:
        raise ValueError("--batch_id must be between 1 and 4 for the 120-sample run")
    if batch_size < 1:
        raise ValueError("--batch_size must be positive")

    start = (batch_id - 1) * batch_size
    end = min(start + batch_size, len(all_indices))
    if start >= len(all_indices):
        raise ValueError(
            f"--batch_id {batch_id} starts at {start}, beyond {len(all_indices)} samples"
        )
    sliced_selection = (
        all_selection[start:end] if len(all_selection) == len(all_indices) else []
    )
    return all_indices[start:end], sliced_selection, start, end


def _replace_arg_value(args: list[str], flag: str, value: str) -> None:
    try:
        idx = args.index(flag)
    except ValueError:
        return
    if idx + 1 < len(args):
        args[idx + 1] = value


def _rewrite_mcp_config(base_config: Path, shard_tmp: Path, output_path: Path) -> None:
    config = deepcopy(_load_json(base_config))

    for section in ("mcpServers", "mcpWebServers"):
        servers = config.get(section, {})
        if not isinstance(servers, dict):
            continue
        for name, server in servers.items():
            if not isinstance(server, dict):
                continue
            if "cache_dir" in server:
                server["cache_dir"] = str(shard_tmp / "mcp_cache" / name)
            args = server.get("args")
            if isinstance(args, list) and name == "omnigaia_media_helper":
                _replace_arg_value(args, "--output-dir", str(shard_tmp / "mcp_media"))

    _write_json(output_path, config)


def _safe_load_sample(path: Path) -> dict[str, Any] | None:
    if path.name in {"summary.json", "manifest.json"} or path.name.endswith(".tmp"):
        return None
    if path.name.endswith(".trace.json"):
        return None
    try:
        payload = _load_json(path)
    except Exception:
        return None
    return payload if isinstance(payload, dict) else None


def _copy_shard_samples(run_dir: Path, shard_dirs: list[Path]) -> list[dict[str, Any]]:
    samples: dict[str, dict[str, Any]] = {}
    for shard_dir in shard_dirs:
        if not shard_dir.exists():
            continue
        for path in sorted(shard_dir.glob("*.json")):
            payload = _safe_load_sample(path)
            if payload is None:
                continue
            sample_id = str(payload.get("sample_id") or path.stem)
            payload.setdefault("sample_id", sample_id)
            samples[sample_id] = payload
            target = run_dir / f"{sample_id}.json"
            _write_json(target, payload)
    return [samples[key] for key in sorted(samples, key=lambda value: (0, int(value)) if value.isdigit() else (1, value))]


def _search_used(value: Any) -> int:
    if isinstance(value, dict):
        return int(value.get("used", 0) or 0)
    return int(value or 0)


def _summarize(
    run_dir: Path,
    manifest: dict[str, Any],
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    expected_ids = {str(sample_id) for sample_id in manifest.get("sample_ids", [])}
    observed_ids = {str(item.get("sample_id", "")) for item in samples}
    total_ids = expected_ids | observed_ids
    total = len(total_ids)
    latencies = [
        float(item.get("latency_seconds"))
        for item in samples
        if item.get("latency_seconds") is not None
    ]
    completed = sum(1 for item in samples if item.get("run_status") == "completed")
    running = sum(1 for item in samples if item.get("run_status") == "running")
    errors = sum(1 for item in samples if item.get("error"))
    valid = sum(
        1
        for item in samples
        if item.get("error") is None and bool(item.get("valid_run"))
    )
    em_correct = sum(1 for item in samples if (item.get("em_score", 0) or 0) > 0)
    llm_equal_correct = sum(1 for item in samples if (item.get("llm_equal", 0) or 0) > 0)
    invalid_counts = Counter(
        str(item.get("invalid_reason") or "")
        for item in samples
        if item.get("invalid_reason")
    )
    worker_totals: Counter[str] = Counter()
    for item in samples:
        worker_calls = item.get("worker_calls") or {}
        if isinstance(worker_calls, dict):
            for worker, count in worker_calls.items():
                worker_totals[str(worker)] += int(count or 0)

    summary_items = []
    for item in samples:
        summary_items.append(
            {
                "sample_id": str(item.get("sample_id", "")),
                "status": item.get("run_status", ""),
                "valid_run": bool(item.get("valid_run", False)),
                "em_score": item.get("em_score", 0),
                "llm_equal": item.get("llm_equal", 0),
                "latency_seconds": item.get("latency_seconds"),
                "predicted_answer": item.get("predicted_answer", ""),
                "answer": item.get("answer", ""),
                "invalid_reason": item.get("invalid_reason", ""),
                "error": item.get("error"),
            }
        )

    return {
        "metadata": {
            "parallel_runner": str(Path(__file__).resolve()),
            "run_name": manifest.get("name"),
            "eval_config": manifest.get("eval_config"),
            "worker_count": manifest.get("worker_count"),
            "started_at": manifest.get("started_at"),
            "updated_at": _now_iso(),
            "output_path": str(run_dir),
            "sample_ids": manifest.get("sample_ids", []),
            "batch_id": manifest.get("batch_id"),
            "batch_size": manifest.get("batch_size"),
            "batch_start": manifest.get("batch_start"),
            "batch_end": manifest.get("batch_end"),
            "shards": manifest.get("shards", []),
        },
        "total": total,
        "completed": completed,
        "running": running,
        "valid": valid,
        "valid_run_rate": valid / total if total else 0.0,
        "errors": errors,
        "em_correct": em_correct,
        "llm_equal_correct": llm_equal_correct,
        "em_accuracy": em_correct / total if total else 0.0,
        "llm_equal_accuracy": llm_equal_correct / total if total else 0.0,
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
        "tool_cache_misses": sum(item.get("tool_cache_misses", 0) or 0 for item in samples),
        "items": summary_items,
    }


def _command_for_shard(
    args: argparse.Namespace,
    shard_indices: list[int],
    shard_output: Path,
    shard_mcp_config: Path,
    shard_tmp: Path,
) -> list[str]:
    cmd = [
        str(args.python),
        "-u",
        "run_omnigaia_workforce.py",
        "--idx",
        ",".join(str(idx) for idx in shard_indices),
        "--api_config",
        str(args.api_config),
        "--skills_dir",
        "skills",
        "--mcp_config",
        str(shard_mcp_config),
        "--output_path",
        str(shard_output),
        "--eval_max_tokens",
        str(args.eval_max_tokens),
        "--verifier_mode",
        args.verifier_mode,
        "--max_replanning_tries",
        str(args.max_replanning_tries),
        "--tool_cache_dir",
        str(shard_tmp / "tool_cache"),
        "--result_detail_mode",
        args.result_detail_mode,
    ]
    if args.enable_budget_router:
        cmd.extend(["--enable_budget_router", "--budget_mode", args.budget_mode])
    if args.enable_tool_cache:
        cmd.append("--enable_tool_cache")
    if args.enable_evidence_memory:
        cmd.extend(["--enable_evidence_memory", "--evidence_topk", str(args.evidence_topk)])
    if args.emit_skill_observability:
        cmd.append("--emit_skill_observability")
    if args.dry_run:
        cmd.append("--dry_run")
    if args.skip_web_preflight:
        cmd.append("--skip_web_preflight")
    return cmd


def _read_manifest(path: Path) -> dict[str, Any]:
    return _load_json(path) if path.exists() else {}


def _update_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest["updated_at"] = _now_iso()
    _write_json(path, manifest)


def launch(args: argparse.Namespace) -> int:
    eval_config = _load_json(args.eval_config)
    indices, selected_selection, batch_start, batch_end = _select_batch(
        eval_config,
        batch_id=args.batch_id,
        batch_size=args.batch_size,
    )
    workers = max(1, min(int(args.workers), len(indices)))
    shards = _split_round_robin(indices, workers)
    if args.name:
        name = args.name
    elif args.batch_id is not None:
        name = f"omnigaia120_batch{args.batch_id}_w{workers}_{_now_for_name()}"
    else:
        name = f"omnigaia120_parallel_w{workers}_{_now_for_name()}"

    run_dir = args.output_root / name
    shard_root = run_dir / "shards"
    tmp_root = OWL_ROOT / "tmp" / "parallel_runs" / name
    log_root = args.log_dir / name
    manifest_path = run_dir / "manifest.json"

    if run_dir.exists() and not args.force:
        raise FileExistsError(f"Run directory already exists: {run_dir}. Use --force.")
    if args.force:
        shutil.rmtree(run_dir, ignore_errors=True)
        shutil.rmtree(log_root, ignore_errors=True)
        shutil.rmtree(tmp_root, ignore_errors=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    shard_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    if selected_selection:
        sample_ids = [str(item.get("id")) for item in selected_selection]
    else:
        sample_ids = [str(idx) for idx in indices]
    manifest: dict[str, Any] = {
        "name": name,
        "eval_config": str(args.eval_config),
        "worker_count": len(shards),
        "started_at": _now_iso(),
        "status": "running",
        "sample_ids": sample_ids,
        "indices": indices,
        "source_total": len(eval_config.get("indices", [])),
        "batch_id": args.batch_id,
        "batch_size": args.batch_size,
        "batch_start": batch_start,
        "batch_end": batch_end,
        "shards": [],
    }

    env = os.environ.copy()
    env["PATH"] = f"{Path(args.python).parent}:{env.get('PATH', '')}"
    env.setdefault("HTTP_PROXY", os.environ.get("HTTP_PROXY", ""))
    env.setdefault("HTTPS_PROXY", os.environ.get("HTTPS_PROXY", ""))
    env.setdefault("NO_PROXY", os.environ.get("NO_PROXY", "localhost,127.0.0.1"))
    env.setdefault("OWL_ENABLE_BROWSER_TOOLKIT", "0")

    processes: list[tuple[subprocess.Popen[bytes], Path]] = []
    for shard_id, shard_indices in enumerate(shards):
        shard_name = f"shard_{shard_id:02d}"
        shard_tmp = tmp_root / shard_name
        shard_output = shard_root / shard_name
        shard_mcp_config = shard_tmp / "mcp_servers.json"
        shard_log = log_root / f"{shard_name}.log"
        _rewrite_mcp_config(args.mcp_config, shard_tmp, shard_mcp_config)
        cmd = _command_for_shard(args, shard_indices, shard_output, shard_mcp_config, shard_tmp)
        log_fh = shard_log.open("ab")
        log_fh.write(f"[parallel] start {_now_iso()} {shard_name} indices={shard_indices}\n".encode())
        log_fh.flush()
        shard_env = env.copy()
        shard_env["OWL_BROWSER_CACHE_DIR"] = str(shard_tmp / "browser")
        process = subprocess.Popen(
            cmd,
            cwd=OWL_ROOT,
            env=shard_env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        log_fh.close()
        processes.append((process, shard_log))
        manifest["shards"].append(
            {
                "name": shard_name,
                "pid": process.pid,
                "indices": shard_indices,
                "output_path": str(shard_output),
                "log": str(shard_log),
                "mcp_config": str(shard_mcp_config),
                "status": "running",
                "returncode": None,
            }
        )

    _update_manifest(manifest_path, manifest)
    print(f"[parallel] launched {len(shards)} shards for {len(indices)} samples")
    print(f"[parallel] run_dir={run_dir}")
    print(f"[parallel] manifest={manifest_path}")
    for shard in manifest["shards"]:
        print(
            f"[parallel] {shard['name']} pid={shard['pid']} "
            f"n={len(shard['indices'])} log={shard['log']}"
        )
    sys.stdout.flush()

    stop_requested = False
    stop_signum = None

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested, stop_signum
        stop_requested = True
        stop_signum = signum

    signal.signal(signal.SIGTERM, _handle_stop)
    signal.signal(signal.SIGINT, _handle_stop)

    while True:
        all_done = True
        for shard, (process, _) in zip(manifest["shards"], processes):
            returncode = process.poll()
            if returncode is None:
                all_done = False
                shard["status"] = "running"
            else:
                shard["status"] = "completed" if returncode == 0 else "failed"
                shard["returncode"] = returncode
        if stop_requested and stop_signum is not None:
            manifest["status"] = f"stopping: signal {stop_signum}"
            _update_manifest(manifest_path, manifest)
            for process, _ in processes:
                if process.poll() is None:
                    process.terminate()
            stop_signum = None

        shard_dirs = [Path(shard["output_path"]) for shard in manifest["shards"]]
        samples = _copy_shard_samples(run_dir, shard_dirs)
        summary = _summarize(run_dir, manifest, samples)
        _write_json(run_dir / "summary.json", summary)
        _update_manifest(manifest_path, manifest)
        print(
            f"[parallel] {_now_iso()} completed={summary['completed']}/"
            f"{summary['total']} running_samples={summary['running']} "
            f"valid={summary['valid']} shards_done="
            f"{sum(1 for shard in manifest['shards'] if shard['status'] != 'running')}/"
            f"{len(manifest['shards'])}"
        )
        sys.stdout.flush()

        if all_done or stop_requested:
            break
        time.sleep(args.poll_seconds)

    for process, _ in processes:
        if process.poll() is None:
            process.kill()

    final_samples = _copy_shard_samples(run_dir, [Path(shard["output_path"]) for shard in manifest["shards"]])
    final_summary = _summarize(run_dir, manifest, final_samples)
    failed = [shard for shard in manifest["shards"] if shard.get("returncode") not in (0, None)]
    manifest["status"] = "failed" if failed else "completed"
    manifest["finished_at"] = _now_iso()
    _write_json(run_dir / "summary.json", final_summary)
    _update_manifest(manifest_path, manifest)
    return 1 if failed else 0


def aggregate_only(args: argparse.Namespace) -> int:
    run_dir = args.run_dir
    manifest_path = run_dir / "manifest.json"
    manifest = _read_manifest(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    shard_dirs = [Path(shard["output_path"]) for shard in manifest.get("shards", [])]
    samples = _copy_shard_samples(run_dir, shard_dirs)
    summary = _summarize(run_dir, manifest, samples)
    _write_json(run_dir / "summary.json", summary)
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_config", type=Path, default=DEFAULT_EVAL_CONFIG)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch_id", type=int, choices=[1, 2, 3, 4], default=None)
    parser.add_argument("--batch_size", type=int, default=30)
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--log_dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable))
    parser.add_argument("--api_config", type=Path, default=DEFAULT_API_CONFIG)
    parser.add_argument("--mcp_config", type=Path, default=DEFAULT_MCP_CONFIG)
    parser.add_argument("--poll_seconds", type=int, default=60)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--enable_budget_router", action="store_true", default=True)
    parser.add_argument("--budget_mode", choices=["heuristic", "off"], default="heuristic")
    parser.add_argument("--enable_tool_cache", action="store_true", default=True)
    parser.add_argument("--enable_evidence_memory", action="store_true", default=True)
    parser.add_argument("--evidence_topk", type=int, default=8)
    parser.add_argument("--emit_skill_observability", action="store_true", default=True)
    parser.add_argument("--verifier_mode", choices=["rule", "llm", "off"], default="llm")
    parser.add_argument("--eval_max_tokens", type=int, default=4096)
    parser.add_argument("--max_replanning_tries", type=int, default=1)
    parser.add_argument("--result_detail_mode", choices=["compact", "full"], default="compact")
    parser.add_argument(
        "--skip_web_preflight",
        action="store_true",
        help="Pass through to run_omnigaia_workforce.py to skip web/proxy preflight.",
    )
    parser.add_argument("--aggregate_only", action="store_true")
    parser.add_argument("--run_dir", type=Path, default=None)
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    args.eval_config = args.eval_config.expanduser().resolve()
    args.output_root = args.output_root.expanduser().resolve()
    args.log_dir = args.log_dir.expanduser().resolve()
    args.python = args.python.expanduser().resolve()
    args.api_config = args.api_config.expanduser().resolve()
    args.mcp_config = args.mcp_config.expanduser().resolve()
    if args.run_dir is not None:
        args.run_dir = args.run_dir.expanduser().resolve()

    if args.aggregate_only:
        if args.run_dir is None:
            parser.error("--run_dir is required with --aggregate_only")
        raise SystemExit(aggregate_only(args))
    raise SystemExit(launch(args))


if __name__ == "__main__":
    main()
