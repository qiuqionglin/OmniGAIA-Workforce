#!/usr/bin/env python3
"""Run a stdio MCP server while keeping stdout JSON-RPC clean.

Some third-party stdio MCP servers print ordinary logs to stdout. The MCP
client expects stdout to contain newline-delimited JSON-RPC messages only, so
those logs trigger noisy parse errors. This wrapper proxies stdin to the child
server, forwards only valid JSON-RPC objects from child stdout to stdout, and
redirects every non-protocol stdout line to stderr.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
from typing import Sequence


def _is_jsonrpc_line(raw_line: bytes) -> bool:
    text = raw_line.decode("utf-8", errors="replace").strip()
    if not text:
        return False
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return False
    if not isinstance(payload, dict):
        return False
    if payload.get("jsonrpc") != "2.0":
        return False
    return any(key in payload for key in ("id", "method", "result", "error"))


def _pump_stdin(child: subprocess.Popen[bytes]) -> None:
    assert child.stdin is not None
    stdin_fd = sys.stdin.buffer.fileno()
    try:
        while True:
            chunk = os.read(stdin_fd, 65536)
            if not chunk:
                break
            child.stdin.write(chunk)
            child.stdin.flush()
    except BrokenPipeError:
        pass
    finally:
        try:
            child.stdin.close()
        except Exception:
            pass


def _pump_filtered_stdout(child: subprocess.Popen[bytes]) -> None:
    assert child.stdout is not None
    for raw_line in iter(child.stdout.readline, b""):
        if _is_jsonrpc_line(raw_line):
            sys.stdout.buffer.write(raw_line)
            sys.stdout.buffer.flush()
        else:
            sys.stderr.buffer.write(raw_line)
            sys.stderr.buffer.flush()


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("NO_COLOR", "1")
    env.setdefault("FORCE_COLOR", "0")
    env.setdefault("CI", "1")
    return env


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Filter a stdio MCP server stdout stream to JSON-RPC only.",
    )
    parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="Command to run after an optional '--' separator.",
    )
    args = parser.parse_args(argv)
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("missing child MCP server command")

    child = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        env=_build_env(),
        bufsize=0,
    )
    stdin_thread = threading.Thread(target=_pump_stdin, args=(child,), daemon=True)
    stdin_thread.start()
    try:
        _pump_filtered_stdout(child)
    finally:
        return_code = child.wait()
        stdin_thread.join(timeout=0.2)
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
