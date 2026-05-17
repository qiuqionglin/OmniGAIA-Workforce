#!/usr/bin/env python3
"""Run a Python MCP server from an isolated, auto-managed virtualenv."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import venv
from pathlib import Path


def _run(command: list[str]) -> None:
    subprocess.run(
        command,
        check=True,
        stdout=sys.stderr,
        stderr=sys.stderr,
        text=True,
    )


def _ensure_venv(venv_dir: Path, packages: list[str]) -> Path:
    python_path = venv_dir / "bin" / "python"
    if not python_path.exists():
        venv.EnvBuilder(with_pip=True, clear=False).create(venv_dir)
    marker = venv_dir / ".installed-packages"
    desired = "\n".join(packages) + "\n"
    if not marker.exists() or marker.read_text(encoding="utf-8") != desired:
        _run([str(python_path), "-m", "pip", "install", "--upgrade", "pip"])
        _run([str(python_path), "-m", "pip", "install", *packages])
        marker.write_text(desired, encoding="utf-8")
    return python_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--venv-dir", required=True)
    parser.add_argument("--package", action="append", required=True)
    parser.add_argument("--command", required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    parsed = parser.parse_args()

    venv_dir = Path(parsed.venv_dir).expanduser().resolve()
    venv_dir.parent.mkdir(parents=True, exist_ok=True)
    _ensure_venv(venv_dir, parsed.package)

    command_path = venv_dir / "bin" / parsed.command
    if command_path.exists():
        executable = str(command_path)
        argv = [executable, *parsed.args]
    else:
        executable = str(venv_dir / "bin" / "python")
        argv = [executable, "-m", parsed.command, *parsed.args]

    os.execv(executable, argv)


if __name__ == "__main__":
    main()
