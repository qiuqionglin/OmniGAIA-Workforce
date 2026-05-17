"""OWL MCP Gradio 中文演示台

单文件 Gradio 应用，展示 OmniGAIA 多模态基准的精选样例运行结果。
两栏布局：左侧控制面板，右侧标签页展示过程/任务/结果/配置。

运行方式:
    conda activate owl
    python owl_mcp_webapp_zh.py --server-name 127.0.0.1 --server-port 7860
"""

import argparse
import html
import json
import os
import re
import signal
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import gradio as gr

CURRENT_DIR = Path(__file__).resolve().parent
UTILS_DIR = CURRENT_DIR / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from omnigaia_demo import (
    DemoRunState,
    DemoTask,
    DemoTrace,
    load_demo_tasks,
    load_result_snapshot,
    load_task_detail,
    render_media_panel,
    render_result_panel,
)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_LOG_MAX_LINES = 300

_run_state: Optional[DemoRunState] = None
_log_buffer: deque = deque(maxlen=2000)
_subprocess: Optional[subprocess.Popen] = None
_lock = threading.Lock()

# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
_MCP_CONFIG_PATH = CURRENT_DIR / "config" / "mcp_servers.omnigaia.json"
_DEFAULT_MODEL = "Qwen3-Omni-30B-A3B-Instruct"
_DEFAULT_API_BASE = "http://localhost:8901/v1"
_DEFAULT_OUTPUT_DIR = CURRENT_DIR / "results" / "demo_runs"
_UPLOAD_SUFFIX_TO_MEDIA = {
    ".jpg": "image",
    ".jpeg": "image",
    ".png": "image",
    ".bmp": "image",
    ".webp": "image",
    ".gif": "image",
    ".mp3": "audio",
    ".wav": "audio",
    ".flac": "audio",
    ".m4a": "audio",
    ".ogg": "audio",
    ".mp4": "video",
    ".mov": "video",
    ".mkv": "video",
    ".webm": "video",
    ".avi": "video",
    ".m4v": "video",
}
_PRESETS = {
    "replay_existing": "回放已有结果（不启动 runner，只读取快照）",
    "live_smoke_safe": "Smoke dry-run（验证 UI/过程/输出写入，不做真实推理）",
    "live_omnigaia_default": "实跑 OmniGAIA（需要本地 Qwen 服务可用）",
}

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07]*(?:\x07|\x1b\\)")


def _ensure_localhost_no_proxy() -> None:
    required_hosts = ("127.0.0.1", "localhost", "::1")
    for key in ("NO_PROXY", "no_proxy"):
        existing = [item.strip() for item in os.environ.get(key, "").split(",") if item.strip()]
        for host in required_hosts:
            if host not in existing:
                existing.append(host)
        os.environ[key] = ",".join(existing)


def _collect_allowed_paths() -> List[str]:
    allowed = {
        str(CURRENT_DIR),
        str(CURRENT_DIR / "results"),
        str(CURRENT_DIR / "tmp"),
    }
    try:
        for task in load_demo_tasks():
            for media in task.media:
                allowed.add(str(Path(media.absolute_path).resolve().parent))
    except Exception:
        pass
    return sorted(allowed)


def _load_mcp_config() -> Dict[str, Any]:
    if not _MCP_CONFIG_PATH.exists():
        return {}
    with _MCP_CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def _render_mcp_config_md() -> str:
    cfg = _load_mcp_config()
    if not cfg:
        return "_未找到 MCP 配置文件_"

    lines = ["## MCP Server 配置\n"]

    stdio_servers = cfg.get("mcpServers", {})
    if stdio_servers:
        lines.append("### 本地服务器 (stdio)")
        for name, info in stdio_servers.items():
            enabled = info.get("enabled", False)
            status = "ON" if enabled else "OFF"
            roles = ", ".join(info.get("agent_roles", []))
            group = info.get("ablation_group", "")
            cmd = info.get("command", "")
            args = " ".join(info.get("args", []))
            notes = info.get("notes", "")
            lines.append(f"**{name}** [{status}]")
            lines.append(f"- 角色: {roles} | 分组: {group}")
            lines.append(f"- 命令: `{cmd} {args}`")
            if notes:
                lines.append(f"- 备注: {notes}")
            lines.append("")

    web_servers = cfg.get("mcpWebServers", {})
    if web_servers:
        lines.append("### 远程服务器 (streamable-http)")
        for name, info in web_servers.items():
            enabled = info.get("enabled", False)
            status = "ON" if enabled else "OFF"
            roles = ", ".join(info.get("agent_roles", []))
            group = info.get("ablation_group", "")
            url = info.get("url", "")
            transport = info.get("transport", "")
            notes = info.get("notes", "")
            lines.append(f"**{name}** [{status}]")
            lines.append(f"- 角色: {roles} | 分组: {group} | 传输: {transport}")
            if url:
                lines.append(f"- URL: `{url}`")
            if notes:
                lines.append(f"- 备注: {notes}")
            lines.append("")

    lines.append("---\n### 运行预设说明")
    for key, desc in _PRESETS.items():
        lines.append(f"- **{key}**: {desc}")

    return "\n".join(lines)


def _clean_console_line(line: str) -> str:
    return _ANSI_RE.sub("", line).strip()


def _safe_text(value: Any, limit: int = 1600) -> str:
    text = str(value or "").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    if len(text) > limit:
        return text[:limit].rstrip() + "\n..."
    return text


def _html_paragraph(value: Any, limit: int = 1600) -> str:
    text = html.escape(_safe_text(value, limit=limit))
    return text.replace("\n", "<br>")


def _role_label(role: str) -> str:
    return {
        "planner": "Planner",
        "coordinator": "Coordinator",
        "worker": "Worker",
        "answer": "Result",
        "status": "Status",
        "error": "Warning",
    }.get(role, role.title())


def _event_card(role: str, title: str, body: str, meta: str = "") -> str:
    meta_html = f"<div class='event-meta'>{html.escape(meta)}</div>" if meta else ""
    return (
        f"<article class='event-card role-{html.escape(role)}'>"
        f"<div class='event-kicker'>{_role_label(role)}</div>"
        f"<h3>{html.escape(title)}</h3>"
        f"{meta_html}"
        f"<div class='event-body'>{body}</div>"
        "</article>"
    )


def _extract_assistant_content(messages: Sequence[Dict[str, Any]]) -> Optional[str]:
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        if message.get("role") == "assistant":
            content = str(message.get("content") or "").strip()
            if content:
                return content
    return None


def _extract_planner_tasks(content: str) -> List[str]:
    tasks = re.findall(r"<task>(.*?)</task>", content, flags=re.DOTALL | re.IGNORECASE)
    if tasks:
        return [_safe_text(task, limit=600) for task in tasks]
    lines = [line.strip("-• \t") for line in content.splitlines() if line.strip()]
    return [_safe_text(line, limit=600) for line in lines[:8]]


def _render_process_from_trace(trace: Optional[DemoTrace]) -> str:
    if trace is None:
        return "<div class='process-empty'>等待任务开始。</div>"

    raw = trace.raw or {}
    cards: List[str] = []
    trajectory = raw.get("trajectory")

    if isinstance(trajectory, list):
        for attempt_idx, attempt in enumerate(trajectory, start=1):
            if not isinstance(attempt, dict):
                continue

            planner_content = _extract_assistant_content(attempt.get("planner_history", []) or [])
            if planner_content:
                tasks = _extract_planner_tasks(planner_content)
                if tasks:
                    task_items = "".join(
                        f"<li>{_html_paragraph(task, limit=700)}</li>" for task in tasks
                    )
                    cards.append(
                        _event_card(
                            "planner",
                            f"第 {attempt_idx} 轮任务规划",
                            f"<ol class='subtask-list'>{task_items}</ol>",
                        )
                    )

            routing_decisions = attempt.get("routing_decisions") or []
            if isinstance(routing_decisions, list):
                for idx, decision in enumerate(routing_decisions, start=1):
                    if not isinstance(decision, dict):
                        continue
                    assignee = decision.get("assignee_name") or decision.get("proposal_assignee_name") or "未指定"
                    task = decision.get("task") or ""
                    review = decision.get("review") or decision.get("first_review") or ""
                    confidence = decision.get("confidence") or ""
                    meta = f"子任务 {idx} -> {assignee}"
                    if confidence:
                        meta += f" | confidence={confidence}"
                    body = (
                        f"<div class='route-task'>{_html_paragraph(task, limit=500)}</div>"
                        f"<div class='route-review'>{_html_paragraph(review, limit=700)}</div>"
                    )
                    cards.append(_event_card("coordinator", "任务分配", body, meta=meta))

            subtasks = attempt.get("subtasks_history") or []
            if isinstance(subtasks, list):
                for idx, subtask in enumerate(subtasks, start=1):
                    if not isinstance(subtask, dict):
                        continue
                    assignee = str(subtask.get("assignee") or "Worker")
                    task = str(subtask.get("subtask") or "")
                    result = str(subtask.get("result") or "")
                    body = (
                        f"<div class='worker-task'>{_html_paragraph(task, limit=650)}</div>"
                        f"<div class='worker-result'>{_html_paragraph(result, limit=1300)}</div>"
                    )
                    cards.append(
                        _event_card(
                            "worker",
                            assignee,
                            body,
                            meta=f"子任务 {idx}",
                        )
                    )

    if trace.predicted_answer or trace.error:
        body_lines = []
        if trace.predicted_answer:
            body_lines.append(
                f"<div class='final-answer'>{_html_paragraph(trace.predicted_answer, limit=1200)}</div>"
            )
        if trace.error:
            body_lines.append(f"<div class='error-text'>{_html_paragraph(trace.error, limit=900)}</div>")
        cards.append(_event_card("answer", "最终结果", "".join(body_lines)))

    if not cards:
        return "<div class='process-empty'>尚未产生结构化过程。</div>"
    return "<div class='process-scroll'>" + "".join(cards) + "</div>"


def _render_process_from_logs(lines: Sequence[str]) -> str:
    cards: List[str] = []
    capture_role = ""
    capture_lines: List[str] = []

    def flush_capture() -> None:
        nonlocal capture_role, capture_lines
        if capture_role and capture_lines:
            body = _html_paragraph("\n".join(capture_lines), limit=1300)
            cards.append(_event_card("worker", capture_role, body, meta="阶段回复"))
        capture_role = ""
        capture_lines = []

    for raw in lines[-500:]:
        line = _clean_console_line(raw)
        if not line:
            continue
        if line.startswith("======"):
            flush_capture()
            continue

        sample_match = re.search(r"Running OmniGAIA sample\s+([^:]+):\s*(.*)", line)
        if sample_match:
            flush_capture()
            cards.append(
                _event_card(
                    "status",
                    f"开始样例 {sample_match.group(1)}",
                    _html_paragraph(sample_match.group(2), limit=900),
                )
            )
            continue

        worker_match = re.search(r"Worker node .*?\((.*?)\) get task ([^:]+):\s*(.*)", line)
        if worker_match:
            flush_capture()
            role = worker_match.group(1).strip()
            cards.append(
                _event_card(
                    "worker",
                    role,
                    _html_paragraph(worker_match.group(3), limit=900),
                    meta=f"任务 {worker_match.group(2).strip()}",
                )
            )
            continue

        reply_match = re.search(r"Reply from Worker node .*?\((.*?)\):", line)
        if reply_match:
            flush_capture()
            capture_role = reply_match.group(1).strip()
            continue

        if re.search(r"Subtask\s+.+failed", line):
            flush_capture()
            cards.append(_event_card("error", "子任务异常", _html_paragraph(line, limit=900)))
            continue

        if capture_role:
            capture_lines.append(line)

    flush_capture()
    if not cards:
        return "<div class='process-empty'>任务启动后会在这里展示 Planner、Coordinator 和 Worker 的结构化过程。</div>"
    return "<div class='process-scroll'>" + "".join(cards[-80:]) + "</div>"


def _uploaded_path(file_obj: Any) -> Optional[Path]:
    if file_obj is None:
        return None
    if isinstance(file_obj, (str, os.PathLike)):
        return Path(file_obj)
    if isinstance(file_obj, dict):
        for key in ("path", "name", "orig_name"):
            if file_obj.get(key):
                return Path(file_obj[key])
    for attr in ("path", "name"):
        value = getattr(file_obj, attr, None)
        if value:
            return Path(value)
    return None


def _media_type_for_path(path: Path) -> str:
    return _UPLOAD_SUFFIX_TO_MEDIA.get(path.suffix.lower(), "document")


def _safe_filename(name: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("._")
    return cleaned or fallback


def _prepare_custom_input_file(
    *,
    task: DemoTask,
    question: str,
    uploaded_files: Optional[Sequence[Any]],
    out_path: Path,
) -> tuple[Path, Path]:
    media_entries: List[Dict[str, str]] = []
    upload_paths = [_uploaded_path(item) for item in (uploaded_files or [])]
    upload_paths = [path for path in upload_paths if path and path.exists()]

    if upload_paths:
        data_root = out_path / "custom_inputs"
        files_root = data_root / "files"
        files_root.mkdir(parents=True, exist_ok=True)
        for idx, source in enumerate(upload_paths, start=1):
            filename = _safe_filename(source.name, f"upload_{idx}{source.suffix}")
            dest = files_root / filename
            if dest.exists():
                dest = files_root / f"{dest.stem}_{idx}{dest.suffix}"
            shutil.copy2(source, dest)
            relative_path = dest.relative_to(data_root).as_posix()
            media_type = _media_type_for_path(dest)
            media_entries.append(
                {
                    "type": media_type,
                    "id": f"{media_type}_{idx}",
                    "path": relative_path,
                }
            )
    else:
        data_root = out_path / "custom_inputs"
        for media in task.media:
            abs_path = Path(media.absolute_path)
            rel_path = Path(media.relative_path)
            if abs_path.exists() and rel_path.parts:
                candidate_root = abs_path
                for _ in rel_path.parts:
                    candidate_root = candidate_root.parent
                data_root = candidate_root
                break
        media_entries = [
            {
                "type": media.media_type,
                "id": media.media_id,
                "path": media.relative_path,
            }
            for media in task.media
        ]

    out_path.mkdir(parents=True, exist_ok=True)

    is_custom_task = task.sample_id < 0
    metadata = [
        {
            "id": 0 if is_custom_task else task.sample_id,
            "question": question.strip() or task.question,
            "omni_modal_input": media_entries,
            "answer": "",
            "total_steps": 1,
            "Level": "Easy" if is_custom_task else (task.level or "Easy"),
            "task_type": "custom",
            "category": task.category or "Custom",
        }
    ]
    input_file = out_path / "custom_metadata.json"
    input_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return input_file, data_root


# ---------------------------------------------------------------------------
# Runner control
# ---------------------------------------------------------------------------

def _reader_thread(proc: subprocess.Popen, run_id: str):
    """Read stdout/stderr from subprocess into log buffer."""
    try:
        for raw_line in proc.stdout:
            line = raw_line.decode("utf-8", errors="replace").rstrip()
            _log_buffer.append(line)
    except Exception:
        pass
    finally:
        proc.wait()
        with _lock:
            global _run_state
            if _run_state and _run_state.run_id == run_id:
                exit_code = proc.returncode
                if _run_state.status == "running":
                    _run_state.status = "completed" if exit_code == 0 else "error"


def _make_custom_task(question: str) -> DemoTask:
    return DemoTask(
        sample_id=-1,
        runner_idx=-1,
        title="自定义任务",
        question=question or "",
        answer="",
        level="Custom",
        category="Custom",
        media=[],
        default_snapshot_path="",
        recommended_preset="live_omnigaia_default",
    )


def start_live_task(
    sample_id: int,
    preset: str,
    model_name: str,
    api_base_url: str,
    mcp_config: str,
    output_dir: str,
    clear_tmp: bool,
    question_text: str,
    uploaded_files: Optional[Sequence[Any]],
    is_custom_mode: bool = False,
) -> DemoRunState:
    global _run_state, _subprocess

    with _lock:
        if _run_state and _run_state.status == "running":
            return _run_state

    if is_custom_mode:
        task = _make_custom_task(question_text)
        sample_id = task.sample_id
    else:
        task = load_task_detail(sample_id)
        if task is None:
            raise ValueError(f"Unknown sample_id: {sample_id}")

    run_id = datetime.now().strftime("demo_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:6]

    if preset == "replay_existing" and not is_custom_mode:
        state = DemoRunState(
            run_id=run_id,
            sample_id=sample_id,
            preset=preset,
            status="completed",
        )
        with _lock:
            _run_state = state
        return state

    is_dry_run = preset == "live_smoke_safe"
    out_path = Path(output_dir) / run_id if output_dir else _DEFAULT_OUTPUT_DIR / run_id
    out_path.mkdir(parents=True, exist_ok=True)
    log_path = CURRENT_DIR / "logs" / f"demo_{run_id}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    question_text = (question_text or task.question).strip()
    is_custom_input = is_custom_mode or bool(uploaded_files) or (
        bool(question_text) and question_text != task.question.strip()
    )

    cmd = [
        sys.executable,
        str(CURRENT_DIR / "run_omnigaia_workforce.py"),
        "--output_path", str(out_path),
        "--model_name", model_name,
        "--api_base_url", api_base_url,
        "--allow_missing_media",
    ]
    input_file, data_root = _prepare_custom_input_file(
        task=task,
        question=question_text,
        uploaded_files=uploaded_files,
        out_path=out_path,
    )
    if is_custom_input or is_custom_mode:
        cmd += [
            "--input_file", str(input_file),
            "--data_root", str(data_root),
            "--max_items", "1",
            "--eval_mode", "none",
        ]
    else:
        cmd += ["--idx", str(task.runner_idx)]
    if mcp_config:
        cmd += ["--mcp_config", mcp_config]
    if is_dry_run:
        cmd.append("--dry_run")
    if clear_tmp:
        cmd.append("--clear_tmp")

    with _lock:
        _log_buffer.clear()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(CURRENT_DIR),
            env={**os.environ},
        )
        _subprocess = proc
        _run_state = DemoRunState(
            run_id=run_id,
            sample_id=sample_id,
            preset=preset,
            status="running",
            pid=proc.pid,
            started_at=datetime.now().astimezone().isoformat(timespec="seconds"),
            log_path=str(log_path),
            output_dir=str(out_path),
        )

    t = threading.Thread(target=_reader_thread, args=(proc, run_id), daemon=True)
    t.start()

    # Also write to log file in background
    def _file_writer():
        last = 0
        while True:
            with _lock:
                if _run_state is None or _run_state.run_id != run_id:
                    break
                if _run_state.status not in ("running",):
                    break
            buf_list = list(_log_buffer)
            if len(buf_list) > last:
                try:
                    with log_path.open("a", encoding="utf-8") as f:
                        for line in buf_list[last:]:
                            f.write(line + "\n")
                    last = len(buf_list)
                except Exception:
                    pass
            time.sleep(0.5)

    t2 = threading.Thread(target=_file_writer, daemon=True)
    t2.start()

    return _run_state


def stop_live_task() -> None:
    global _run_state, _subprocess
    with _lock:
        if _subprocess and _run_state and _run_state.status == "running":
            _subprocess.terminate()
            _run_state.status = "stopped"
            _log_buffer.append("[UI] 用户请求停止。")

            def _force_kill():
                time.sleep(5)
                if _subprocess and _subprocess.poll() is None:
                    _subprocess.kill()
                    _log_buffer.append("[UI] 进程未退出，已强制终止。")

            threading.Thread(target=_force_kill, daemon=True).start()


# ---------------------------------------------------------------------------
# Polling helpers
# ---------------------------------------------------------------------------

def _poll_state():
    """Return (process_html, status_md, result_trace) for current run."""
    with _lock:
        state = _run_state

    if state is None:
        return _render_process_from_logs([]), "_空闲。选择样例并点击开始。_", None

    log_lines = list(_log_buffer)[-_LOG_MAX_LINES:]

    status_lines = [
        f"**Run ID:** `{state.run_id}`",
        f"**样例:** {state.sample_id} | **模式:** {state.preset}",
        f"**状态:** {state.status}",
    ]
    if state.started_at:
        status_lines.append(f"**启动时间:** {state.started_at}")
    if state.pid:
        status_lines.append(f"**PID:** {state.pid}")
    if state.output_dir:
        status_lines.append(f"**输出目录:** `{state.output_dir}`")
    status_md = "\n".join(status_lines)

    # Try to load result
    result_trace = None
    if state.preset == "replay_existing":
        task = load_task_detail(state.sample_id)
        if task:
            result_trace = load_result_snapshot(task.default_snapshot_path, state.sample_id)
    elif state.output_dir:
        out_dir = Path(state.output_dir)
        result_file = out_dir / f"{state.sample_id}.json"
        if result_file.exists():
            result_trace = load_result_snapshot(str(result_file), state.sample_id)

    process_html = (
        _render_process_from_trace(result_trace)
        if result_trace is not None
        else _render_process_from_logs(log_lines)
    )

    return process_html, status_md, result_trace


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

_CUSTOM_CSS = """
.gradio-container {
  max-width: 1480px !important;
  margin: auto !important;
  background: #f5f7fb;
}
.app-title {
  padding: 18px 22px;
  border: 1px solid #d9e2ef;
  border-radius: 8px;
  background: linear-gradient(135deg, #ffffff 0%, #eef7f2 52%, #f7f3e8 100%);
  box-shadow: 0 10px 28px rgba(25, 45, 70, 0.08);
}
.app-title h1 { margin-bottom: 2px !important; letter-spacing: 0 !important; }
.main-layout {
  align-items: flex-start !important;
}
.side-panel, .workspace-panel {
  border: 1px solid #d9e2ef;
  border-radius: 8px;
  background: #ffffff;
  padding: 14px !important;
  box-shadow: 0 8px 24px rgba(25, 45, 70, 0.06);
}
.side-panel {
  align-self: flex-start;
}
.workspace-panel {
  min-height: calc(100vh - 210px);
}
.config-input textarea,
.config-input input {
  overflow-wrap: anywhere;
}
.upload-box {
  min-height: 170px !important;
}
.task-box textarea {
  font-size: 14px !important;
  line-height: 1.55 !important;
  overflow-wrap: anywhere;
}
.status-box {
  border: 1px solid #d9e2ef;
  border-radius: 8px;
  padding: 10px 12px;
  background: #f8fafc;
}
.process-scroll {
  height: calc(100vh - 285px);
  min-height: 420px;
  max-height: none;
  overflow-y: auto;
  padding: 12px;
  border: 1px solid #d9e2ef;
  border-radius: 8px;
  background: #f8fafc;
}
.process-empty {
  min-height: 320px;
  display: flex;
  align-items: center;
  justify-content: center;
  border: 1px dashed #b8c7d9;
  border-radius: 8px;
  color: #5d6b7c;
  background: #f8fafc;
}
.event-card {
  border: 1px solid #d9e2ef;
  border-left-width: 4px;
  border-radius: 8px;
  background: #ffffff;
  padding: 12px 14px;
  margin-bottom: 10px;
}
.event-card h3 {
  margin: 2px 0 6px 0;
  font-size: 15px;
  letter-spacing: 0;
}
.event-kicker {
  font-size: 11px;
  font-weight: 700;
  color: #526274;
  text-transform: uppercase;
}
.event-meta {
  font-size: 12px;
  color: #64748b;
  margin-bottom: 8px;
}
.event-body {
  color: #142033;
  font-size: 13px;
  line-height: 1.55;
  overflow-wrap: anywhere;
}
.role-planner { border-left-color: #2563eb; }
.role-coordinator { border-left-color: #0f766e; }
.role-worker { border-left-color: #b7791f; }
.role-answer { border-left-color: #15803d; }
.role-status { border-left-color: #475569; }
.role-error { border-left-color: #b91c1c; }
.subtask-list { margin: 6px 0 0 18px; padding: 0; }
.subtask-list li { margin: 6px 0; }
.route-task, .worker-task {
  padding: 8px 10px;
  border-radius: 6px;
  background: #eef5ff;
  margin-bottom: 8px;
}
.route-review, .worker-result {
  padding: 8px 10px;
  border-radius: 6px;
  background: #f7f3e8;
}
.final-answer {
  padding: 10px 12px;
  border-radius: 6px;
  background: #ecfdf3;
  font-weight: 650;
}
.error-text {
  padding: 10px 12px;
  border-radius: 6px;
  background: #fff1f2;
  color: #991b1b;
}
@media (max-width: 900px) {
  .workspace-panel {
    min-height: auto;
  }
  .process-scroll {
    height: auto;
    min-height: 360px;
    max-height: 70vh;
  }
}
"""


def build_app() -> gr.Blocks:
    demo_tasks = load_demo_tasks()
    task_options = [(f"Sample {t.sample_id}: {t.title}", t.sample_id) for t in demo_tasks]
    default_task = demo_tasks[0]
    default_trace = load_result_snapshot(default_task.default_snapshot_path, default_task.sample_id)
    default_media = render_media_panel(default_task)
    mcp_md = _render_mcp_config_md()

    with gr.Blocks(title="OWL MCP 工作台") as app:
        gr.Markdown(
            "# OWL MCP 多模态 Agent 工作台\n输入问题、上传文件，并查看 Planner / Coordinator / Worker 的执行过程。",
            elem_classes=["app-title"],
        )

        with gr.Row(elem_classes=["main-layout"]):
            # ---- Left column: controls ----
            with gr.Column(scale=2, elem_classes=["side-panel"]):
                gr.Markdown("## 任务")

                mode_radio = gr.Radio(
                    choices=["选择样例", "自定义任务"],
                    value="选择样例",
                    label="任务模式",
                )

                sample_dropdown = gr.Dropdown(
                    choices=task_options,
                    value=default_task.sample_id,
                    label="选择样例",
                )

                gr.Examples(
                    examples=[[t.sample_id] for t in demo_tasks],
                    inputs=sample_dropdown,
                    label="快速选择",
                )

                task_text = gr.Textbox(
                    value=default_task.question,
                    label="问题",
                    lines=6,
                    elem_classes=["task-box"],
                    placeholder="在此输入你的问题…",
                )

                upload_files = gr.Files(
                    label="上传文件（图片/音频/视频/文档）",
                    file_count="multiple",
                    type="filepath",
                    height=170,
                    elem_classes=["upload-box"],
                )

                custom_note = gr.Markdown("", visible=False)

                with gr.Accordion("运行配置", open=False):
                    preset_dropdown = gr.Dropdown(
                        choices=list(_PRESETS.keys()),
                        value="replay_existing",
                        label="运行模式",
                    )

                    model_name_input = gr.Textbox(
                        value=_DEFAULT_MODEL,
                        label="模型名称",
                        elem_classes=["config-input"],
                    )
                    api_base_input = gr.Textbox(
                        value=_DEFAULT_API_BASE,
                        label="API Base URL",
                        elem_classes=["config-input"],
                    )

                    mcp_config_input = gr.Textbox(
                        value=str(_MCP_CONFIG_PATH),
                        label="MCP 配置路径",
                        elem_classes=["config-input"],
                    )
                    output_dir_input = gr.Textbox(
                        value=str(_DEFAULT_OUTPUT_DIR),
                        label="输出目录",
                        elem_classes=["config-input"],
                    )

                    clear_tmp_cb = gr.Checkbox(value=False, label="运行前清理 tmp/")

                with gr.Row():
                    start_btn = gr.Button("开始", variant="primary")
                    stop_btn = gr.Button("停止", variant="stop")

                status_card = gr.Markdown(
                    "_空闲。选择样例并点击开始。_",
                    label="运行状态",
                    elem_classes=["status-box"],
                )

            # ---- Right column: tabs ----
            with gr.Column(scale=3, elem_classes=["workspace-panel"]):
                with gr.Tabs():
                    with gr.Tab("过程"):
                        process_output = gr.HTML(
                            value=_render_process_from_trace(default_trace),
                            label="过程",
                        )

                    with gr.Tab("任务与文件"):
                        task_info_md = gr.Markdown(
                            value=_render_task_info(default_task),
                            label="任务详情",
                        )
                        with gr.Row():
                            media_image = gr.Image(
                                value=default_media["image"]["value"],
                                label="图片",
                                visible=default_media["image"]["visible"],
                                height=300,
                            )
                            media_audio = gr.Audio(
                                value=default_media["audio"]["value"],
                                label="音频",
                                visible=default_media["audio"]["visible"],
                            )
                        with gr.Row():
                            media_video1 = gr.Video(
                                value=default_media["video1"]["value"],
                                label="视频 1",
                                visible=default_media["video1"]["visible"],
                                height=300,
                            )
                            media_video2 = gr.Video(
                                value=default_media["video2"]["value"],
                                label="视频 2",
                                visible=default_media["video2"]["visible"],
                                height=300,
                            )
                        file_list = gr.Markdown(default_media["file_list_md"])

                    with gr.Tab("结果"):
                        result_md = gr.Markdown(
                            value=render_result_panel(default_trace),
                            label="结果摘要",
                        )
                        result_json = gr.JSON(
                            value=default_trace.raw if default_trace else None,
                            label="原始结果 JSON",
                        )

                    with gr.Tab("配置"):
                        config_md = gr.Markdown(value=mcp_md)

        # ---- Callbacks ----

        def on_mode_change(mode):
            is_example = mode == "选择样例"
            return {
                sample_dropdown: gr.update(visible=is_example),
                task_text: gr.update(
                    value=default_task.question if is_example else "",
                    placeholder="在此输入你的问题…" if not is_example else "",
                ),
                upload_files: gr.update(value=None),
                custom_note: gr.update(value="", visible=False),
            }

        def on_sample_change(sample_id):
            task = load_task_detail(sample_id)
            if task is None:
                return {
                    task_text: "",
                    task_info_md: "_未找到样例_",
                    result_md: "_无结果_",
                    result_json: None,
                    process_output: _render_process_from_logs([]),
                    upload_files: gr.update(value=None),
                    media_image: gr.update(value=None, visible=False),
                    media_audio: gr.update(value=None, visible=False),
                    media_video1: gr.update(value=None, visible=False),
                    media_video2: gr.update(value=None, visible=False),
                    file_list: "",
                    custom_note: gr.update(value="", visible=False),
                }

            trace = load_result_snapshot(task.default_snapshot_path, task.sample_id)
            media = render_media_panel(task)

            updates = {
                task_text: task.question,
                task_info_md: _render_task_info(task),
                result_md: render_result_panel(trace),
                result_json: trace.raw if trace else None,
                process_output: _render_process_from_trace(trace),
                upload_files: gr.update(value=None),
                media_image: gr.update(value=media["image"]["value"], visible=media["image"]["visible"]),
                media_audio: gr.update(value=media["audio"]["value"], visible=media["audio"]["visible"]),
                media_video1: gr.update(value=media["video1"]["value"], visible=media["video1"]["visible"]),
                media_video2: gr.update(value=media["video2"]["value"], visible=media["video2"]["visible"]),
                file_list: media["file_list_md"],
                custom_note: gr.update(value="", visible=False),
            }
            return updates

        def on_start(sample_id, preset, model_name, api_base, mcp_config, output_dir, clear_tmp, task_text_val, uploaded, mode_val):
            is_custom_mode = mode_val == "自定义任务"
            note_update = gr.update(value="", visible=False)

            if is_custom_mode:
                if not task_text_val or not task_text_val.strip():
                    return {
                        status_card: "**错误:** 自定义模式需要输入问题。",
                        custom_note: gr.update(value="> 请在「问题」框中输入你的问题后再开始。", visible=True),
                    }
                if preset == "replay_existing":
                    note_update = gr.update(
                        value="> 回放模式不支持自定义任务；已自动切换为实跑模式。",
                        visible=True,
                    )
                    preset = "live_omnigaia_default"
            else:
                task = load_task_detail(sample_id)
                custom_requested = bool(uploaded) or (
                    bool(task and task_text_val)
                    and task_text_val.strip() != task.question.strip()
                )
                if custom_requested:
                    if preset == "replay_existing":
                        note_update = gr.update(
                            value="> 回放模式读取已有结果；切换到实跑模式后会执行自定义问题和上传文件。",
                            visible=True,
                        )
                    else:
                        note_update = gr.update(
                            value="> 已为自定义问题/上传文件生成临时任务，结果会写入本次输出目录。",
                            visible=True,
                        )

            state = start_live_task(
                sample_id=sample_id,
                preset=preset,
                model_name=model_name,
                api_base_url=api_base,
                mcp_config=mcp_config,
                output_dir=output_dir,
                clear_tmp=clear_tmp,
                question_text=task_text_val,
                uploaded_files=uploaded,
                is_custom_mode=is_custom_mode,
            )
            status_md = f"**Run ID:** `{state.run_id}`\n**样例:** {state.sample_id} | **模式:** {state.preset}\n**状态:** {state.status}"
            return {status_card: status_md, custom_note: note_update}

        def on_stop():
            stop_live_task()
            return {status_card: "**状态:** stopped (用户请求停止)"}

        def poll():
            with _lock:
                no_active_run = _run_state is None
            if no_active_run:
                return {status_card: "_空闲。选择样例并点击开始。_"}
            process_html, status_md, trace = _poll_state()
            updates: Dict[str, Any] = {
                process_output: process_html,
                status_card: status_md,
            }
            if trace is not None:
                updates[result_md] = render_result_panel(trace)
                updates[result_json] = trace.raw
            return updates

        sample_dropdown.change(
            fn=on_sample_change,
            inputs=sample_dropdown,
            outputs=[
                task_text, task_info_md, result_md, result_json, process_output, upload_files,
                media_image, media_audio, media_video1, media_video2,
                file_list, custom_note,
            ],
        )

        mode_radio.change(
            fn=on_mode_change,
            inputs=mode_radio,
            outputs=[sample_dropdown, task_text, upload_files, custom_note],
        )

        start_btn.click(
            fn=on_start,
            inputs=[
                sample_dropdown, preset_dropdown, model_name_input,
                api_base_input, mcp_config_input, output_dir_input,
                clear_tmp_cb, task_text, upload_files, mode_radio,
            ],
            outputs=[status_card, custom_note],
        )

        stop_btn.click(fn=on_stop, outputs=[status_card])

        app.load(fn=poll, outputs=[process_output, status_card, result_md, result_json])
        poll_timer = gr.Timer(1)
        poll_timer.tick(fn=poll, outputs=[process_output, status_card, result_md, result_json])

    return app


def _render_task_info(task: DemoTask) -> str:
    lines = [
        f"## Sample {task.sample_id}: {task.title}",
        f"- **Level:** {task.level}",
        f"- **Category:** {task.category or 'N/A'}",
        f"- **Runner idx:** {task.runner_idx}",
        f"- **Gold answer:** `{task.answer}`",
        "",
        "### 媒体文件",
    ]
    for m in task.media:
        lines.append(f"- `{m.media_type}`: {m.relative_path}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="OWL MCP Gradio 演示台")
    parser.add_argument("--server-name", type=str, default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    _ensure_localhost_no_proxy()
    app = build_app()
    app.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        css=_CUSTOM_CSS,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        allowed_paths=_collect_allowed_paths(),
    )


if __name__ == "__main__":
    main()
