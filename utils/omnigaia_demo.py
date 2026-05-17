"""Read-only adapter layer for the OWL MCP Gradio demo.

Reuses utils.omnigaia for data loading and media resolution.
Provides demo-oriented dataclasses and helpers consumed by owl_mcp_webapp_zh.py.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from omnigaia import (
    load_omnigaia_samples,
    resolve_omnigaia_runtime_paths,
    summarize_media_inputs,
)

CURRENT_DIR = Path(__file__).resolve().parent.parent

# Hardcoded demo sample mapping: sample_id -> zero-based runner idx
_DEMO_SAMPLE_MAP: Dict[int, int] = {
    1: 0,
    149: 148,
    42: 41,
}

_DEFAULT_SNAPSHOT = (
    CURRENT_DIR
    / "results"
    / "omnigaia"
    / "easy24_nohup_20260421_020911"
    / "summary.json"
)


@dataclass(frozen=True)
class DemoMedia:
    media_type: str
    media_id: str
    relative_path: str
    absolute_path: str


@dataclass(frozen=True)
class DemoTask:
    sample_id: int
    runner_idx: int
    title: str
    question: str
    answer: str
    level: str
    category: Optional[str]
    media: List[DemoMedia]
    default_snapshot_path: str
    recommended_preset: str = "replay_existing"


@dataclass
class DemoRunState:
    run_id: str
    sample_id: int
    preset: str
    status: str = "ready"  # ready | running | completed | stopped | error
    pid: Optional[int] = None
    started_at: str = ""
    log_path: str = ""
    output_dir: str = ""


@dataclass
class DemoTrace:
    predicted_answer: str = ""
    answer: str = ""
    tool_call_num: int = 0
    latency_seconds: Optional[float] = None
    error: Optional[str] = None
    llm_eval_response: str = ""
    em_score: Optional[int] = None
    llm_equal: Optional[int] = None
    raw: Dict[str, Any] = field(default_factory=dict)


_DEMO_TITLES: Dict[int, str] = {
    1: "单视频 + Web 验证 + 数值计算",
    149: "图片 + 音频 + 外部检索",
    42: "双视频 + 多证据融合 + 推理计算",
}


def _to_demo_media_list(omni_inputs) -> List[DemoMedia]:
    return [
        DemoMedia(
            media_type=m.media_type,
            media_id=m.media_id,
            relative_path=m.relative_path,
            absolute_path=str(m.absolute_path),
        )
        for m in omni_inputs
    ]


def load_demo_tasks(snapshot_path: str = str(_DEFAULT_SNAPSHOT)) -> List[DemoTask]:
    """Return the 3 fixed demo tasks."""
    input_file, data_root = resolve_omnigaia_runtime_paths()
    if not input_file or not data_root:
        raise RuntimeError("Cannot resolve OmniGAIA data paths. Set OMNIGAIA_INPUT_FILE / OMNIGAIA_DATA_ROOT.")

    indices = [_DEMO_SAMPLE_MAP[sid] for sid in sorted(_DEMO_SAMPLE_MAP)]
    samples = load_omnigaia_samples(input_file, data_root, idx=indices, require_media=False)

    id_to_sample = {int(s.sample_id): s for s in samples}
    tasks: List[DemoTask] = []
    for sid in sorted(_DEMO_SAMPLE_MAP):
        sample = id_to_sample.get(sid)
        if sample is None:
            continue
        tasks.append(
            DemoTask(
                sample_id=sid,
                runner_idx=_DEMO_SAMPLE_MAP[sid],
                title=_DEMO_TITLES.get(sid, f"Sample {sid}"),
                question=sample.question,
                answer=sample.answer,
                level=sample.level,
                category=sample.category,
                media=_to_demo_media_list(sample.omni_modal_input),
                default_snapshot_path=snapshot_path,
            )
        )
    return tasks


def load_task_detail(sample_id: int, snapshot_path: str = str(_DEFAULT_SNAPSHOT)) -> Optional[DemoTask]:
    for task in load_demo_tasks(snapshot_path):
        if task.sample_id == sample_id:
            return task
    return None


def load_result_snapshot(
    path: str,
    sample_id: Optional[int] = None,
) -> Optional[DemoTrace]:
    """Load a result snapshot, handling 3 JSON shapes: single dict, list, or dict with items/results."""
    p = Path(path)
    if not p.exists():
        return None

    if sample_id is not None and p.name == "summary.json":
        sibling_result = p.parent / f"{sample_id}.json"
        if sibling_result.exists():
            p = sibling_result

    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    target: Optional[Dict[str, Any]] = None

    if isinstance(data, dict):
        # Root is a single result
        if sample_id is None or str(data.get("id") or data.get("sample_id")) == str(sample_id):
            target = data
        # Look in items / results sub-lists
        if target is None:
            for key in ("items", "results"):
                sub = data.get(key)
                if isinstance(sub, list):
                    for item in sub:
                        if str(item.get("id") or item.get("sample_id")) == str(sample_id):
                            target = item
                            break
                if target is not None:
                    break
    elif isinstance(data, list):
        for item in data:
            if str(item.get("id") or item.get("sample_id")) == str(sample_id):
                target = item
                break
        if target is None and len(data) == 1:
            target = data[0]

    if target is None:
        return DemoTrace(error=f"No result found for sample_id={sample_id} in {path}")

    return DemoTrace(
        predicted_answer=str(target.get("predicted_answer", "")),
        answer=str(target.get("answer", "")),
        tool_call_num=int(target.get("tool_call_num", 0) or 0),
        latency_seconds=target.get("latency_seconds"),
        error=target.get("error"),
        llm_eval_response=str(target.get("llm_eval_response", "")),
        em_score=target.get("em_score"),
        llm_equal=target.get("llm_equal"),
        raw=target,
    )


def render_media_panel(task: DemoTask) -> Dict[str, Any]:
    """Return Gradio update dict for fixed media slots."""
    image_val = None
    audio_val = None
    video1_val = None
    video2_val = None
    file_list_md = ""

    image_visible = False
    audio_visible = False
    video1_visible = False
    video2_visible = False

    videos = [m for m in task.media if m.media_type == "video"]
    images = [m for m in task.media if m.media_type == "image"]
    audios = [m for m in task.media if m.media_type == "audio"]
    others = [m for m in task.media if m.media_type not in ("video", "image", "audio")]

    if images:
        image_val = images[0].absolute_path
        image_visible = True
    if audios:
        audio_val = audios[0].absolute_path
        audio_visible = True
    if len(videos) >= 1:
        video1_val = videos[0].absolute_path
        video1_visible = True
    if len(videos) >= 2:
        video2_val = videos[1].absolute_path
        video2_visible = True

    if others:
        lines = [f"- `{m.media_type}`: {m.relative_path}" for m in others]
        file_list_md = "### Other files\n" + "\n".join(lines)

    return {
        "image": {"value": image_val, "visible": image_visible},
        "audio": {"value": audio_val, "visible": audio_visible},
        "video1": {"value": video1_val, "visible": video1_visible},
        "video2": {"value": video2_val, "visible": video2_visible},
        "file_list_md": file_list_md,
    }


def render_result_panel(trace: Optional[DemoTrace]) -> str:
    """Render a Markdown status card from a DemoTrace."""
    if trace is None:
        return "_暂无结果。_"

    lines = []
    if trace.error:
        lines.append(f"### 运行异常\n{trace.error}\n")

    lines.append("### 最终答案")
    lines.append(f"`{trace.predicted_answer or '(空)'}`")

    if trace.answer:
        lines.append("\n### 参考答案")
        lines.append(f"`{trace.answer}`")

    lines.append("\n### 运行指标")
    lines.append(f"- 工具调用: {trace.tool_call_num}")
    if trace.latency_seconds is not None:
        lines.append(f"- 耗时: {trace.latency_seconds:.2f}s")
    if trace.llm_eval_response:
        lines.append(f"- 评估: {trace.llm_eval_response}")
    if trace.em_score is not None:
        lines.append(f"- EM: {trace.em_score}")
    if trace.llm_equal is not None:
        lines.append(f"- LLM equal: {trace.llm_equal}")

    match = trace.predicted_answer.strip() == trace.answer.strip()
    if trace.predicted_answer and trace.answer:
        lines.append(f"- 精确匹配: {'Correct' if match else 'Mismatch'}")

    return "\n".join(lines)
