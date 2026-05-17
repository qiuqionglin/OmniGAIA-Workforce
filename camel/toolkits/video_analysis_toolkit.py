# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========

import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

from camel.agents import ChatAgent
from camel.logger import get_logger
from camel.messages import BaseMessage
from camel.models import BaseModelBackend
from camel.toolkits.base import BaseToolkit
from camel.toolkits.function_tool import FunctionTool
from camel.utils.qwen_runtime import (
    create_qwen_client,
    create_qwen_model_backend,
    file_to_data_url,
    resolve_qwen_runtime_config,
)

from .video_download_toolkit import VideoDownloaderToolkit, _capture_screenshot

logger = get_logger(__name__)

MAX_VIDEO_DATA_URL_CHARS = 28_000_000
VIDEO_DATA_URL_SAFETY_MARGIN = 1_500_000
MIN_NATIVE_VIDEO_SEGMENT_SECONDS = 8.0
MAX_NATIVE_VIDEO_SPLIT_DEPTH = 4


def _compact_question(question: str, max_chars: int = 400) -> str:
    normalized = " ".join(question.split())
    if len(normalized) <= max_chars:
        return normalized
    return normalized[:max_chars].rsplit(" ", 1)[0].strip()


def _extract_time_window(question: str) -> Optional[tuple[float, float]]:
    patterns = (
        r"between\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\s+seconds",
        r"from\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s+seconds",
    )
    lowered = question.lower()
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            start = float(match.group(1))
            end = float(match.group(2))
            if end >= start:
                return start, end
    return None


class VideoAnalysisToolkit(BaseToolkit):
    def __init__(
        self,
        download_directory: Optional[str] = None,
        model: Optional[BaseModelBackend] = None,
        qwen_model_name: Optional[str] = None,
        qwen_api_base_url: Optional[str] = None,
        qwen_api_key: Optional[str] = None,
        port: Optional[int] = None,
        host: str = "localhost",
        timeout: Optional[float] = None,
    ) -> None:
        self.video_downloader_toolkit = VideoDownloaderToolkit(
            download_directory=download_directory
        )
        self.runtime_config = resolve_qwen_runtime_config(
            model_name=qwen_model_name,
            api_base_url=qwen_api_base_url,
            api_key=qwen_api_key,
            port=port,
            host=host,
            timeout=timeout,
        )
        self.model = model or create_qwen_model_backend(
            model_name=self.runtime_config.model_name,
            api_base_url=self.runtime_config.api_base_url,
            api_key=self.runtime_config.api_key,
            timeout=self.runtime_config.timeout,
        )
        self.client = create_qwen_client(
            model_name=self.runtime_config.model_name,
            api_base_url=self.runtime_config.api_base_url,
            api_key=self.runtime_config.api_key,
            timeout=self.runtime_config.timeout,
            max_retries=0,
        )

    def _ensure_local_video(self, video_path: str) -> str:
        parsed_url = urlparse(video_path)
        is_url = all([parsed_url.scheme, parsed_url.netloc])
        if is_url:
            return self.video_downloader_toolkit.download_video(video_path)
        return video_path

    def _video_data_url_char_length(
        self,
        file_size: int,
        mime_type: str = "video/mp4",
    ) -> int:
        prefix = f"data:{mime_type};base64,"
        return len(prefix) + 4 * ((file_size + 2) // 3)

    def _video_data_url_limit(self) -> int:
        return MAX_VIDEO_DATA_URL_CHARS - VIDEO_DATA_URL_SAFETY_MARGIN

    def _video_file_fits_native_payload(
        self,
        file_path: str,
        mime_type: str = "video/mp4",
    ) -> bool:
        file_size = os.path.getsize(file_path)
        return self._video_data_url_char_length(file_size, mime_type) <= (
            self._video_data_url_limit()
        )

    def _probe_video_duration_seconds(self, video_path: str) -> float:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                video_path,
            ],
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
        duration_text = result.stdout.strip()
        if not duration_text:
            raise RuntimeError(f"ffprobe returned empty duration for {video_path}")
        return float(duration_text)

    def _native_video_artifact_dir(self, local_video_path: str) -> Path:
        root_dir = (
            Path(self.video_downloader_toolkit._download_directory)
            / "native_video_segments"
        )
        root_dir.mkdir(parents=True, exist_ok=True)
        return Path(
            tempfile.mkdtemp(
                prefix=f"{Path(local_video_path).stem}_",
                dir=str(root_dir),
            )
        )

    def _estimate_initial_segment_count(self, local_video_path: str) -> int:
        file_size = os.path.getsize(local_video_path)
        allowed_chars = self._video_data_url_limit()
        estimated_chars = self._video_data_url_char_length(file_size)
        return max(2, math.ceil(estimated_chars / allowed_chars))

    def _extract_video_clip(
        self,
        source_path: str,
        start_sec: float,
        end_sec: float,
        output_path: Path,
    ) -> None:
        duration = max(end_sec - start_sec, 0.25)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-i",
                source_path,
                "-t",
                f"{duration:.3f}",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(output_path),
            ],
            capture_output=True,
            check=True,
            timeout=180,
        )

    def _split_native_video_segments(
        self,
        local_video_path: str,
        artifact_dir: Path,
    ) -> List[Dict[str, Any]]:
        duration = self._probe_video_duration_seconds(local_video_path)
        initial_segments = self._estimate_initial_segment_count(local_video_path)
        queue: List[Dict[str, Any]] = []
        for index in range(initial_segments):
            start_sec = duration * index / initial_segments
            end_sec = duration * (index + 1) / initial_segments
            queue.append(
                {
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "depth": 0,
                }
            )

        safe_segments: List[Dict[str, Any]] = []
        clip_counter = 0
        while queue:
            segment = queue.pop(0)
            clip_counter += 1
            start_sec = float(segment["start_sec"])
            end_sec = float(segment["end_sec"])
            depth = int(segment["depth"])
            clip_path = artifact_dir / (
                f"clip_{clip_counter:03d}_{start_sec:09.3f}_{end_sec:09.3f}.mp4"
            )
            self._extract_video_clip(
                local_video_path,
                start_sec,
                end_sec,
                clip_path,
            )

            segment_duration = max(end_sec - start_sec, 0.0)
            if self._video_file_fits_native_payload(str(clip_path)):
                safe_segments.append(
                    {
                        "index": clip_counter,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "duration_sec": segment_duration,
                        "clip_path": str(clip_path),
                        "file_size_bytes": clip_path.stat().st_size,
                    }
                )
                continue

            if (
                depth >= MAX_NATIVE_VIDEO_SPLIT_DEPTH
                or segment_duration <= MIN_NATIVE_VIDEO_SEGMENT_SECONDS
            ):
                raise RuntimeError(
                    "Segment still exceeds native payload limit after splitting: "
                    f"{clip_path} ({segment_duration:.3f}s)"
                )

            midpoint = start_sec + segment_duration / 2
            queue.insert(
                0,
                {
                    "start_sec": midpoint,
                    "end_sec": end_sec,
                    "depth": depth + 1,
                },
            )
            queue.insert(
                0,
                {
                    "start_sec": start_sec,
                    "end_sec": midpoint,
                    "depth": depth + 1,
                },
            )

        safe_segments.sort(key=lambda item: (item["start_sec"], item["end_sec"]))
        for index, segment in enumerate(safe_segments, start=1):
            segment["segment_index"] = index
            segment["segment_count"] = len(safe_segments)
        return safe_segments

    def _segment_question(
        self,
        question: str,
        *,
        start_sec: float,
        end_sec: float,
        segment_index: int,
        segment_count: int,
    ) -> str:
        return (
            f"Original question: {question}\n"
            f"Analyze only segment {segment_index}/{segment_count} "
            f"covering {start_sec:.3f}s to {end_sec:.3f}s of the source video.\n"
            "Answer with the facts visible or audible in this segment, and mention "
            "if the evidence needed for the full answer is absent from this segment."
        )

    def _summarize_native_video_segments(
        self,
        question: str,
        segment_answers: List[Dict[str, Any]],
    ) -> str:
        if len(segment_answers) == 1:
            return segment_answers[0]["answer"]

        segment_blocks = []
        for item in segment_answers:
            segment_blocks.append(
                f"[{item['start_sec']:.3f}s - {item['end_sec']:.3f}s]\n"
                f"{item['answer']}"
            )
        response = self.client.chat.completions.create(
            model=self.runtime_config.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You summarize evidence from multiple video segments. "
                        "Answer the original question directly using only the "
                        "segment findings. Mention segment time windows when they matter. "
                        "Do not invent unseen evidence."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Original question:\n{question}\n\n"
                        "Segment findings:\n"
                        + "\n\n".join(segment_blocks)
                    ),
                },
            ],
            temperature=0,
            max_tokens=1200,
            timeout=self.runtime_config.timeout or 120,
        )
        return (response.choices[0].message.content or "").strip()

    def _ask_with_native_video(
        self,
        local_video_path: str,
        question: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        video_data_url = file_to_data_url(local_video_path, "video/mp4")
        timeout = self.runtime_config.timeout or 120
        if system_prompt is None:
            system_prompt = (
                "You are a helpful assistant that answers questions "
                "about videos using both visual and temporal cues."
            )
        response = self.client.chat.completions.create(
            model=self.runtime_config.model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "video_url",
                            "video_url": {"url": video_data_url},
                        },
                    ],
                },
            ],
            timeout=timeout,
        )
        return response.choices[0].message.content or ""

    def _ask_with_native_video_with_burst_retry(
        self,
        local_video_path: str,
        question: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        try:
            return self._ask_with_native_video(local_video_path, question, system_prompt)
        except Exception as exc:
            lowered = str(exc).lower()
            if "limit_burst_rate" not in lowered and "429" not in lowered:
                raise
            logger.warning(
                "Native Qwen video request hit burst rate limit for %s; retrying once.",
                local_video_path,
            )
            time.sleep(2.0)
            return self._ask_with_native_video(local_video_path, question, system_prompt)

    def collect_native_video_evidence(
        self,
        video_path: str,
        question: str,
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.info(
            "Collecting native Qwen video evidence with question: %s and video path: %s",
            question,
            video_path,
        )
        local_video_path = self._ensure_local_video(video_path)
        evidence_refs = [local_video_path]
        failures: List[str] = []

        if self._video_file_fits_native_payload(local_video_path):
            semantic = self._ask_with_native_video_with_burst_retry(
                local_video_path,
                question,
                system_prompt=system_prompt,
            ).strip()
            return {
                "modality": "video",
                "raw_observation": semantic,
                "missing_facts": [],
                "evidence_status": "final" if semantic else "partial",
                "can_finalize": bool(semantic),
                "failure_reason": "",
            }

        artifact_dir = self._native_video_artifact_dir(local_video_path)
        evidence_refs.append(str(artifact_dir))
        segment_answers: List[Dict[str, Any]] = []
        manifest_path = artifact_dir / "manifest.json"

        try:
            segments = self._split_native_video_segments(
                local_video_path,
                artifact_dir,
            )
        except Exception as exc:
            failures.append(f"segment_split failed: {type(exc).__name__}: {exc}")
            return {
                "modality": "video",
                "raw_observation": "",
                "missing_facts": ["video segment split failed"],
                "evidence_status": "failed",
                "can_finalize": False,
                "failure_reason": f"{type(exc).__name__}: {exc}",
            }

        for segment in segments:
            evidence_refs.append(segment["clip_path"])
            segment_question = self._segment_question(
                question,
                start_sec=segment["start_sec"],
                end_sec=segment["end_sec"],
                segment_index=segment["segment_index"],
                segment_count=segment["segment_count"],
            )
            try:
                answer = self._ask_with_native_video_with_burst_retry(
                    segment["clip_path"],
                    segment_question,
                    system_prompt=system_prompt,
                ).strip()
                if not answer:
                    raise ValueError("empty native segment response")
                segment_answers.append(
                    {
                        **segment,
                        "question": segment_question,
                        "answer": answer,
                    }
                )
            except Exception as exc:
                failures.append(
                    "segment_native failed for "
                    f"{segment['start_sec']:.3f}-{segment['end_sec']:.3f}s: "
                    f"{type(exc).__name__}: {exc}"
                )

        semantic = ""
        if segment_answers:
            try:
                semantic = self._summarize_native_video_segments(
                    question,
                    segment_answers,
                )
            except Exception as exc:
                failures.append(
                    f"segment_summary failed: {type(exc).__name__}: {exc}"
                )
                semantic = "\n\n".join(
                    (
                        f"[{item['start_sec']:.3f}s - {item['end_sec']:.3f}s] "
                        f"{item['answer']}"
                    )
                    for item in segment_answers
                )

        manifest_payload = {
            "source_video": local_video_path,
            "question": question,
            "segments": segment_answers,
            "failures": failures,
        }
        manifest_path.write_text(
            json.dumps(manifest_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        evidence_refs.append(str(manifest_path))
        can_finalize = bool(segment_answers and semantic)
        evidence_status = "final" if (can_finalize and not failures) else "partial" if can_finalize else "failed"
        return {
            "modality": "video",
            "raw_observation": semantic,
            "missing_facts": failures,
            "evidence_status": evidence_status,
            "can_finalize": can_finalize,
            "failure_reason": "; ".join(failures) if failures else "",
        }

    def ask_question_about_video_native(self, video_path: str, question: str) -> str:
        r"""Ask Qwen directly about the whole video with no fallback chain."""
        payload = self.collect_native_video_evidence(video_path, question)
        return str(payload.get("raw_observation") or "")

    def _ask_with_frame_fallback(
        self,
        local_video_path: str,
        question: str,
    ) -> str:
        video_bytes = self.video_downloader_toolkit.get_video_bytes(
            local_video_path
        )
        agent = ChatAgent(
            system_message=BaseMessage.make_assistant_message(
                role_name="Video Analyst",
                content=(
                    "You answer questions about videos based on sampled "
                    "frames extracted from the video."
                ),
            ),
            model=self.model,
        )
        user_message = BaseMessage.make_user_message(
            role_name="User",
            content=question,
            video_bytes=video_bytes,
        )
        response = agent.step(user_message)
        agent.reset()
        if not response.msgs:
            raise ValueError("Video frame fallback returned no messages.")
        return response.msgs[0].content

    def _ask_with_screenshot_fallback(
        self,
        local_video_path: str,
        question: str,
    ) -> str:
        time_window = _extract_time_window(question)
        if time_window is not None:
            start, end = time_window
            midpoint = (start + end) / 2
            timestamps = sorted({start, midpoint, end})
            images = [_capture_screenshot(local_video_path, ts) for ts in timestamps]
        else:
            images = self.video_downloader_toolkit.get_video_screenshots(
                local_video_path,
                amount=4,
            )

        agent = ChatAgent(
            system_message=BaseMessage.make_assistant_message(
                role_name="Video Screenshot Analyst",
                content=(
                    "You answer questions about videos based on a small set "
                    "of representative screenshots."
                ),
            ),
            model=self.model,
        )
        user_message = BaseMessage.make_user_message(
            role_name="User",
            content=question,
            image_list=images,
        )
        response = agent.step(user_message)
        agent.reset()
        if not response.msgs:
            raise ValueError("Video screenshot fallback returned no messages.")
        return response.msgs[0].content

    def _extract_audio_from_video(self, video_path: str) -> str:
        """Extract audio track from video to a temp WAV file."""
        temp_dir = str(self.video_downloader_toolkit._download_directory)
        os.makedirs(temp_dir, exist_ok=True)
        audio_path = os.path.join(temp_dir, f"audio_{os.path.basename(video_path)}.wav")
        # If already extracted, skip
        if os.path.exists(audio_path):
            return audio_path
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-i", video_path,
                    "-vn", "-acodec", "pcm_s16le",
                    "-ar", "16000", "-ac", "1",
                    audio_path
                ],
                capture_output=True, timeout=120
            )
        except Exception as e:
            logger.warning(f"Failed to extract audio from {video_path}: {e}")
            raise
        return audio_path

    def _ask_with_transcript_fallback(
        self,
        local_video_path: str,
        question: str,
    ) -> str:
        """H2: Fallback using audio transcription."""
        try:
            audio_path = self._extract_audio_from_video(local_video_path)
            with open(audio_path, "rb") as audio_file:
                transcript_response = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    response_format="text",
                    timeout=60,
                )
            transcript = transcript_response.text if hasattr(transcript_response, "text") else str(transcript_response)
            if not transcript:
                raise ValueError("Empty transcript from audio")

            # Answer question using transcript
            agent = ChatAgent(
                system_message=BaseMessage.make_assistant_message(
                    role_name="Video Transcript Analyst",
                    content=(
                        "You answer questions about videos based on the transcript. "
                        "Provide accurate information from the transcript."
                    ),
                ),
                model=self.model,
            )
            user_message = BaseMessage.make_user_message(
                role_name="User",
                content=f"Transcript:\n{transcript}\n\nQuestion: {question}",
            )
            response = agent.step(user_message)
            agent.reset()
            if not response.msgs:
                raise ValueError("Transcript-based analysis returned no messages.")
            return response.msgs[0].content
        except Exception as exc:
            logger.warning(f"Transcript fallback failed for {local_video_path}: {exc}")
            raise

    def ask_question_about_video(self, video_path: str, question: str) -> str:
        r"""Ask a question about a local or remote video.

        H2: Enhanced fallback chain:
        1. Native video understanding
        2. Transcript fallback (audio -> whisper -> answer)
        3. Frame/Screenshot fallback
        4. Error message
        """
        logger.info(
            "Calling video analysis toolkit with question: %s and video path: %s",
            question,
            video_path,
        )
        local_video_path = self._ensure_local_video(video_path)
        compact_question = _compact_question(question)
        errors: list[str] = []
        time_window = _extract_time_window(question)
        prefer_screenshots = time_window is not None

        # Tier 1: Native video understanding (skip if time window specified -
        # going directly to frame/screenshot extraction avoids Qwen timeout on
        # long videos with time-windowed questions)
        if not prefer_screenshots:
            try:
                response = self._ask_with_native_video(local_video_path, compact_question)
                if response:
                    return response
            except Exception as exc:
                errors.append(f"native={exc}")
                logger.warning(
                    "Native Qwen video request failed for %s, falling back to "
                    "transcript analysis: %s",
                    local_video_path,
                    exc,
                )

        # Tier 2: Transcript fallback (H2 - new)
        for fallback_question in (question, compact_question):
            try:
                response = self._ask_with_transcript_fallback(
                    local_video_path,
                    fallback_question,
                )
                if response:
                    logger.info("Transcript fallback succeeded for %s", local_video_path)
                    return response
            except Exception as exc:
                errors.append(f"transcript={exc}")
                logger.warning(
                    "Transcript fallback failed for %s: %s",
                    local_video_path,
                    exc,
                )

        # Tier 3: Frame/Screenshot fallback (existing)
        for fallback_question in (question, compact_question):
            try:
                if prefer_screenshots:
                    response = self._ask_with_screenshot_fallback(
                        local_video_path,
                        fallback_question,
                    )
                else:
                    response = self._ask_with_frame_fallback(
                        local_video_path,
                        fallback_question,
                    )
                if response:
                    return response
            except Exception as exc:
                if prefer_screenshots:
                    errors.append(f"screenshot={exc}")
                    logger.warning(
                        "Screenshot-based video analysis failed for %s: %s",
                        local_video_path,
                        exc,
                    )
                else:
                    errors.append(f"frame={exc}")
                    logger.warning(
                        "Frame-based video analysis failed for %s: %s",
                        local_video_path,
                        exc,
                    )
            try:
                if prefer_screenshots:
                    response = self._ask_with_frame_fallback(
                        local_video_path,
                        fallback_question,
                    )
                else:
                    response = self._ask_with_screenshot_fallback(
                        local_video_path,
                        fallback_question,
                    )
                if response:
                    return response
            except Exception as exc:
                if prefer_screenshots:
                    errors.append(f"frame={exc}")
                    logger.warning(
                        "Frame-based video analysis failed for %s: %s",
                        local_video_path,
                        exc,
                    )
                else:
                    errors.append(f"screenshot={exc}")
                    logger.warning(
                        "Screenshot-based video analysis failed for %s: %s",
                        local_video_path,
                        exc,
                    )

        if errors:
            return (
                "Video analysis failed after native, transcript, and frame-based fallbacks. "
                f"Use the task text and other tools to continue. Error summary: {' | '.join(errors[:2])}"
            )
        return "Video analysis did not return usable content."

    def get_tools(self) -> List[FunctionTool]:
        return [FunctionTool(self.ask_question_about_video)]
