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

import base64
import hashlib
import os
import re
import subprocess
from typing import List, Optional
from urllib.parse import urlparse

import ffmpeg
import requests

from camel.logger import get_logger
from camel.models import BaseModelBackend
from camel.toolkits.base import BaseToolkit
from camel.toolkits.function_tool import FunctionTool
from camel.utils.qwen_runtime import (
    bytes_to_data_url,
    create_qwen_client,
    create_qwen_model_backend,
    file_to_data_url,
    guess_mime_type,
    resolve_qwen_runtime_config,
)

logger = get_logger(__name__)


_AUDIO_EXTENSIONS = {
    ".aac",
    ".aiff",
    ".flac",
    ".m4a",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".webm",
    ".wma",
}
_VIDEO_EXTENSIONS = {
    ".avi",
    ".flv",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".webm",
    ".wmv",
}

_PROJECT_TMP_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "tmp")
)


class AudioAnalysisToolkit(BaseToolkit):
    r"""Toolkit for asking questions about audio with a Qwen endpoint."""

    def __init__(
        self,
        cache_dir: Optional[str] = None,
        audio_reasoning_model: Optional[BaseModelBackend] = None,
        qwen_model_name: Optional[str] = None,
        qwen_api_base_url: Optional[str] = None,
        qwen_api_key: Optional[str] = None,
        port: Optional[int] = None,
        host: str = "localhost",
        timeout: Optional[float] = None,
    ) -> None:
        self.cache_dir = cache_dir or "tmp/"
        self.runtime_config = resolve_qwen_runtime_config(
            model_name=qwen_model_name,
            api_base_url=qwen_api_base_url,
            api_key=qwen_api_key,
            port=port,
            host=host,
            timeout=timeout,
        )
        self.model = audio_reasoning_model or create_qwen_model_backend(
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
        )

    def _parse_time_fragment(
        self,
        audio_path: str,
    ) -> tuple[str, Optional[tuple[float, Optional[float]]]]:
        parsed = urlparse(audio_path)
        fragment = parsed.fragment
        if not fragment:
            return audio_path, None

        path_without_fragment = audio_path.rsplit("#", 1)[0]
        match = re.fullmatch(
            r"t=(\d+(?:\.\d+)?)(?:,(\d+(?:\.\d+)?))?",
            fragment.strip(),
        )
        if not match:
            return path_without_fragment, None

        start = float(match.group(1))
        end = float(match.group(2)) if match.group(2) is not None else None
        if end is not None and end <= start:
            raise ValueError(
                f"Invalid audio time fragment in {audio_path!r}: end <= start"
            )
        return path_without_fragment, (start, end)

    def _extract_wav(
        self,
        source_path: str,
        time_window: Optional[tuple[float, Optional[float]]] = None,
    ) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        start, end = time_window or (None, None)
        cache_key = f"{source_path}|{start}|{end}|{os.path.getmtime(source_path)}"
        digest = hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:16]
        base_name = os.path.splitext(os.path.basename(source_path))[0]
        output_path = os.path.join(self.cache_dir, f"{base_name}_{digest}.wav")
        if os.path.exists(output_path) and os.path.getsize(output_path) >= 64:
            return output_path

        command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
        if start is not None:
            command.extend(["-ss", f"{start:.3f}"])
        command.extend(["-i", source_path])
        if start is not None and end is not None:
            command.extend(["-t", f"{end - start:.3f}"])
        command.extend(
            [
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                output_path,
            ]
        )

        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            stderr = (exc.stderr or "").strip()
            raise ValueError(
                f"Failed to extract WAV audio from {source_path}: {stderr}"
            ) from exc

        if not os.path.exists(output_path) or os.path.getsize(output_path) < 64:
            raise ValueError(f"Extracted audio is empty or corrupt: {output_path}")
        return output_path

    def _prepare_audio_path(self, audio_path: str) -> str:
        parsed_url = urlparse(audio_path)
        is_url = all([parsed_url.scheme, parsed_url.netloc])
        if is_url:
            return audio_path

        local_path, time_window = self._parse_time_fragment(audio_path)
        local_path = self._resolve_local_media_path(local_path)
        if not os.path.exists(local_path):
            raise FileNotFoundError(f"Audio file not found: {local_path}")

        suffix = os.path.splitext(local_path)[1].lower()
        needs_extraction = suffix in _VIDEO_EXTENSIONS or time_window is not None
        if not needs_extraction:
            return local_path

        prepared_path = self._extract_wav(local_path, time_window)
        logger.info(
            "Prepared audio-compatible WAV %s from %s",
            prepared_path,
            audio_path,
        )
        return prepared_path

    def _resolve_local_media_path(self, local_path: str) -> str:
        expanded_path = os.path.abspath(os.path.expanduser(local_path))
        if os.path.exists(expanded_path):
            return expanded_path

        basename = os.path.basename(local_path)
        if not basename:
            return expanded_path

        search_roots = [
            _PROJECT_TMP_DIR,
            os.path.abspath(os.path.join(os.getcwd(), "tmp")),
        ]
        seen_roots = set()
        for root in search_roots:
            if root in seen_roots or not os.path.isdir(root):
                continue
            seen_roots.add(root)
            for dirpath, _dirnames, filenames in os.walk(root):
                if basename not in filenames:
                    continue
                resolved_path = os.path.join(dirpath, basename)
                logger.info(
                    "Resolved missing local audio path %s -> %s",
                    local_path,
                    resolved_path,
                )
                return resolved_path
        return expanded_path

    def get_audio_duration(self, file_path: str) -> Optional[float]:
        try:
            probe = ffmpeg.probe(file_path)
            return float(probe["format"]["duration"])
        except Exception:
            return None

    def _read_audio_bytes(self, audio_path: str) -> bytes:
        parsed_url = urlparse(audio_path)
        is_url = all([parsed_url.scheme, parsed_url.netloc])
        if is_url:
            response = requests.get(audio_path, timeout=30)
            response.raise_for_status()
            return response.content

        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        if os.path.getsize(audio_path) < 64:
            raise ValueError(f"Audio file is empty or corrupt: {audio_path}")

        import time as _time
        for attempt in range(3):
            try:
                with open(audio_path, "rb") as audio_file:
                    return audio_file.read()
            except Exception as e:
                if attempt == 2:
                    raise ValueError(f"Failed to read audio after 3 attempts: {e}")
                _time.sleep(0.5 * (attempt + 1))

    def _get_audio_format(self, audio_path: str) -> str:
        path_without_fragment = audio_path.rsplit("#", 1)[0]
        suffix = (
            path_without_fragment.rsplit(".", 1)[-1].lower()
            if "." in path_without_fragment
            else "wav"
        )
        if suffix == "m4a":
            return "mp4"
        return suffix

    def _ask_with_audio_url(
        self,
        audio_path: str,
        question: str,
        audio_bytes: bytes,
    ) -> str:
        audio_data_url = bytes_to_data_url(
            audio_bytes,
            guess_mime_type(audio_path, "audio/wav"),
        )
        response = self.client.chat.completions.create(
            model=self.runtime_config.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant specializing in "
                        "audio analysis."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "audio_url",
                            "audio_url": {"url": audio_data_url},
                        },
                    ],
                },
            ],
        )
        return response.choices[0].message.content or ""

    def _ask_with_input_audio(
        self,
        question: str,
        audio_bytes: bytes,
        audio_format: str,
    ) -> str:
        encoded_string = base64.b64encode(audio_bytes).decode("utf-8")
        response = self.client.chat.completions.create(
            model=self.runtime_config.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant specializing in "
                        "audio analysis."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": encoded_string,
                                "format": audio_format,
                            },
                        },
                    ],
                },
            ],
        )
        return response.choices[0].message.content or ""

    def _wrap_audio_as_video(self, audio_path: str) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_key = f"audio-video|{audio_path}|{os.path.getmtime(audio_path)}"
        digest = hashlib.sha1(cache_key.encode("utf-8")).hexdigest()[:16]
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        output_path = os.path.join(
            self.cache_dir, f"{base_name}_{digest}_audio.mp4"
        )
        if os.path.exists(output_path) and os.path.getsize(output_path) >= 64:
            return output_path

        base_command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=320x240:r=1",
            "-i",
            audio_path,
            "-shortest",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
        ]
        encoders = (["-c:v", "libx264", "-tune", "stillimage"], ["-c:v", "mpeg4"])
        last_error = ""
        for encoder_args in encoders:
            command = [*base_command, *encoder_args, output_path]
            try:
                subprocess.run(command, check=True, capture_output=True, text=True)
                if os.path.exists(output_path) and os.path.getsize(output_path) >= 64:
                    return output_path
            except subprocess.CalledProcessError as exc:
                last_error = (exc.stderr or "").strip()

        raise ValueError(
            f"Failed to wrap audio as a video-compatible MP4: {last_error}"
        )

    def _ask_with_audio_as_video(self, audio_path: str, question: str) -> str:
        video_path = self._wrap_audio_as_video(audio_path)
        video_data_url = file_to_data_url(video_path, "video/mp4")
        response = self.client.chat.completions.create(
            model=self.runtime_config.model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant specializing in audio "
                        "analysis. The user may provide the audio inside a "
                        "black-screen video; answer from the soundtrack."
                    ),
                },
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
        )
        return response.choices[0].message.content or ""

    def ask_question_about_audio(self, audio_path: str, question: str) -> str:
        r"""Ask a question about local or remote audio."""
        logger.info(
            "Calling audio analysis toolkit with question: %s and audio path: %s",
            question,
            audio_path,
        )

        prepared_audio_path = self._prepare_audio_path(audio_path)
        audio_bytes = self._read_audio_bytes(prepared_audio_path)
        audio_format = self._get_audio_format(prepared_audio_path)
        duration = self.get_audio_duration(prepared_audio_path)

        errors = []
        for handler_name, handler in (
            ("audio_as_video", self._ask_with_audio_as_video),
            ("audio_url", self._ask_with_audio_url),
            ("input_audio", self._ask_with_input_audio),
        ):
            try:
                if handler_name == "audio_as_video":
                    response = handler(prepared_audio_path, question)
                elif handler_name == "audio_url":
                    response = handler(prepared_audio_path, question, audio_bytes)
                else:
                    response = handler(question, audio_bytes, audio_format)
                if duration is not None:
                    response += f"\n\nAudio duration: {duration} seconds"
                if prepared_audio_path != audio_path:
                    response += f"\n\nPrepared audio path: {prepared_audio_path}"
                return response
            except Exception as exc:
                errors.append(f"{handler_name}: {exc}")
                logger.warning(
                    "Qwen audio request via %s failed for %s: %s",
                    handler_name,
                    prepared_audio_path,
                    exc,
                )

        return "Audio analysis failed: " + " | ".join(errors)

    def get_tools(self) -> List[FunctionTool]:
        return [FunctionTool(self.ask_question_about_audio)]
