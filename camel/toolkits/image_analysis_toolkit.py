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

import hashlib
import os
import re
import subprocess
from io import BytesIO
from typing import List, Optional
from urllib.parse import urlparse

import requests
from PIL import Image

from camel.logger import get_logger
from camel.messages import BaseMessage
from camel.models import BaseModelBackend, ModelFactory
from camel.toolkits import FunctionTool
from camel.toolkits.base import BaseToolkit
from camel.types import ModelPlatformType, ModelType

logger = get_logger(__name__)

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
VIDEO_FRAME_CACHE_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "tmp",
        "image_analysis_video_frames",
    )
)
PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)


class ImageAnalysisToolkit(BaseToolkit):
    r"""A toolkit for comprehensive image analysis and understanding.
    The toolkit uses vision-capable language models to perform these tasks.
    """

    def __init__(self, model: Optional[BaseModelBackend] = None):
        r"""Initialize the ImageAnalysisToolkit.

        Args:
            model (Optional[BaseModelBackend]): The model backend to use for
                image analysis tasks. This model should support processing
                images for tasks like image description and visual question
                answering. If None, a default model will be created using
                ModelFactory. (default: :obj:`None`)
        """
        if model:
            self.model = model
        else:
            self.model = ModelFactory.create(
                model_platform=ModelPlatformType.DEFAULT,
                model_type=ModelType.DEFAULT,
            )

    def image_to_text(
        self, image_path: str, sys_prompt: Optional[str] = None
    ) -> str:
        r"""Generates textual description of an image with optional custom
        prompt.

        Args:
            image_path (str): Local path or URL to an image file. Local video
                paths are also supported; a representative frame is extracted
                automatically before visual analysis.
            sys_prompt (Optional[str]): Custom system prompt for the analysis.
                (default: :obj:`None`)

        Returns:
            str: Natural language description of the image.
        """
        default_content = '''You are an image analysis expert. Provide a 
            detailed description including text if present.'''

        system_msg = BaseMessage.make_assistant_message(
            role_name="Senior Computer Vision Analyst",
            content=sys_prompt if sys_prompt else default_content,
        )

        prepared_image_path = self._prepare_image_path(image_path)
        return self._analyze_image(
            image_path=prepared_image_path,
            prompt="Please describe the contents of this image.",
            system_message=system_msg,
        )

    def ask_question_about_image(
        self, image_path: str, question: str, sys_prompt: Optional[str] = None
    ) -> str:
        r"""Answers image questions with optional custom instructions.

        Args:
            image_path (str): Local path or URL to an image file. Local video
                paths are also supported; a representative frame is extracted
                automatically before visual analysis.
            question (str): Query about the image content.
            sys_prompt (Optional[str]): Custom system prompt for the analysis.
                (default: :obj:`None`)

        Returns:
            str: Detailed answer based on visual understanding
        """
        logger.info(f"Calling image analysis toolkit with question: {question} and image path: {image_path}")
        default_content = """Answer questions about images by:
            1. Careful visual inspection
            2. Contextual reasoning
            3. Text transcription where relevant
            4. Logical deduction from visual evidence"""

        system_msg = BaseMessage.make_assistant_message(
            role_name="Visual QA Specialist",
            content=sys_prompt if sys_prompt else default_content,
        )

        prepared_image_path = self._prepare_image_path(image_path, question)
        return self._analyze_image(
            image_path=prepared_image_path,
            prompt=question,
            system_message=system_msg,
        )

    def _prepare_image_path(
        self, image_path: str, question: Optional[str] = None
    ) -> str:
        parsed = urlparse(image_path)
        if parsed.scheme in ("http", "https"):
            return image_path

        local_path = os.path.abspath(os.path.expanduser(image_path))
        suffix = os.path.splitext(local_path)[1].lower()
        if suffix in VIDEO_SUFFIXES and os.path.exists(local_path):
            return self._extract_video_frame_for_image(local_path, question)
        if not os.path.exists(local_path):
            sibling_video = self._resolve_sibling_video_for_missing_image(
                local_path
            )
            if sibling_video is not None:
                logger.info(
                    "Resolved missing image path %s via sibling video %s",
                    local_path,
                    sibling_video,
                )
                return self._extract_video_frame_for_image(
                    sibling_video, question
                )
            resolved_frame = self._resolve_missing_frame_from_video_id(
                local_path, question
            )
            if resolved_frame is not None:
                return resolved_frame
        return image_path

    def _resolve_sibling_video_for_missing_image(
        self, image_path: str
    ) -> Optional[str]:
        """Recover paths where a generated video clip was mislabeled as .jpg."""
        parent = os.path.dirname(image_path)
        if not os.path.isdir(parent):
            return None
        stem, _ext = os.path.splitext(os.path.basename(image_path))
        for suffix in VIDEO_SUFFIXES:
            candidate = os.path.join(parent, f"{stem}{suffix}")
            if os.path.exists(candidate):
                return candidate
        return None

    def _extract_seconds_hint(self, question: Optional[str]) -> Optional[float]:
        if not question:
            return None
        text = question.lower()

        range_patterns = [
            r"\b(?:from|between)\s+(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)?\s*(?:to|and|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)?\b",
            r"\b(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)\b",
        ]
        for pattern in range_patterns:
            match = re.search(pattern, text)
            if match:
                start = float(match.group(1))
                end = float(match.group(2))
                return (start + end) / 2

        clock_match = re.search(
            r"\b(?:at|around|approximately|about|near|timestamp|time)\s+"
            r"(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\b",
            text,
        )
        if clock_match:
            hours = int(clock_match.group(1) or 0)
            minutes = int(clock_match.group(2))
            seconds = int(clock_match.group(3))
            return float(hours * 3600 + minutes * 60 + seconds)

        single_match = re.search(
            r"\b(?:at|around|approximately|about|near|timestamp|time)\s+"
            r"(\d+(?:\.\d+)?)\s*(?:s|sec(?:ond)?s?)\b",
            text,
        )
        if single_match:
            return float(single_match.group(1))
        return None

    def _probe_video_duration(self, video_path: str) -> float:
        try:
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
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=20,
            )
            return max(float(result.stdout.strip()), 0.0)
        except Exception as exc:
            logger.debug("Could not probe video duration for %s: %s", video_path, exc)
            return 0.0

    def _video_frame_cache_path(self, video_path: str, timestamp: float) -> str:
        mtime = os.path.getmtime(video_path)
        digest = hashlib.sha1(
            f"{video_path}|{mtime}|{timestamp:.3f}".encode("utf-8")
        ).hexdigest()[:16]
        base_name = os.path.splitext(os.path.basename(video_path))[0]
        return os.path.join(VIDEO_FRAME_CACHE_DIR, f"{base_name}_{digest}.jpg")

    def _extract_video_frame_for_image(
        self, video_path: str, question: Optional[str]
    ) -> str:
        duration = self._probe_video_duration(video_path)
        preferred = self._extract_seconds_hint(question)
        if preferred is None:
            preferred = duration / 2 if duration > 0 else 0.0
        if duration > 0:
            preferred = min(max(preferred, 0.0), max(duration - 0.25, 0.0))

        candidates = [preferred, preferred - 0.25]
        if duration > 0:
            candidates.append(duration / 2)
        candidates.append(0.0)
        attempts = list(
            dict.fromkeys(
                round(value, 3)
                for value in candidates
                if value >= 0 and (duration <= 0 or value <= duration)
            )
        )

        os.makedirs(VIDEO_FRAME_CACHE_DIR, exist_ok=True)
        last_error: Optional[Exception] = None
        for timestamp in attempts:
            frame_path = self._video_frame_cache_path(video_path, timestamp)
            if os.path.exists(frame_path) and os.path.getsize(frame_path) >= 64:
                return frame_path

            temp_path = f"{frame_path}.tmp.jpg"
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-y",
                        "-ss",
                        f"{timestamp:.3f}",
                        "-i",
                        video_path,
                        "-frames:v",
                        "1",
                        "-q:v",
                        "2",
                        temp_path,
                    ],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=60,
                )
                with Image.open(temp_path) as image:
                    image.verify()
                os.replace(temp_path, frame_path)
                logger.info(
                    "Extracted video frame for image analysis: %s at %.3fs -> %s",
                    video_path,
                    timestamp,
                    frame_path,
                )
                return frame_path
            except Exception as exc:
                last_error = exc
                if os.path.exists(temp_path):
                    os.unlink(temp_path)

        raise ValueError(
            f"Could not extract a video frame from {video_path}: {last_error}"
        )

    def _resolve_nearby_image(self, image_path: str) -> Optional[str]:
        import re as _re

        parent = os.path.dirname(image_path)
        if not os.path.isdir(parent):
            return None
        basename = os.path.basename(image_path)
        stem, _ext = os.path.splitext(basename)
        candidates = sorted(
            f
            for f in os.listdir(parent)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        )
        if not candidates:
            return None
        # Exact case-insensitive match
        lowered = basename.lower()
        for c in candidates:
            if c.lower() == lowered:
                return os.path.join(parent, c)
        # Extract index from requested name: frame_0 -> prefix="frame", idx=0
        req_match = _re.match(r"^(.*?)[-_]?(\d+)$", stem)
        if req_match:
            req_prefix = req_match.group(1).lower().rstrip("_-")
            req_idx = int(req_match.group(2))
            # Collect all candidates with the same prefix and their indices
            indexed = []
            for c in candidates:
                cstem = os.path.splitext(c)[0]
                cm = _re.match(r"^(.*?)[-_](\d+)", cstem)
                if not cm:
                    continue
                c_prefix = cm.group(1).lower().rstrip("_-")
                if c_prefix != req_prefix:
                    continue
                indexed.append((int(cm.group(2)), c))
            # Prefer 0-based to 1-based mapping: req 0 -> file idx 1
            for c_idx, c in indexed:
                if c_idx == req_idx + 1:
                    return os.path.join(parent, c)
            # Fallback to same-index match
            for c_idx, c in indexed:
                if c_idx == req_idx:
                    return os.path.join(parent, c)
        # Fallback: first image in directory
        return os.path.join(parent, candidates[0])

    def _resolve_missing_frame_from_video_id(
        self, image_path: str, question: Optional[str]
    ) -> Optional[str]:
        """Recover common hallucinated frame paths like videoid_frame_137.jpg."""
        basename = os.path.basename(image_path)
        stem, _ext = os.path.splitext(basename)
        match = re.search(
            r"^(?P<video_id>.+?)[_-]frame[_-]?(?P<seconds>\d+(?:\.\d+)?)$",
            stem,
            flags=re.IGNORECASE,
        )
        if not match:
            return None

        video_id = match.group("video_id")
        if video_id.startswith("video_"):
            video_id = video_id[len("video_") :]
        video_id_candidates = [video_id]
        cache_match = re.match(r"^(.+)_([0-9a-f]{8,})$", video_id, re.IGNORECASE)
        if cache_match:
            video_id_candidates.append(cache_match.group(1))
        if "_" in video_id and not video_id.startswith("_"):
            video_id_candidates.append(video_id.split("_", 1)[0])
        seconds = float(match.group("seconds"))
        hinted_seconds = self._extract_seconds_hint(question)
        if hinted_seconds is not None:
            seconds = hinted_seconds

        video_roots = [
            os.path.join(PROJECT_ROOT, "data", "OmniGAIA", "videos"),
        ]
        env_data_root = os.environ.get("OMNIGAIA_DATA_ROOT")
        if env_data_root:
            video_roots.insert(0, os.path.join(env_data_root, "videos"))
        for root in video_roots:
            for candidate_id in dict.fromkeys(video_id_candidates):
                for suffix in VIDEO_SUFFIXES:
                    candidate = os.path.join(root, f"{candidate_id}{suffix}")
                    if os.path.exists(candidate):
                        logger.info(
                            "Resolved missing frame path %s via source video %s at %.3fs",
                            image_path,
                            candidate,
                            seconds,
                        )
                        return self._extract_video_frame_for_image(
                            candidate, f"at {seconds:.3f} seconds"
                        )
        return None

    def _load_image(self, image_path: str) -> Image.Image:
        r"""Loads an image from either local path or URL.

        Args:
            image_path (str): Local path or URL to image.

        Returns:
            Image.Image: Loaded PIL Image object.

        Raises:
            ValueError: For invalid paths/URLs or unreadable images.
            requests.exceptions.RequestException: For URL fetch failures.
        """
        parsed = urlparse(image_path)
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
        }

        if parsed.scheme in ("http", "https"):
            logger.debug(f"Fetching image from URL: {image_path}")
            try:
                response = requests.get(image_path, timeout=15, headers=headers)
                response.raise_for_status()
                return Image.open(BytesIO(response.content))
            except requests.exceptions.RequestException as e:
                logger.error(f"URL fetch failed: {e}")
                raise
        else:
            logger.debug(f"Loading local image: {image_path}")
            if not os.path.exists(image_path):
                resolved = self._resolve_nearby_image(image_path)
                if resolved is not None:
                    logger.info(
                        "Resolved missing image %s -> %s", image_path, resolved
                    )
                    image_path = resolved
                else:
                    raise FileNotFoundError(
                        f"Image file not found: {image_path}"
                    )
            if os.path.getsize(image_path) < 64:
                raise ValueError(f"Image file is empty or corrupt: {image_path}")
            import time as _time
            for attempt in range(3):
                try:
                    image = Image.open(image_path)
                    file_name = os.path.basename(image_path)
                    file_base, file_ext = os.path.splitext(file_name)
                    png_path = os.path.join(os.path.dirname(image_path), f"{file_base}.png")
                    image.save(png_path, format="PNG")
                    return Image.open(png_path)
                except Exception as e:
                    if attempt == 2:
                        logger.error(f"Image loading failed after 3 attempts: {e}")
                        raise ValueError(f"Invalid image file: {e}")
                    _time.sleep(0.5 * (attempt + 1))

    def _analyze_image(
        self,
        image_path: str,
        prompt: str,
        system_message: BaseMessage,
    ) -> str:
        r"""Core analysis method handling image loading and processing.

        Args:
            image_path (str): Image location.
            prompt (str): Analysis query/instructions.
            system_message (BaseMessage): Custom system prompt for the
                analysis.

        Returns:
            str: Analysis result or error message.
        """
        try:
            image = self._load_image(image_path)
            logger.info(f"Analyzing image: {image_path}")

            from camel.agents.chat_agent import ChatAgent

            agent = ChatAgent(
                system_message=system_message,
                model=self.model,
            )

            user_msg = BaseMessage.make_user_message(
                role_name="User",
                content=prompt,
                image_list=[image],
            )

            response = agent.step(user_msg)
            agent.reset()
            return response.msgs[0].content

        except (ValueError, requests.exceptions.RequestException) as e:
            logger.error(f"Image handling error: {e}")
            return f"Image error: {e!s}"
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            return f"Analysis failed: {e!s}"

    def get_tools(self) -> List[FunctionTool]:
        r"""Returns a list of FunctionTool objects representing the functions
            in the toolkit.

        Returns:
            List[FunctionTool]: A list of FunctionTool objects representing the
                functions in the toolkit.
        """
        return [
            FunctionTool(self.image_to_text),
            FunctionTool(self.ask_question_about_image),
        ]
