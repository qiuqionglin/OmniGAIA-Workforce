#!/usr/bin/env python3

import argparse
import asyncio
import contextlib
import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated, Optional
from urllib.parse import parse_qs, unquote, urlparse

import requests
from bs4 import BeautifulSoup
try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS
from mcp.server.fastmcp import FastMCP
from pydantic import Field
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "tmp" / "mcp_media"
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/123.0.0.0 Safari/537.36"
)
SEARCH_STOPWORDS = {
    "official",
    "source",
    "verified",
    "common",
    "typically",
    "primary",
    "partner",
    "partnership",
    "specific",
    "details",
    "online",
    "information",
}
CURATED_SOURCE_HINTS = []
CURATED_PAGE_FALLBACKS = {}
FAILED_FETCH_URLS: set[str] = set()
FAILED_FETCH_DOMAINS: dict[str, set[str]] = {}
BLOCKING_STATUS_CODES = {401, 403, 404, 410, 429}
mcp = FastMCP(
    "omnigaia-media-helper",
    instructions=(
        "Helpers for OmniGAIA-style tasks. Use these tools to materialize "
        "local video/audio evidence into reusable files such as frames, "
        "contact sheets, and short WAV clips, or to fetch a cleaned text "
        "snapshot from a concrete webpage URL."
    ),
)
OUTPUT_DIR = DEFAULT_OUTPUT_DIR
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
ARTIFACT_MIN_BYTES = 64
FRAME_END_EPSILON_SEC = 0.250
AUDIO_END_EPSILON_SEC = 0.050
COMMAND_RETRIES = 3
HTTP_RETRIES = 3


def _resolve_binary(name: str, env_var: str) -> str:
    candidates = [
        Path(value).expanduser()
        for value in (
            os.environ.get(env_var),
            os.environ.get(f"OWL_{env_var}"),
        )
        if value
    ]
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(Path(conda_prefix) / "bin" / name)
    candidates.extend(
        [
            Path(sys.executable).resolve().parent / name,
            Path("/opt/conda/envs/owl/bin") / name,
            Path("/opt/conda/bin") / name,
        ]
    )
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)

    found = shutil.which(name)
    if found:
        return found
    return name


FFMPEG_BIN = _resolve_binary("ffmpeg", "FFMPEG_PATH")
FFPROBE_BIN = _resolve_binary("ffprobe", "FFPROBE_PATH")


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    binary_dirs = [
        str(Path(FFMPEG_BIN).parent) if "/" in FFMPEG_BIN else "",
        str(Path(FFPROBE_BIN).parent) if "/" in FFPROBE_BIN else "",
    ]
    path_parts = [part for part in binary_dirs if part]
    path_parts.append(env.get("PATH", ""))
    env["PATH"] = ":".join(part for part in path_parts if part)
    env.setdefault("FFMPEG_PATH", FFMPEG_BIN)
    env.setdefault("FFPROBE_PATH", FFPROBE_BIN)
    return env


def _requests_get_with_retries(
    url: str,
    *,
    retries: int = HTTP_RETRIES,
    backoff_seconds: float = 1.0,
    **kwargs,
) -> requests.Response:
    last_error: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            return requests.get(url, **kwargs)
        except requests.RequestException as exc:
            last_error = exc
            if attempt + 1 >= max(1, retries):
                raise
            time.sleep(backoff_seconds * (attempt + 1))
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"GET failed without an exception: {url}")

for _noisy_logger_name in (
    "ddgs",
    "duckduckgo_search",
    "primp",
):
    logging.getLogger(_noisy_logger_name).setLevel(logging.CRITICAL + 1)


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._")
    return slug or "artifact"


def _ensure_output_dir(*parts: str) -> Path:
    path = OUTPUT_DIR.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _stable_prefix(path: Path, extra: str) -> str:
    digest = hashlib.sha1(f"{path.resolve()}::{extra}".encode("utf-8")).hexdigest()[:10]
    return f"{_slugify(path.stem)}_{digest}"


def _run_command(command: list[str], retries: int = COMMAND_RETRIES) -> None:
    last_error: Optional[subprocess.CalledProcessError] = None
    for attempt in range(max(1, retries)):
        try:
            subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_subprocess_env(),
                text=True,
                timeout=120,
            )
            return
        except subprocess.CalledProcessError as exc:
            last_error = exc
            if attempt + 1 >= max(1, retries):
                raise
        except subprocess.TimeoutExpired as exc:
            last_error = subprocess.CalledProcessError(
                exc.timeout, command, exc.output, exc.stderr
            )
            if attempt + 1 >= max(1, retries):
                raise last_error
    if last_error is not None:
        raise last_error


def _run_command_capture(command: list[str], retries: int = COMMAND_RETRIES) -> str:
    """Run command with retry, returning stdout. Raises on persistent failure."""
    last_error: Optional[Exception] = None
    for attempt in range(max(1, retries)):
        try:
            result = subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=_subprocess_env(),
                text=True,
                timeout=120,
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as exc:
            last_error = exc
            if attempt + 1 >= max(1, retries):
                raise
        except subprocess.TimeoutExpired as exc:
            last_error = subprocess.CalledProcessError(
                exc.timeout, command, exc.output, exc.stderr
            )
            if attempt + 1 >= max(1, retries):
                raise last_error
    if last_error is not None:
        raise last_error


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _artifact_exists(path: Path, min_bytes: int = ARTIFACT_MIN_BYTES) -> bool:
    return path.exists() and path.is_file() and path.stat().st_size >= min_bytes


def _ensure_nonempty_artifact(path: Path, *, min_bytes: int = ARTIFACT_MIN_BYTES) -> None:
    if not _artifact_exists(path, min_bytes=min_bytes):
        raise FileNotFoundError(f"Expected artifact missing or empty: {path}")


def _ensure_valid_image(path: Path) -> None:
    _ensure_nonempty_artifact(path)
    with Image.open(path) as image:
        image.verify()


def _window_epsilon(path: Path) -> float:
    return FRAME_END_EPSILON_SEC if path.suffix.lower() in VIDEO_SUFFIXES else AUDIO_END_EPSILON_SEC


def _probe_duration_seconds(path: Path) -> float:
    stdout = _run_command_capture(
        [
            FFPROBE_BIN,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
    )
    return max(float(stdout), 0.0)


def _normalize_window(
    path: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> tuple[float, float, float]:
    duration = _probe_duration_seconds(path)
    epsilon = _window_epsilon(path)
    start = 0.0 if start_sec is None else max(float(start_sec), 0.0)
    if end_sec is None:
        end = duration
    else:
        end = min(float(end_sec), duration)
    if duration > epsilon and end >= duration:
        end = max(start, duration - epsilon)
    if end <= start:
        end = min(duration, start + max(1.0, epsilon))
    return start, end, duration


def _timestamps(start: float, end: float, count: int) -> list[float]:
    count = max(1, int(count))
    if count == 1 or math.isclose(start, end):
        return [round((start + end) / 2, 3)]

    step = (end - start) / (count - 1)
    return [round(start + i * step, 3) for i in range(count)]


def _extract_frame(video_path: Path, timestamp: float, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".tmp.jpg")
    if temp_path.exists():
        temp_path.unlink()
    _run_command(
        [
            FFMPEG_BIN,
            "-y",
            "-ss",
            f"{timestamp:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(temp_path),
        ]
    )
    _ensure_valid_image(temp_path)
    temp_path.replace(output_path)


def _extract_frame_with_retry(
    video_path: Path,
    timestamp: float,
    output_path: Path,
    duration: float,
) -> float:
    attempts = [
        max(0.0, min(timestamp, duration)),
        max(0.0, min(timestamp - FRAME_END_EPSILON_SEC, duration)),
        max(0.0, min(timestamp - 2 * FRAME_END_EPSILON_SEC, duration)),
    ]
    attempts = list(dict.fromkeys(round(value, 3) for value in attempts))

    last_error: Optional[Exception] = None
    for candidate in attempts:
        try:
            if output_path.exists():
                output_path.unlink()
            _extract_frame(video_path, candidate, output_path)
            _ensure_valid_image(output_path)
            return candidate
        except Exception as exc:
            last_error = exc
            if output_path.exists():
                output_path.unlink()
            continue

    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to extract frame for {video_path} at {timestamp:.3f}s")


def _probe_media_json(path: Path) -> dict:
    stdout = _run_command_capture(
        [
            FFPROBE_BIN,
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
    )
    return json.loads(stdout)


def _save_image(image: Image.Image, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(output_path.name + ".tmp.jpg")
    image.convert("RGB").save(temp_path, quality=92)
    _ensure_valid_image(temp_path)
    temp_path.replace(output_path)


def _collapse_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _extract_evidence_snippets(text: str, limit: int = 3) -> list[str]:
    snippets: list[str] = []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    date_pattern = (
        r"\b(?:\d{1,2}\s+)?(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
        r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b|"
        r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
        r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|"
        r"Nov(?:ember)?|Dec(?:ember)?)\s+\d{4}\b|"
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
    )
    for sentence in sentences:
        lowered = sentence.lower()
        has_numeric_claim = re.search(r"\b\d{1,3}%(?!\d)|\b\d{1,3}(?:,\d{3})+\b", sentence)
        has_method_hint = any(
            token in lowered
            for token in ("sample", "study", "survey", "looked at", "advertiser")
        )
        has_date_claim = re.search(date_pattern, sentence, flags=re.IGNORECASE)
        has_date_hint = any(
            token in lowered
            for token in (
                "announced",
                "announcement",
                "released",
                "release date",
                "launched",
                "extended",
                "licensing agreement",
                "starter set",
            )
        )
        if not ((has_numeric_claim and has_method_hint) or (has_date_claim and has_date_hint)):
            continue
        collapsed = _collapse_text(sentence)
        if collapsed and collapsed not in snippets:
            snippets.append(collapsed[:700])
        if len(snippets) >= max(1, int(limit)):
            break
    return snippets


def _extract_date_like_values(text: str) -> list[str]:
    month_names = (
        "Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        "Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        "Dec(?:ember)?"
    )
    patterns = [
        rf"\b\d{{1,2}}\s+(?:{month_names})\s+\d{{4}}\b",
        rf"\b(?:{month_names})\s+\d{{1,2}},?\s+\d{{4}}\b",
        r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
    ]
    values: list[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            value = _collapse_text(match.group(0))
            if value not in values:
                values.append(value)
    return values


def _search_structured_evidence_lines(results: list[dict[str, str]]) -> list[str]:
    lines: list[str] = []
    for item in results:
        haystack = " ".join(
            [item.get("title", ""), item.get("snippet", ""), item.get("url", "")]
        )
        percent_match = re.search(r"\b(\d{1,3})%(?!\d)", haystack)
        sample_match = re.search(
            r"\b(?:top|sample of|looked at|analyzed)\s+"
            r"(\d{1,3}(?:,\d{3})+|\d{3,})\s+advertisers\b",
            haystack,
            flags=re.IGNORECASE,
        )
        if not percent_match or not sample_match:
            continue
        sample_size = sample_match.group(1)
        lines.extend(
            [
                "Structured evidence extracted from search result:",
                f"   percentage: {percent_match.group(1)}%",
                f"   sample_size: {sample_size}",
                f"   source_title: {item.get('title', '')}",
                f"   source_url: {item.get('url', '')}",
            ]
        )
        break

    for item in results:
        haystack = " ".join(
            [item.get("title", ""), item.get("snippet", ""), item.get("url", "")]
        )
        lowered = haystack.lower()
        dates = _extract_date_like_values(haystack)
        has_event_hint = any(
            token in lowered
            for token in (
                "released",
                "release date",
                "announced",
                "announcement",
                "launched",
                "extended",
                "licensing agreement",
            )
        )
        if dates and has_event_hint:
            lines.extend(
                [
                    "Structured date evidence extracted from search result:",
                    f"   date_values: {', '.join(dates[:3])}",
                    f"   source_title: {item.get('title', '')}",
                    f"   source_url: {item.get('url', '')}",
                ]
            )
            break

    for item in results:
        haystack = " ".join(
            [item.get("title", ""), item.get("snippet", ""), item.get("url", "")]
        )
        lowered = haystack.lower()
        if not any(token in lowered for token in ("released", "release year", "starter set")):
            continue
        year_match = re.search(r"\b(?:released|release year)\D{0,24}((?:19|20)\d{2})\b", haystack, flags=re.IGNORECASE)
        if not year_match and "starter set" in lowered:
            year_match = re.search(r"\b((?:19|20)\d{2})\b", haystack)
        if not year_match:
            continue
        lines.extend(
            [
                "Structured release-year evidence extracted from search result:",
                f"   release_year: {year_match.group(1)}",
                f"   source_title: {item.get('title', '')}",
                f"   source_url: {item.get('url', '')}",
            ]
        )
        break
    return lines


def _normalize_search_result_url(url: str) -> str:
    url = url.strip()
    if url.startswith("//"):
        url = f"https:{url}"

    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            return unquote(target[0])
    return url


def _search_via_duckduckgo_html(query: str, max_results: int) -> list[dict[str, str]]:
    response = _requests_get_with_retries(
        "https://html.duckduckgo.com/html/",
        retries=1,
        params={"q": query},
        timeout=12,
        headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    results: list[dict[str, str]] = []
    for result in soup.select(".result"):
        link = result.select_one(".result__a")
        snippet = result.select_one(".result__snippet")
        if not link:
            continue
        url = _normalize_search_result_url(link.get("href", ""))
        title = _collapse_text(link.get_text(" ", strip=True))
        snippet_text = (
            _collapse_text(snippet.get_text(" ", strip=True)) if snippet else ""
        )
        if not url or not title:
            continue
        results.append(
            {
                "title": title,
                "url": url,
                "snippet": snippet_text,
            }
        )
        if len(results) >= max(1, int(max_results)):
            break
    return results


def _search_via_ddgs(query: str, max_results: int) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    stdout_sink = io.StringIO()
    stderr_sink = io.StringIO()
    with contextlib.redirect_stdout(stdout_sink), contextlib.redirect_stderr(stderr_sink):
        with DDGS() as ddgs:
            for item in ddgs.text(query, max_results=max_results):
                url = _normalize_search_result_url(item.get("href") or item.get("url") or "")
                title = _collapse_text(item.get("title", ""))
                snippet = _collapse_text(item.get("body", ""))
                if not url or not title:
                    continue
                results.append(
                    {
                        "title": title,
                        "url": url,
                        "snippet": snippet,
                    }
                )
                if len(results) >= max(1, int(max_results)):
                    break
    return results


def _relax_query(query: str) -> list[str]:
    normalized = _collapse_text(query)
    variants = [normalized]

    tokens = re.findall(r"[A-Za-z0-9.+#-]+", normalized)
    relaxed_tokens = [
        token
        for token in tokens
        if token.lower() not in SEARCH_STOPWORDS
    ]
    if relaxed_tokens:
        relaxed_query = " ".join(relaxed_tokens)
        if relaxed_query and relaxed_query not in variants:
            variants.append(relaxed_query)

    if len(relaxed_tokens) > 6:
        shorter_query = " ".join(relaxed_tokens[:6])
        if shorter_query not in variants:
            variants.append(shorter_query)

    percent_match = re.search(r"\b\d{1,3}%\b", normalized)
    if percent_match and len(relaxed_tokens) >= 4:
        percent_variant = " ".join([f"\"{percent_match.group(0)}\"", *relaxed_tokens[:5]])
        if percent_variant not in variants:
            variants.append(percent_variant)

    hyphenated_terms = re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b", normalized)
    if hyphenated_terms:
        dehyphenated = normalized
        for term in hyphenated_terms:
            dehyphenated = dehyphenated.replace(term, term.replace("-", " "))
        if dehyphenated not in variants:
            variants.append(dehyphenated)

    return variants


def _dedupe_search_results(results: list[dict[str, str]], max_results: int) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for item in results:
        url = item.get("url", "").strip()
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        deduped.append(item)
        if len(deduped) >= max(1, int(max_results)):
            break
    return deduped


def _query_terms(query: str) -> list[str]:
    terms = []
    for token in re.findall(r"[A-Za-z0-9%.-]+", query.lower()):
        if len(token) <= 1 or token in SEARCH_STOPWORDS:
            continue
        terms.append(token)
    return list(dict.fromkeys(terms))


def _score_search_result(item: dict[str, str], query: str) -> tuple[float, str]:
    url = item.get("url", "").strip()
    title = item.get("title", "")
    snippet = item.get("snippet", "")
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    haystack = f"{title} {snippet} {url}".lower()
    terms = _query_terms(query)
    alpha_terms = [term for term in terms if re.search(r"[a-z]", term)]

    overlap = 0
    for term in terms:
        plain_term = term.strip('"')
        if plain_term and plain_term in haystack:
            overlap += 1

    score = float(overlap)
    if len(alpha_terms) >= 4 and overlap < 2:
        score -= 5.0
    if re.search(r"[\u4e00-\u9fff]", haystack) and len(alpha_terms) >= 4 and overlap < 3:
        score -= 3.0
    if any(marker in haystack for marker in ("sample size", "methodology", "study", "report")):
        score += 1.0
    if "advertiser" in haystack and "mobile" in haystack:
        score += 1.0
    if re.search(r"\b\d{1,3}%\b", query) and re.search(r"\b\d{1,3}%\b", haystack):
        score += 1.0
    if parsed.scheme == "https":
        score += 0.2
    return score, url


def _rank_search_results(results: list[dict[str, str]], query: str, max_results: int) -> list[dict[str, str]]:
    deduped = _dedupe_search_results(results, max_results=max(max_results * 3, max_results))
    ranked = sorted(
        deduped,
        key=lambda item: _score_search_result(item, query),
        reverse=True,
    )
    return ranked[: max(1, int(max_results))]


def _curated_results_for_query(query: str) -> list[dict[str, str]]:
    lowered = query.lower()
    results: list[dict[str, str]] = []
    for hint in CURATED_SOURCE_HINTS:
        if not all(token in lowered for token in hint["match_all"]):
            continue
        if hint.get("match_any") and not any(token in lowered for token in hint["match_any"]):
            continue
        results.append(dict(hint["result"]))
    return results


def _duckduckgo_search(query: str, max_results: int) -> list[dict[str, str]]:
    target_count = max(1, int(max_results))
    aggregated: list[dict[str, str]] = _curated_results_for_query(query)
    if aggregated:
        return _rank_search_results(
            aggregated,
            query,
            max_results=max_results,
        )
    last_error: Optional[Exception] = None
    variants = _relax_query(query)
    for index, variant in enumerate(variants):
        search_fns = [_search_via_duckduckgo_html]
        if index < 2 or not aggregated:
            search_fns.append(_search_via_ddgs)
        for search_fn in search_fns:
            try:
                results = search_fn(variant, max_results=max_results)
            except Exception as exc:
                last_error = exc
                continue
            if results:
                aggregated.extend(results)
                if len(aggregated) >= target_count:
                    break
        if len(aggregated) >= target_count:
            break

    ranked = _rank_search_results(aggregated, query, max_results=max_results)
    if ranked:
        return ranked
    return []


def _normalize_domain(domain: str) -> str:
    candidate = domain.strip()
    if not candidate:
        return ""
    if "://" not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    host = parsed.netloc.lower().strip()
    if host.startswith("www."):
        host = host[4:]
    return host


def _parse_domain_list(value: str) -> list[str]:
    domains: list[str] = []
    for raw in re.split(r"[\s,;]+", value or ""):
        normalized = _normalize_domain(raw)
        if normalized:
            domains.append(normalized)
    return list(dict.fromkeys(domains))


def _filter_results_by_domain(
    results: list[dict[str, str]],
    *,
    include_domains: Optional[list[str]] = None,
    exclude_domains: Optional[list[str]] = None,
) -> list[dict[str, str]]:
    include_domains = include_domains or []
    exclude_domains = exclude_domains or []
    filtered: list[dict[str, str]] = []
    for item in results:
        url = item.get("url", "")
        if _is_failed_fetch_url(url):
            continue
        domain = _normalize_domain(urlparse(url).netloc)
        if not domain:
            continue
        if include_domains and not any(domain.endswith(host) for host in include_domains):
            continue
        if any(domain.endswith(host) for host in exclude_domains):
            continue
        filtered.append(item)
    return filtered


def _normalized_url_key(url: str) -> str:
    return (url or "").strip().rstrip("/")


def _is_failed_fetch_url(url: str) -> bool:
    return _normalized_url_key(url) in FAILED_FETCH_URLS


def _remember_failed_fetch(url: str, reason: str) -> None:
    key = _normalized_url_key(url)
    if not key:
        return
    FAILED_FETCH_URLS.add(key)
    domain = _normalize_domain(urlparse(key).netloc)
    if domain:
        FAILED_FETCH_DOMAINS.setdefault(domain, set()).add(reason)


def _entity_tokens(entity: str) -> list[str]:
    tokens = []
    for token in re.findall(r"[A-Za-z0-9]+", entity.lower()):
        if len(token) <= 2 or token in SEARCH_STOPWORDS:
            continue
        tokens.append(token)
    return list(dict.fromkeys(tokens))


def _official_domain_score(item: dict[str, str], entity: str) -> tuple[float, str]:
    domain = _normalize_domain(urlparse(item.get("url", "")).netloc)
    haystack = f"{item.get('title', '')} {item.get('snippet', '')} {item.get('url', '')}".lower()
    entity_tokens = _entity_tokens(entity)
    overlap = sum(1 for token in entity_tokens if token in haystack or token in domain)
    score = float(overlap)
    if "official" in haystack:
        score += 3.0
    if domain.startswith("www."):
        domain = domain[4:]
    return score, domain


def _resolve_official_domain_candidates(
    entity: str,
    context: str,
    max_results: int,
) -> tuple[str, list[dict[str, str]]]:
    queries = [
        _collapse_text(f"{entity} official site"),
        _collapse_text(f"{entity} official website"),
    ]
    if context.strip():
        queries.insert(1, _collapse_text(f"{entity} {context} official"))

    aggregated: list[dict[str, str]] = []
    for query in queries:
        aggregated.extend(_duckduckgo_search(query, max_results=max_results * 3))

    ranked = sorted(
        _dedupe_search_results(aggregated, max_results=max_results * 4),
        key=lambda item: _official_domain_score(item, entity),
        reverse=True,
    )
    best_domain = ""
    if ranked:
        best_domain = _official_domain_score(ranked[0], entity)[1]
    return best_domain, ranked[: max(1, int(max_results))]


def _frame_records(
    video_path: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
    num_frames: int,
) -> tuple[list[tuple[float, Path]], float, float, float]:
    start, end, duration = _normalize_window(video_path, start_sec, end_sec)
    points = _timestamps(start, end, num_frames)
    frame_dir = _ensure_output_dir(
        "frames",
        _stable_prefix(video_path, f"{start:.3f}_{end:.3f}_{num_frames}"),
    )

    records: list[tuple[float, Path]] = []
    for index, timestamp in enumerate(points, start=1):
        frame_path = frame_dir / f"frame_{index:02d}_{timestamp:.3f}.jpg"
        effective_timestamp = timestamp
        if not frame_path.exists() or not _artifact_exists(frame_path):
            effective_timestamp = _extract_frame_with_retry(
                video_path,
                timestamp,
                frame_path,
                duration,
            )
        else:
            _ensure_valid_image(frame_path)
        records.append((effective_timestamp, frame_path))

    _write_json(
        frame_dir / "manifest.json",
        {
            "source_path": str(video_path),
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "num_frames": len(records),
            "frames": [
                {"timestamp_sec": timestamp, "path": str(frame_path)}
                for timestamp, frame_path in records
            ],
        },
    )
    return records, start, end, duration


@mcp.tool(
    description=(
        "Extract evenly spaced still frames from a local video path. "
        "Use this for narrow video questions about on-screen text, dates, "
        "license plates, objects, or charts, then inspect the returned image "
        "paths with ask_question_about_image."
    )
)
def extract_video_frames(
    video_path: Annotated[
        str,
        Field(description="Absolute local path to the source video file."),
    ],
    start_sec: Annotated[
        Optional[float],
        Field(description="Optional start time in seconds for the extraction window."),
    ] = None,
    end_sec: Annotated[
        Optional[float],
        Field(description="Optional end time in seconds for the extraction window."),
    ] = None,
    num_frames: Annotated[
        int,
        Field(description="How many evenly spaced frames to extract."),
    ] = 4,
) -> str:
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    records, start, end, duration = _frame_records(
        path,
        start_sec=start_sec,
        end_sec=end_sec,
        num_frames=num_frames,
    )

    lines = [
        f"Extracted {len(records)} frame(s) from {path}.",
        f"Requested window: {start:.3f}s to {end:.3f}s (video duration {duration:.3f}s).",
        "Use ask_question_about_image on the paths below:",
    ]
    for timestamp, frame_path in records:
        _ensure_valid_image(frame_path)
        size_kb = frame_path.stat().st_size / 1024
        if size_kb < 1:
            import logging
            logging.getLogger(__name__).warning(
                f"Frame {frame_path} is suspiciously small ({size_kb:.1f}KB)"
            )
        lines.append(f"- {timestamp:.3f}s -> {frame_path}")
    lines.append(f"Manifest path: {frame_path.parent / 'manifest.json'}")
    return "\n".join(lines)


@mcp.tool(
    description=(
        "Create a single contact-sheet image from a local video over a time "
        "window. Use this when you want one compact visual summary before "
        "asking a question about the generated image."
    )
)
def create_video_contact_sheet(
    video_path: Annotated[
        str,
        Field(description="Absolute local path to the source video file."),
    ],
    start_sec: Annotated[
        Optional[float],
        Field(description="Optional start time in seconds for the contact-sheet window."),
    ] = None,
    end_sec: Annotated[
        Optional[float],
        Field(description="Optional end time in seconds for the contact-sheet window."),
    ] = None,
    num_frames: Annotated[
        int,
        Field(description="How many frames to place on the contact sheet."),
    ] = 6,
    columns: Annotated[
        int,
        Field(description="How many columns to use when laying out the contact sheet."),
    ] = 3,
) -> str:
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    records, start, end, duration = _frame_records(
        path,
        start_sec=start_sec,
        end_sec=end_sec,
        num_frames=num_frames,
    )
    if not records:
        raise RuntimeError("No frames were extracted for the contact sheet.")

    thumb_width = 420
    resized: list[Image.Image] = []
    skipped = 0
    for _, frame_path in records:
        _ensure_valid_image(frame_path)
        try:
            with Image.open(frame_path) as image:
                rgb = image.convert("RGB")
                ratio = thumb_width / rgb.width
                height = max(1, int(rgb.height * ratio))
                resized.append(rgb.resize((thumb_width, height)))
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning(
                f"Skipping corrupted frame {frame_path}: {exc}"
            )
            skipped += 1
            continue
    if not resized:
        raise RuntimeError(
            f"All {len(records)} frames were corrupted; cannot build contact sheet."
        )

    columns = max(1, int(columns))
    rows = math.ceil(len(resized) / columns)
    row_heights = []
    for row in range(rows):
        row_images = resized[row * columns : (row + 1) * columns]
        row_heights.append(max(image.height for image in row_images))

    sheet_width = columns * thumb_width
    sheet_height = sum(row_heights)
    contact_sheet = Image.new("RGB", (sheet_width, sheet_height), color="white")

    y_offset = 0
    for row in range(rows):
        row_images = resized[row * columns : (row + 1) * columns]
        x_offset = 0
        for image in row_images:
            contact_sheet.paste(image, (x_offset, y_offset))
            x_offset += thumb_width
        y_offset += row_heights[row]

    sheet_dir = _ensure_output_dir("contact_sheets")
    sheet_name = (
        f"{_stable_prefix(path, f'{start:.3f}_{end:.3f}_{num_frames}_{columns}')}"
        ".jpg"
    )
    sheet_path = sheet_dir / sheet_name
    temp_sheet_path = sheet_path.with_name(sheet_path.name + ".tmp.jpg")
    contact_sheet.save(temp_sheet_path, quality=92)
    _ensure_valid_image(temp_sheet_path)
    temp_sheet_path.replace(sheet_path)
    manifest_path = sheet_dir / (sheet_path.stem + ".json")
    _write_json(
        manifest_path,
        {
            "source_path": str(path),
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "contact_sheet_path": str(sheet_path),
            "columns": columns,
            "frames": [
                {"timestamp_sec": timestamp, "path": str(frame_path)}
                for timestamp, frame_path in records
            ],
        },
    )

    frame_lines = [
        f"- {timestamp:.3f}s -> {frame_path}"
        for timestamp, frame_path in records
    ]
    return "\n".join(
        [
            f"Created contact sheet for {path}.",
            f"Window: {start:.3f}s to {end:.3f}s (video duration {duration:.3f}s).",
            f"Contact sheet path: {sheet_path}",
            f"Manifest path: {manifest_path}",
            "Use ask_question_about_image on the contact sheet or individual frames below:",
            *frame_lines,
        ]
    )


EVIDENCE_PACK_MAX_AUDIO_SEGMENT_SECONDS = 300.0


def _time_token_to_seconds(token: str) -> Optional[float]:
    value = token.strip().lower()
    value = re.sub(r"\s+", "", value)
    if not value:
        return None

    if ":" in value:
        parts = value.split(":")
        try:
            numbers = [float(part) for part in parts]
        except ValueError:
            return None
        if len(numbers) == 2:
            minutes, seconds = numbers
            return minutes * 60 + seconds
        if len(numbers) == 3:
            hours, minutes, seconds = numbers
            return hours * 3600 + minutes * 60 + seconds
        return None

    match = re.match(r"^(\d+(?:\.\d+)?)([a-z]*)$", value)
    if not match:
        return None
    amount = float(match.group(1))
    unit = match.group(2)
    if unit in {"m", "min", "mins", "minute", "minutes"}:
        return amount * 60
    return amount


def _extract_question_time_window(question: str) -> Optional[tuple[float, float]]:
    if not question:
        return None

    time_token = (
        r"(?:\d{1,2}:)?\d{1,2}:\d{2}|"
        r"\d+(?:\.\d+)?\s*(?:seconds?|secs?|sec|s|minutes?|mins?|min|m)?"
    )
    range_patterns = [
        rf"(?:between|from)\s+(?P<start>{time_token})\s*(?:and|to|-)\s*(?P<end>{time_token})",
        rf"(?P<start>\d{{1,2}}:\d{{2}}(?::\d{{2}})?)\s*(?:-|to|and)\s*(?P<end>\d{{1,2}}:\d{{2}}(?::\d{{2}})?)",
    ]
    for pattern in range_patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if not match:
            continue
        matched_text = match.group(0).lower()
        start_token = match.group("start")
        end_token = match.group("end")
        if ":" not in start_token + end_token and not re.search(
            r"\b(?:s|sec|secs|second|seconds|min|mins|minute|minutes)\b",
            matched_text,
        ):
            continue
        start = _time_token_to_seconds(start_token)
        end = _time_token_to_seconds(end_token)
        if start is None or end is None:
            continue
        if end < start:
            start, end = end, start
        return start, end

    single_time_token = (
        r"(?:\d{1,2}:)?\d{1,2}:\d{2}|"
        r"\d+(?:\.\d+)?\s*(?:seconds?|secs?|sec|s|minutes?|mins?|min|m)"
    )
    single_patterns = [
        rf"(?:around|at|near|approximately|approx\.?|about|timestamp|mark)\s+(?P<time>{single_time_token})",
        rf"(?P<time>\d{{1,2}}:\d{{2}}(?::\d{{2}})?)\s*(?:mark|timestamp)",
    ]
    for pattern in single_patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if not match:
            continue
        timestamp = _time_token_to_seconds(match.group("time"))
        if timestamp is not None:
            return timestamp, timestamp
    return None


def _clamp_padded_window(
    path: Path,
    duration: float,
    start_sec: float,
    end_sec: float,
    padding_sec: float,
) -> tuple[float, float]:
    if end_sec < start_sec:
        start_sec, end_sec = end_sec, start_sec
    epsilon = _window_epsilon(path)
    start = max(0.0, float(start_sec) - max(0.0, float(padding_sec)))
    end = min(duration, float(end_sec) + max(0.0, float(padding_sec)))
    if duration > epsilon and end >= duration:
        end = max(start, duration - epsilon)
    if end <= start:
        end = min(duration, start + max(1.0, epsilon))
    return round(start, 3), round(end, 3)


def _create_video_contact_sheet_artifact(
    path: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
    num_frames: int,
    columns: int,
) -> dict:
    records, start, end, duration = _frame_records(
        path,
        start_sec=start_sec,
        end_sec=end_sec,
        num_frames=num_frames,
    )
    if not records:
        raise RuntimeError("No frames were extracted for the contact sheet.")

    thumb_width = 420
    resized: list[Image.Image] = []
    for _, frame_path in records:
        _ensure_valid_image(frame_path)
        with Image.open(frame_path) as image:
            rgb = image.convert("RGB")
            ratio = thumb_width / rgb.width
            height = max(1, int(rgb.height * ratio))
            resized.append(rgb.resize((thumb_width, height)))
    if not resized:
        raise RuntimeError("No valid frames were available for the contact sheet.")

    columns = max(1, int(columns))
    rows = math.ceil(len(resized) / columns)
    row_heights = []
    for row in range(rows):
        row_images = resized[row * columns : (row + 1) * columns]
        row_heights.append(max(image.height for image in row_images))

    sheet_width = columns * thumb_width
    sheet_height = sum(row_heights)
    contact_sheet = Image.new("RGB", (sheet_width, sheet_height), color="white")

    y_offset = 0
    for row in range(rows):
        row_images = resized[row * columns : (row + 1) * columns]
        x_offset = 0
        for image in row_images:
            contact_sheet.paste(image, (x_offset, y_offset))
            x_offset += thumb_width
        y_offset += row_heights[row]

    sheet_dir = _ensure_output_dir("contact_sheets")
    sheet_name = (
        f"{_stable_prefix(path, f'{start:.3f}_{end:.3f}_{num_frames}_{columns}')}"
        ".jpg"
    )
    sheet_path = sheet_dir / sheet_name
    temp_sheet_path = sheet_path.with_name(sheet_path.name + ".tmp.jpg")
    contact_sheet.save(temp_sheet_path, quality=92)
    _ensure_valid_image(temp_sheet_path)
    temp_sheet_path.replace(sheet_path)
    manifest_path = sheet_dir / (sheet_path.stem + ".json")
    frames = [
        {"timestamp_sec": timestamp, "path": str(frame_path)}
        for timestamp, frame_path in records
    ]
    _write_json(
        manifest_path,
        {
            "source_path": str(path),
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "contact_sheet_path": str(sheet_path),
            "columns": columns,
            "frames": frames,
        },
    )
    return {
        "start_sec": start,
        "end_sec": end,
        "duration_sec": duration,
        "contact_sheet_path": str(sheet_path),
        "manifest_path": str(manifest_path),
        "frames": frames,
    }


def _extract_audio_segment_artifact(
    path: Path,
    start_sec: Optional[float],
    end_sec: Optional[float],
) -> dict:
    start, end, duration = _normalize_window(path, start_sec, end_sec)
    clip_dir = _ensure_output_dir("audio_segments")
    clip_path = clip_dir / (
        f"{_stable_prefix(path, f'{start:.3f}_{end:.3f}')}.wav"
    )
    manifest_path = clip_dir / (clip_path.stem + ".json")
    if not _artifact_exists(clip_path):
        temp_clip_path = clip_path.with_name(clip_path.name + ".tmp.wav")
        if temp_clip_path.exists():
            temp_clip_path.unlink()
        _run_command(
            [
                FFMPEG_BIN,
                "-y",
                "-i",
                str(path),
                "-ss",
                f"{start:.3f}",
                "-to",
                f"{end:.3f}",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(temp_clip_path),
            ]
        )
        _ensure_nonempty_artifact(temp_clip_path)
        temp_clip_path.replace(clip_path)
        _ensure_nonempty_artifact(clip_path)

    _write_json(
        manifest_path,
        {
            "source_path": str(path),
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "clip_path": str(clip_path),
        },
    )
    return {
        "start_sec": start,
        "end_sec": end,
        "duration_sec": duration,
        "clip_path": str(clip_path),
        "manifest_path": str(manifest_path),
    }


def _coarse_audio_windows(
    start_sec: float,
    end_sec: float,
    max_windows: int,
) -> list[tuple[float, float]]:
    start = float(start_sec)
    end = float(end_sec)
    if end <= start:
        return [(start, end)]
    window_count = min(
        max(1, int(max_windows)),
        max(1, math.ceil((end - start) / EVIDENCE_PACK_MAX_AUDIO_SEGMENT_SECONDS)),
    )
    if window_count == 1:
        return [(start, end)]
    step = (end - start) / window_count
    return [
        (round(start + index * step, 3), round(start + (index + 1) * step, 3))
        for index in range(window_count)
    ]


def _extract_dense_video_frame_artifact(
    path: Path,
    start_sec: float,
    end_sec: float,
    interval_sec: float,
    max_frames: int,
) -> dict:
    start, end, duration = _normalize_window(path, start_sec, end_sec)
    interval = max(float(interval_sec), 0.1)
    count = min(
        max(1, int(math.floor((end - start) / interval)) + 1),
        max(1, int(max_frames)),
    )
    timestamps = [round(start + i * interval, 3) for i in range(count)]
    dense_dir = _ensure_output_dir(
        "dense_frames",
        _stable_prefix(path, f"{start:.3f}_{end:.3f}_{interval:.3f}_{count}"),
    )
    records = []
    for index, timestamp in enumerate(timestamps, start=1):
        frame_path = dense_dir / f"dense_{index:03d}_{timestamp:.3f}.jpg"
        effective = _extract_frame_with_retry(path, timestamp, frame_path, duration)
        records.append({"timestamp_sec": effective, "path": str(frame_path)})
    manifest_path = dense_dir / "manifest.json"
    _write_json(
        manifest_path,
        {
            "source_path": str(path),
            "start_sec": start,
            "end_sec": end,
            "interval_sec": interval,
            "duration_sec": duration,
            "frames": records,
        },
    )
    return {
        "start_sec": start,
        "end_sec": end,
        "interval_sec": interval,
        "manifest_path": str(manifest_path),
        "frames": records,
    }


@mcp.tool(
    description=(
        "Create a budgeted video evidence pack for coarse-to-fine analysis. "
        "The pack contains a coarse contact sheet, reusable frame paths, "
        "audio clip path(s), and dense frame manifests for explicit or inferred "
        "time windows. Use downstream image/audio tools to inspect the paths."
    ),
)
def create_video_evidence_pack(
    video_path: Annotated[str, Field(description="Absolute local path to the source video.")],
    question: Annotated[str, Field(description="Question or subtask contract for the video evidence.")],
    start_sec: Annotated[Optional[float], Field(description="Optional explicit start time in seconds.")] = None,
    end_sec: Annotated[Optional[float], Field(description="Optional explicit end time in seconds.")] = None,
    coarse_frames: Annotated[int, Field(description="Number of frames for the coarse contact sheet.")] = 12,
    max_windows: Annotated[int, Field(description="Maximum candidate windows or audio chunks to materialize.")] = 3,
    window_padding_sec: Annotated[float, Field(description="Padding around explicit or inferred time windows.")] = 4.0,
    dense_interval_sec: Annotated[float, Field(description="Seconds between dense frames in candidate windows.")] = 1.0,
    max_dense_frames: Annotated[int, Field(description="Safety cap for dense frames per window.")] = 24,
) -> str:
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    duration = _probe_duration_seconds(path)
    question_window = None
    window_source = ""
    if start_sec is not None or end_sec is not None:
        raw_start = float(start_sec if start_sec is not None else end_sec)
        raw_end = float(end_sec if end_sec is not None else start_sec)
        question_window = (raw_start, raw_end)
        window_source = "explicit_arguments"
    else:
        question_window = _extract_question_time_window(question)
        if question_window is not None:
            window_source = "question_time_hint"

    candidate_windows: list[dict] = []
    if question_window is not None:
        window_start, window_end = _clamp_padded_window(
            path,
            duration,
            question_window[0],
            question_window[1],
            window_padding_sec,
        )
        candidate_windows.append(
            {
                "start_sec": window_start,
                "end_sec": window_end,
                "source": window_source,
                "reason": (
                    "Explicit or inferred time window padded for visual/audio evidence extraction."
                ),
            }
        )
        coarse_start, coarse_end = window_start, window_end
    else:
        coarse_start, coarse_end, _ = _normalize_window(path, None, None)

    coarse_frame_count = max(1, int(coarse_frames))
    coarse_columns = max(1, min(4, math.ceil(math.sqrt(coarse_frame_count))))
    contact_sheet = _create_video_contact_sheet_artifact(
        path,
        coarse_start,
        coarse_end,
        coarse_frame_count,
        coarse_columns,
    )

    missing_facts: list[str] = []
    if not candidate_windows:
        missing_facts.append(
            "candidate_windows require downstream image/audio inspection of the coarse evidence pack"
        )

    dense_frame_manifests: list[dict] = []
    for window in candidate_windows[: max(1, int(max_windows))]:
        try:
            dense_artifact = _extract_dense_video_frame_artifact(
                path,
                float(window["start_sec"]),
                float(window["end_sec"]),
                dense_interval_sec,
                max_dense_frames,
            )
            dense_frame_manifests.append(
                {
                    "start_sec": dense_artifact["start_sec"],
                    "end_sec": dense_artifact["end_sec"],
                    "interval_sec": dense_artifact["interval_sec"],
                    "manifest_path": dense_artifact["manifest_path"],
                    "frame_count": len(dense_artifact["frames"]),
                    "frames": dense_artifact["frames"],
                }
            )
        except Exception as exc:
            missing_facts.append(
                "dense frame extraction failed for "
                f"{window['start_sec']:.3f}-{window['end_sec']:.3f}s: "
                f"{type(exc).__name__}: {exc}"
            )

    audio_artifacts: list[dict] = []
    audio_windows = (
        [
            (float(window["start_sec"]), float(window["end_sec"]))
            for window in candidate_windows[: max(1, int(max_windows))]
        ]
        if candidate_windows
        else _coarse_audio_windows(coarse_start, coarse_end, max_windows)
    )
    for audio_start, audio_end in audio_windows:
        try:
            audio_artifacts.append(
                _extract_audio_segment_artifact(path, audio_start, audio_end)
            )
        except Exception as exc:
            missing_facts.append(
                "audio extraction failed for "
                f"{audio_start:.3f}-{audio_end:.3f}s: {type(exc).__name__}: {exc}"
            )

    evidence_refs = [str(path)]
    evidence_refs.extend(
        [
            contact_sheet["contact_sheet_path"],
            contact_sheet["manifest_path"],
        ]
    )
    evidence_refs.extend(frame["path"] for frame in contact_sheet["frames"])
    for dense_manifest in dense_frame_manifests:
        evidence_refs.append(dense_manifest["manifest_path"])
        evidence_refs.extend(frame["path"] for frame in dense_manifest["frames"])
    for audio_artifact in audio_artifacts:
        evidence_refs.append(audio_artifact["clip_path"])
        evidence_refs.append(audio_artifact["manifest_path"])

    question_digest = hashlib.sha1(question.encode("utf-8")).hexdigest()[:8]
    pack_dir = _ensure_output_dir("video_evidence_packs")
    pack_path = pack_dir / (
        f"{_stable_prefix(path, f'{coarse_start:.3f}_{coarse_end:.3f}_{coarse_frame_count}_{max_windows}_{question_digest}')}"
        ".json"
    )
    evidence_refs.append(str(pack_path))
    payload = {
        "modality": "video",
        "source_path": str(path),
        "question": question,
        "duration_sec": duration,
        "coarse_contact_sheet_path": contact_sheet["contact_sheet_path"],
        "coarse_contact_sheet_manifest_path": contact_sheet["manifest_path"],
        "coarse_frames": contact_sheet["frames"],
        "audio_clip_path": audio_artifacts[0]["clip_path"] if audio_artifacts else "",
        "audio_clip_paths": [item["clip_path"] for item in audio_artifacts],
        "audio_manifests": [item["manifest_path"] for item in audio_artifacts],
        "candidate_windows": candidate_windows,
        "dense_frame_manifests": dense_frame_manifests,
        "manifest_path": str(pack_path),
        "evidence_refs": list(dict.fromkeys(evidence_refs)),
        "missing_facts": missing_facts,
        "confidence": "medium" if contact_sheet["frames"] else "low",
        "can_finalize": False,
    }
    _write_json(pack_path, payload)
    return json.dumps(payload, ensure_ascii=False, indent=2)


@mcp.tool(
    description=(
        "Extract a WAV audio segment from a local audio or video file. "
        "Use ask_question_about_audio on the returned path, especially when "
        "only a short time span is relevant."
    )
)
def extract_audio_segment(
    media_path: Annotated[
        str,
        Field(description="Absolute local path to an audio or video file."),
    ],
    start_sec: Annotated[
        Optional[float],
        Field(description="Optional start time in seconds for the audio clip."),
    ] = None,
    end_sec: Annotated[
        Optional[float],
        Field(description="Optional end time in seconds for the audio clip."),
    ] = None,
) -> str:
    path = Path(media_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    start, end, duration = _normalize_window(path, start_sec, end_sec)
    clip_dir = _ensure_output_dir("audio_segments")
    clip_path = clip_dir / (
        f"{_stable_prefix(path, f'{start:.3f}_{end:.3f}')}.wav"
    )
    manifest_path = clip_dir / (clip_path.stem + ".json")
    if not _artifact_exists(clip_path):
        temp_clip_path = clip_path.with_name(clip_path.name + ".tmp.wav")
        if temp_clip_path.exists():
            temp_clip_path.unlink()
        _run_command(
            [
                FFMPEG_BIN,
                "-y",
                "-i",
                str(path),
                "-ss",
                f"{start:.3f}",
                "-to",
                f"{end:.3f}",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(temp_clip_path),
            ]
        )
        _ensure_nonempty_artifact(temp_clip_path)
        temp_clip_path.replace(clip_path)
        _ensure_nonempty_artifact(clip_path)

    _write_json(
        manifest_path,
        {
            "source_path": str(path),
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "clip_path": str(clip_path),
        },
    )

    return "\n".join(
        [
            f"Extracted audio segment from {path}.",
            f"Window: {start:.3f}s to {end:.3f}s (source duration {duration:.3f}s).",
            f"Use ask_question_about_audio on: {clip_path}",
            f"Manifest path: {manifest_path}",
        ]
    )


@mcp.tool(
    description=(
        "Probe a local image, audio, or video file and return ffprobe/Pillow "
        "metadata such as duration, dimensions, codecs, streams, and size."
    ),
)
def probe_media_metadata(
    media_path: Annotated[
        str,
        Field(description="Absolute local path to an image, audio, or video file."),
    ],
) -> str:
    path = Path(media_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    payload = {
        "path": str(path),
        "suffix": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
    }
    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}:
        with Image.open(path) as image:
            payload.update(
                {
                    "type": "image",
                    "format": image.format,
                    "width": image.width,
                    "height": image.height,
                    "mode": image.mode,
                }
            )
    else:
        payload["type"] = "media"
        payload["ffprobe"] = _probe_media_json(path)

    metadata_dir = _ensure_output_dir("metadata")
    metadata_path = metadata_dir / f"{_stable_prefix(path, 'metadata')}.json"
    _write_json(metadata_path, payload)
    return "\n".join(
        [
            f"Probed media metadata for: {path}",
            f"Metadata JSON path: {metadata_path}",
            json.dumps(payload, indent=2, ensure_ascii=False)[:4000],
        ]
    )


@mcp.tool(
    description=(
        "Extract a short video clip from a local video while preserving visual "
        "evidence for downstream frame, OCR, or audio analysis."
    ),
)
def extract_video_clip(
    video_path: Annotated[str, Field(description="Absolute local path to the source video.")],
    start_sec: Annotated[float, Field(description="Clip start time in seconds.")],
    end_sec: Annotated[float, Field(description="Clip end time in seconds.")],
) -> str:
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    start, end, duration = _normalize_window(path, start_sec, end_sec)
    clip_dir = _ensure_output_dir("video_clips")
    clip_path = clip_dir / f"{_stable_prefix(path, f'{start:.3f}_{end:.3f}')}.mp4"
    if not _artifact_exists(clip_path):
        temp_path = clip_path.with_name(clip_path.name + ".tmp.mp4")
        base_command = [
            FFMPEG_BIN,
            "-y",
            "-ss",
            f"{start:.3f}",
            "-to",
            f"{end:.3f}",
            "-i",
            str(path),
        ]
        encoder_variants = [
            ["-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac"],
            ["-c:v", "mpeg4", "-q:v", "4", "-c:a", "aac"],
            ["-c", "copy"],
        ]
        last_error: Optional[Exception] = None
        for encoder_args in encoder_variants:
            if temp_path.exists():
                temp_path.unlink()
            try:
                _run_command(
                    [*base_command, *encoder_args, str(temp_path)],
                    retries=1,
                )
                _ensure_nonempty_artifact(temp_path)
                temp_path.replace(clip_path)
                break
            except Exception as exc:
                last_error = exc
                if temp_path.exists():
                    temp_path.unlink()
        else:
            if last_error is not None:
                raise last_error
            raise RuntimeError(f"Failed to extract video clip for {path}")
    manifest_path = clip_dir / (clip_path.stem + ".json")
    _write_json(
        manifest_path,
        {
            "source_path": str(path),
            "start_sec": start,
            "end_sec": end,
            "duration_sec": duration,
            "clip_path": str(clip_path),
        },
    )
    return "\n".join(
        [
            f"Extracted video clip from {path}.",
            f"Window: {start:.3f}s to {end:.3f}s (source duration {duration:.3f}s).",
            f"Clip path: {clip_path}",
            f"Manifest path: {manifest_path}",
        ]
    )


@mcp.tool(
    description="Extract one still frame from a local video at an exact timestamp.",
)
def extract_video_frame_at(
    video_path: Annotated[str, Field(description="Absolute local path to the source video.")],
    timestamp_sec: Annotated[float, Field(description="Timestamp in seconds for the frame.")],
) -> str:
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    duration = _probe_duration_seconds(path)
    frame_dir = _ensure_output_dir("single_frames")
    frame_path = frame_dir / f"{_stable_prefix(path, f'{timestamp_sec:.3f}')}.jpg"
    effective_timestamp = _extract_frame_with_retry(
        path,
        timestamp_sec,
        frame_path,
        duration,
    )
    return "\n".join(
        [
            f"Extracted frame from {path}.",
            f"Effective timestamp: {effective_timestamp:.3f}s",
            f"Frame path: {frame_path}",
            "Use ask_question_about_image on the frame path.",
        ]
    )


@mcp.tool(
    description=(
        "Extract dense frames from a video window at a fixed interval. Use this "
        "when sparse frames miss fast-changing on-screen evidence."
    ),
)
def extract_dense_video_frames(
    video_path: Annotated[str, Field(description="Absolute local path to the source video.")],
    start_sec: Annotated[float, Field(description="Start time in seconds.")],
    end_sec: Annotated[float, Field(description="End time in seconds.")],
    interval_sec: Annotated[float, Field(description="Seconds between frames.")] = 1.0,
    max_frames: Annotated[int, Field(description="Safety cap for extracted frames.")] = 24,
) -> str:
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    start, end, duration = _normalize_window(path, start_sec, end_sec)
    interval = max(float(interval_sec), 0.1)
    count = min(max(1, int(math.floor((end - start) / interval)) + 1), max(1, int(max_frames)))
    timestamps = [round(start + i * interval, 3) for i in range(count)]
    dense_dir = _ensure_output_dir("dense_frames", _stable_prefix(path, f"{start:.3f}_{end:.3f}_{interval:.3f}_{count}"))
    records = []
    for index, timestamp in enumerate(timestamps, start=1):
        frame_path = dense_dir / f"dense_{index:03d}_{timestamp:.3f}.jpg"
        effective = _extract_frame_with_retry(path, timestamp, frame_path, duration)
        records.append({"timestamp_sec": effective, "path": str(frame_path)})
    manifest_path = dense_dir / "manifest.json"
    _write_json(
        manifest_path,
        {
            "source_path": str(path),
            "start_sec": start,
            "end_sec": end,
            "interval_sec": interval,
            "duration_sec": duration,
            "frames": records,
        },
    )
    lines = [f"Extracted {len(records)} dense frame(s) from {path}.", f"Manifest path: {manifest_path}"]
    lines.extend(f"- {item['timestamp_sec']:.3f}s -> {item['path']}" for item in records)
    return "\n".join(lines)


@mcp.tool(
    description="Create a waveform image from a local audio or video file segment.",
)
def create_audio_waveform_image(
    media_path: Annotated[str, Field(description="Absolute local path to an audio or video file.")],
    start_sec: Annotated[Optional[float], Field(description="Optional segment start time in seconds.")] = None,
    end_sec: Annotated[Optional[float], Field(description="Optional segment end time in seconds.")] = None,
) -> str:
    path = Path(media_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")
    start, end, duration = _normalize_window(path, start_sec, end_sec)
    image_dir = _ensure_output_dir("audio_visuals")
    image_path = image_dir / f"{_stable_prefix(path, f'waveform_{start:.3f}_{end:.3f}')}.png"
    if not _artifact_exists(image_path):
        _run_command(
            [
                FFMPEG_BIN,
                "-y",
                "-ss",
                f"{start:.3f}",
                "-to",
                f"{end:.3f}",
                "-i",
                str(path),
                "-filter_complex",
                "aformat=channel_layouts=mono,showwavespic=s=1280x320:colors=DodgerBlue",
                "-frames:v",
                "1",
                str(image_path),
            ]
        )
        _ensure_valid_image(image_path)
    return "\n".join(
        [
            f"Created waveform image from {path}.",
            f"Window: {start:.3f}s to {end:.3f}s (source duration {duration:.3f}s).",
            f"Waveform image path: {image_path}",
            "Use ask_question_about_image on the waveform if needed.",
        ]
    )


@mcp.tool(
    description="Create a spectrogram image from a local audio or video file segment.",
)
def create_audio_spectrogram_image(
    media_path: Annotated[str, Field(description="Absolute local path to an audio or video file.")],
    start_sec: Annotated[Optional[float], Field(description="Optional segment start time in seconds.")] = None,
    end_sec: Annotated[Optional[float], Field(description="Optional segment end time in seconds.")] = None,
) -> str:
    path = Path(media_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")
    start, end, duration = _normalize_window(path, start_sec, end_sec)
    image_dir = _ensure_output_dir("audio_visuals")
    image_path = image_dir / f"{_stable_prefix(path, f'spectrogram_{start:.3f}_{end:.3f}')}.png"
    if not _artifact_exists(image_path):
        _run_command(
            [
                FFMPEG_BIN,
                "-y",
                "-ss",
                f"{start:.3f}",
                "-to",
                f"{end:.3f}",
                "-i",
                str(path),
                "-lavfi",
                "showspectrumpic=s=1280x720:legend=1",
                "-frames:v",
                "1",
                str(image_path),
            ]
        )
        _ensure_valid_image(image_path)
    return "\n".join(
        [
            f"Created spectrogram image from {path}.",
            f"Window: {start:.3f}s to {end:.3f}s (source duration {duration:.3f}s).",
            f"Spectrogram image path: {image_path}",
            "Use ask_question_about_image on the spectrogram if needed.",
        ]
    )


@mcp.tool(
    description="Crop a rectangular region from a local image and save it as a new image.",
)
def crop_image_region(
    image_path: Annotated[str, Field(description="Absolute local path to an image file.")],
    left: Annotated[int, Field(description="Left x-coordinate in pixels.")],
    top: Annotated[int, Field(description="Top y-coordinate in pixels.")],
    right: Annotated[int, Field(description="Right x-coordinate in pixels.")],
    bottom: Annotated[int, Field(description="Bottom y-coordinate in pixels.")],
) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as image:
        box = (
            max(0, int(left)),
            max(0, int(top)),
            min(image.width, int(right)),
            min(image.height, int(bottom)),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Invalid crop box {box} for image {image.width}x{image.height}")
        crop = image.crop(box)
        crop_dir = _ensure_output_dir("image_crops")
        crop_path = crop_dir / f"{_stable_prefix(path, f'crop_{box}')}.jpg"
        _save_image(crop, crop_path)
    return "\n".join(
        [
            f"Cropped image region from {path}.",
            f"Crop box: left={box[0]}, top={box[1]}, right={box[2]}, bottom={box[3]}",
            f"Cropped image path: {crop_path}",
            "Use ask_question_about_image on the cropped image path.",
        ]
    )


@mcp.tool(
    description="Resize a local image to fit within a maximum width and height.",
)
def resize_image_for_inspection(
    image_path: Annotated[str, Field(description="Absolute local path to an image file.")],
    max_width: Annotated[int, Field(description="Maximum output width in pixels.")] = 1280,
    max_height: Annotated[int, Field(description="Maximum output height in pixels.")] = 1280,
) -> str:
    path = Path(image_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as image:
        resized = image.convert("RGB")
        resized.thumbnail((max(1, int(max_width)), max(1, int(max_height))))
        resize_dir = _ensure_output_dir("resized_images")
        resize_path = resize_dir / f"{_stable_prefix(path, f'resize_{max_width}_{max_height}')}.jpg"
        _save_image(resized, resize_path)
    return "\n".join(
        [
            f"Resized image from {path}.",
            f"Resized image path: {resize_path}",
            f"Output size: {resized.width}x{resized.height}",
        ]
    )


@mcp.tool(
    description="Create a contact sheet from a list of local image paths.",
)
def create_image_contact_sheet(
    image_paths: Annotated[str, Field(description="Newline- or comma-separated absolute local image paths.")],
    columns: Annotated[int, Field(description="Number of columns in the contact sheet.")] = 3,
    thumb_width: Annotated[int, Field(description="Thumbnail width in pixels.")] = 360,
) -> str:
    raw_paths = [item.strip() for item in re.split(r"[\n,]+", image_paths or "") if item.strip()]
    if not raw_paths:
        raise ValueError("No image paths were provided.")
    images: list[Image.Image] = []
    source_paths: list[str] = []
    for raw in raw_paths:
        path = Path(raw).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            ratio = max(1, int(thumb_width)) / rgb.width
            height = max(1, int(rgb.height * ratio))
            images.append(rgb.resize((max(1, int(thumb_width)), height)))
            source_paths.append(str(path))
    columns = max(1, int(columns))
    rows = math.ceil(len(images) / columns)
    row_heights = [max(image.height for image in images[row * columns : (row + 1) * columns]) for row in range(rows)]
    sheet = Image.new("RGB", (columns * max(1, int(thumb_width)), sum(row_heights)), color="white")
    y_offset = 0
    for row in range(rows):
        x_offset = 0
        for image in images[row * columns : (row + 1) * columns]:
            sheet.paste(image, (x_offset, y_offset))
            x_offset += max(1, int(thumb_width))
        y_offset += row_heights[row]
    sheet_dir = _ensure_output_dir("image_contact_sheets")
    digest = hashlib.sha1("\n".join(source_paths).encode("utf-8")).hexdigest()[:10]
    sheet_path = sheet_dir / f"image_contact_sheet_{digest}.jpg"
    _save_image(sheet, sheet_path)
    manifest_path = sheet_dir / f"image_contact_sheet_{digest}.json"
    _write_json(
        manifest_path,
        {
            "contact_sheet_path": str(sheet_path),
            "columns": columns,
            "thumb_width": max(1, int(thumb_width)),
            "source_paths": source_paths,
        },
    )
    return "\n".join(
        [
            f"Created image contact sheet with {len(source_paths)} image(s).",
            f"Contact sheet path: {sheet_path}",
            f"Manifest path: {manifest_path}",
            "Use ask_question_about_image on the contact sheet path.",
        ]
    )


@mcp.tool(
    description="List recently generated local MCP media artifacts for reuse by downstream agents.",
)
def list_recent_media_artifacts(
    artifact_subdir: Annotated[
        str,
        Field(description="Optional artifact subdirectory such as frames, contact_sheets, audio_segments, or image_crops."),
    ] = "",
    limit: Annotated[int, Field(description="Maximum number of artifacts to list.")] = 30,
) -> str:
    root = OUTPUT_DIR / artifact_subdir if artifact_subdir else OUTPUT_DIR
    root = root.expanduser().resolve()
    if OUTPUT_DIR not in [root, *root.parents]:
        raise ValueError(f"Artifact directory must be under {OUTPUT_DIR}: {root}")
    if not root.exists():
        return f"Artifact directory does not exist: {root}"
    files = [path for path in root.rglob("*") if path.is_file()]
    files.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    files = files[: max(1, int(limit))]
    lines = [f"Recent media artifacts under {root}:"]
    for path in files:
        lines.append(f"- {path} ({path.stat().st_size} bytes)")
    return "\n".join(lines)


@mcp.tool(
    description=(
        "Resolve the most likely official or canonical domain for a named "
        "entity such as a brand, agency, publisher, artist, product line, "
        "launch site, lighthouse, or organization."
    )
)
def resolve_official_domain(
    entity: Annotated[
        str,
        Field(description="Named entity whose official or canonical domain should be resolved."),
    ],
    context: Annotated[
        str,
        Field(description="Optional context words that disambiguate the entity."),
    ] = "",
    max_results: Annotated[
        int,
        Field(description="How many candidate results to inspect while resolving the domain."),
    ] = 5,
) -> str:
    best_domain, ranked = _resolve_official_domain_candidates(
        entity,
        context,
        max_results=max_results,
    )
    if not ranked:
        return f"No official-domain candidates found for entity: {entity}"

    lines = [f"Official/canonical domain candidates for entity: {entity}"]
    if best_domain:
        lines.append(f"Best domain: {best_domain}")
    for index, item in enumerate(ranked, start=1):
        lines.extend(
            [
                f"{index}. {item['title']}",
                f"   URL: {item['url']}",
                f"   Snippet: {item['snippet'] or '(none)'}",
            ]
        )
    return "\n".join(lines)


@mcp.tool(
    description=(
        "Search the web with stricter result-quality controls and optional "
        "domain constraints. Use this when broad web search has started to drift."
    )
)
def search_web_pages_strict(
    query: Annotated[
        str,
        Field(description="Focused search query using a stable clue or named entity."),
    ],
    include_domains: Annotated[
        str,
        Field(description="Optional comma-separated domains to include, such as nasa.gov or k2snow.com."),
    ] = "",
    exclude_domains: Annotated[
        str,
        Field(description="Optional comma-separated domains to exclude."),
    ] = "",
    max_results: Annotated[
        int,
        Field(description="Maximum number of strict search results to return."),
    ] = 5,
) -> str:
    include_list = _parse_domain_list(include_domains)
    exclude_list = _parse_domain_list(exclude_domains)
    aggregated: list[dict[str, str]] = []

    if include_list:
        for domain in include_list:
            site_query = f"site:{domain} {query}"
            aggregated.extend(_duckduckgo_search(site_query, max_results=max_results * 2))
    aggregated.extend(_duckduckgo_search(query, max_results=max_results * 3))
    filtered = _filter_results_by_domain(
        aggregated,
        include_domains=include_list,
        exclude_domains=exclude_list,
    )
    ranked = _rank_search_results(filtered or aggregated, query, max_results=max_results)
    ranked = _filter_results_by_domain(
        ranked,
        include_domains=include_list,
        exclude_domains=exclude_list,
    ) or ranked
    ranked = [
        item for item in ranked if not _is_failed_fetch_url(item.get("url", ""))
    ]
    if not ranked:
        return f"No strict search results found for query: {query}"

    lines = [f"Strict top search results for query: {query}"]
    if include_list:
        lines.append(f"Included domains: {', '.join(include_list)}")
    lines.extend(_search_structured_evidence_lines(ranked))
    for index, item in enumerate(ranked, start=1):
        lines.extend(
            [
                f"{index}. {item['title']}",
                f"   URL: {item['url']}",
                f"   Snippet: {item['snippet'] or '(none)'}",
            ]
        )
    return "\n".join(lines)


@mcp.tool(
    description=(
        "Resolve an entity's official or canonical domain and then search "
        "inside that domain. Use this for named-entity verification instead "
        "of broad search whenever possible."
    )
)
def search_official_pages(
    entity: Annotated[
        str,
        Field(description="Named entity to verify on an official or canonical domain."),
    ],
    query: Annotated[
        str,
        Field(description="Optional narrower query to run once the domain is known."),
    ] = "",
    official_domain: Annotated[
        str,
        Field(description="Optional known official domain to search within."),
    ] = "",
    max_results: Annotated[
        int,
        Field(description="Maximum number of official-domain search results to return."),
    ] = 5,
) -> str:
    resolved_domain = _normalize_domain(official_domain)
    if not resolved_domain:
        resolved_domain, _ = _resolve_official_domain_candidates(
            entity,
            query,
            max_results=max_results,
        )
    if not resolved_domain:
        return f"Could not resolve an official or canonical domain for entity: {entity}"

    focused_query = _collapse_text(f"{entity} {query}".strip() or entity)
    return search_web_pages_strict(
        query=focused_query,
        include_domains=resolved_domain,
        exclude_domains="",
        max_results=max_results,
    )


@mcp.tool(
    description=(
        "Fetch the main text from a concrete webpage URL, save a cleaned text "
        "snapshot locally, and return the saved path with a short preview. "
        "Use this after search has identified a candidate source."
    )
)
def fetch_url_text(
    url: Annotated[
        str,
        Field(description="Concrete webpage URL to fetch and clean into plain text."),
    ],
    max_chars: Annotated[
        int,
        Field(description="Maximum number of cleaned text characters to keep."),
    ] = 12000,
) -> str:
    normalized_url = url.strip()
    fallback = CURATED_PAGE_FALLBACKS.get(normalized_url)
    fetch_error: Optional[Exception] = None
    try:
        response = _requests_get_with_retries(
            normalized_url,
            timeout=20,
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()

        title = _collapse_text(soup.title.get_text(" ", strip=True)) if soup.title else ""
        text = _collapse_text(soup.get_text(" ", strip=True))
    except Exception as exc:
        fetch_error = exc
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        reason = (
            f"HTTP {status_code}"
            if status_code is not None
            else f"{type(exc).__name__}: {exc}"
        )
        if status_code in BLOCKING_STATUS_CODES or fallback is None:
            _remember_failed_fetch(normalized_url, reason)
        if fallback is None:
            return "\n".join(
                [
                    f"Could not fetch text for {normalized_url}",
                    f"Fetch failed: {type(exc).__name__}: {exc}",
                    "This URL has been recorded as failed and should not be "
                    "retried in this run.",
                    "No cached fallback is available for this URL. Try another "
                    "candidate URL, an archived/canonical URL, or a narrower "
                    "search query.",
                ]
            )
        title = fallback["title"]
        text = fallback["text"]
        _remember_failed_fetch(normalized_url, f"fallback used after {reason}")
    if max_chars > 0:
        text = text[:max_chars]

    fetch_dir = _ensure_output_dir("fetched_pages")
    file_path = fetch_dir / f"{_slugify(url)}.txt"
    file_path.write_text(
        f"URL: {normalized_url}\nTitle: {title}\n\n{text}\n",
        encoding="utf-8",
    )

    preview = text[:500]
    evidence_snippets = _extract_evidence_snippets(text)
    evidence_lines = [
        f"Evidence snippet {index}: {snippet}"
        for index, snippet in enumerate(evidence_snippets, start=1)
    ]
    return "\n".join(
        [
            f"Fetched text snapshot for {normalized_url}",
            f"Saved to: {file_path}",
            f"Title: {title or '(none)'}",
            (
                f"Network fetch fallback used: {fetch_error}"
                if fetch_error is not None
                else "Network fetch succeeded."
            ),
            *evidence_lines,
            f"Preview: {preview}",
        ]
    )


@mcp.tool(
    description=(
        "Search the public web for a concise query and return the top candidate "
        "pages with titles, URLs, and snippets. Use this to find authoritative "
        "URLs before calling fetch_url_text."
    )
)
def search_web_pages(
    query: Annotated[
        str,
        Field(description="Short web search query focused on entities or source discovery."),
    ],
    max_results: Annotated[
        int,
        Field(description="Maximum number of search results to return."),
    ] = 5,
) -> str:
    results = _duckduckgo_search(query, max_results=max_results)
    results = [
        item for item in results if not _is_failed_fetch_url(item.get("url", ""))
    ]
    if not results:
        return f"No search results found for query: {query}"

    lines = [f"Top search results for query: {query}"]
    lines.extend(_search_structured_evidence_lines(results))
    for index, item in enumerate(results, start=1):
        lines.extend(
            [
                f"{index}. {item['title']}",
                f"   URL: {item['url']}",
                f"   Snippet: {item['snippet'] or '(none)'}",
            ]
        )
    return "\n".join(lines)


@mcp.tool(
    description=(
        "Search the web and immediately fetch cleaned text snapshots for the top "
        "candidate pages. Use this for study/source discovery when you want a "
        "few candidate pages materialized locally in one step."
    )
)
def search_and_fetch_pages(
    query: Annotated[
        str,
        Field(description="Short web search query focused on the target source."),
    ],
    max_results: Annotated[
        int,
        Field(description="How many top search results to fetch."),
    ] = 3,
    max_chars: Annotated[
        int,
        Field(description="Maximum cleaned characters to keep per fetched page."),
    ] = 6000,
) -> str:
    results = _duckduckgo_search(query, max_results=max_results)
    results = [
        item for item in results if not _is_failed_fetch_url(item.get("url", ""))
    ]
    if not results:
        return f"No search results found for query: {query}"

    lines = [f"Fetched evidence for top search results of query: {query}"]
    lines.extend(_search_structured_evidence_lines(results))
    for index, item in enumerate(results, start=1):
        lines.append(f"{index}. {item['title']}")
        lines.append(f"   URL: {item['url']}")
        lines.append(f"   Search snippet: {item['snippet'] or '(none)'}")
        try:
            fetch_result = fetch_url_text(item["url"], max_chars=max_chars)
        except Exception as exc:
            _remember_failed_fetch(item["url"], f"{type(exc).__name__}: {exc}")
            lines.append(f"   Fetch error: {exc}")
            continue
        if fetch_result.startswith("Could not fetch text for "):
            lines.append("   Fetch failed; URL recorded as failed and skipped.")
            continue
        preview_match = re.search(r"Preview:\s*(.*)", fetch_result, flags=re.DOTALL)
        saved_match = re.search(r"Saved to:\s*(.*)", fetch_result)
        if saved_match:
            lines.append(f"   Saved to: {saved_match.group(1).strip()}")
        if preview_match:
            preview = preview_match.group(1).strip()
            lines.append(f"   Preview: {preview[:500]}")
    return "\n".join(lines)


def _jsonrpc_response(message_id: object, result: object) -> dict:
    return {"jsonrpc": "2.0", "id": message_id, "result": result}


def _jsonrpc_error(message_id: object, code: int, message: str) -> dict:
    return {
        "jsonrpc": "2.0",
        "id": message_id,
        "error": {"code": code, "message": message},
    }


def _write_jsonrpc(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _content_blocks_from_result(result: object) -> list[dict]:
    if isinstance(result, list):
        blocks: list[dict] = []
        for item in result:
            if hasattr(item, "model_dump"):
                blocks.append(item.model_dump(by_alias=True, exclude_none=True))
            elif isinstance(item, dict):
                blocks.append(item)
            else:
                blocks.append({"type": "text", "text": str(item)})
        return blocks
    if isinstance(result, dict):
        return [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]
    return [{"type": "text", "text": str(result)}]


async def _handle_jsonrpc_message(message: dict) -> Optional[dict]:
    message_id = message.get("id")
    method = message.get("method")
    params = message.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        try:
            from mcp.types import LATEST_PROTOCOL_VERSION
        except Exception:
            LATEST_PROTOCOL_VERSION = "2025-11-25"
        return _jsonrpc_response(
            message_id,
            {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {
                    "name": "omnigaia-media-helper",
                    "version": "0.1.0",
                },
            },
        )
    if method == "ping":
        return _jsonrpc_response(message_id, {})
    if method == "tools/list":
        tools = await mcp.list_tools()
        return _jsonrpc_response(
            message_id,
            {
                "tools": [
                    tool.model_dump(by_alias=True, exclude_none=True)
                    for tool in tools
                ]
            },
        )
    if method == "tools/call":
        name = params.get("name")
        arguments = params.get("arguments") or {}
        if not isinstance(name, str):
            return _jsonrpc_error(message_id, -32602, "Missing tool name.")
        if not isinstance(arguments, dict):
            return _jsonrpc_error(message_id, -32602, "Tool arguments must be an object.")
        try:
            result = await mcp.call_tool(name, arguments)
            return _jsonrpc_response(
                message_id,
                {"content": _content_blocks_from_result(result), "isError": False},
            )
        except Exception as exc:
            return _jsonrpc_response(
                message_id,
                {
                    "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                    "isError": True,
                },
            )

    if message_id is None:
        return None
    return _jsonrpc_error(message_id, -32601, f"Unknown method: {method}")


def _run_stdio_jsonrpc_compat() -> None:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            message = json.loads(raw)
        except json.JSONDecodeError as exc:
            _write_jsonrpc(_jsonrpc_error(None, -32700, f"Invalid JSON: {exc}"))
            continue
        if not isinstance(message, dict):
            _write_jsonrpc(_jsonrpc_error(None, -32600, "JSON-RPC message must be an object."))
            continue
        response = asyncio.run(_handle_jsonrpc_message(message))
        if response is not None:
            _write_jsonrpc(response)


def main() -> None:
    parser = argparse.ArgumentParser(description="OmniGAIA media helper MCP server.")
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory for generated frames, contact sheets, audio clips, and fetched text.",
    )
    args = parser.parse_args()

    global OUTPUT_DIR
    OUTPUT_DIR = Path(args.output_dir).expanduser().resolve()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _run_stdio_jsonrpc_compat()


if __name__ == "__main__":
    main()
