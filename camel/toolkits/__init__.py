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
# ruff: noqa: I001

from .function_tool import (
    FunctionTool,
    generate_docstring,
    get_openai_function_schema,
    get_openai_tool_schema,
)
from .open_api_specs.security_config import openapi_security_config

from .base import BaseToolkit


_LAZY_IMPORTS = {
    "SearchToolkit": "camel.toolkits.search_toolkit",
    "CodeExecutionToolkit": "camel.toolkits.code_execution",
    "VideoDownloaderToolkit": "camel.toolkits.video_download_toolkit",
    "AudioAnalysisToolkit": "camel.toolkits.audio_analysis_toolkit",
    "ExcelToolkit": "camel.toolkits.excel_toolkit",
    "VideoAnalysisToolkit": "camel.toolkits.video_analysis_toolkit",
    "ImageAnalysisToolkit": "camel.toolkits.image_analysis_toolkit",
    "BrowserToolkit": "camel.toolkits.browser_toolkit",
    "AsyncBrowserToolkit": "camel.toolkits.browser_toolkit",
    "DocumentProcessingToolkit": "camel.toolkits.document_processing_toolkit",
    "MathToolkit": "camel.toolkits.math_toolkit",
    "WeatherToolkit": "camel.toolkits.weather_toolkit",
    "DalleToolkit": "camel.toolkits.dalle_toolkit",
    "AskNewsToolkit": "camel.toolkits.ask_news_toolkit",
    "AsyncAskNewsToolkit": "camel.toolkits.ask_news_toolkit",
    "LinkedInToolkit": "camel.toolkits.linkedin_toolkit",
    "RedditToolkit": "camel.toolkits.reddit_toolkit",
    "MeshyToolkit": "camel.toolkits.meshy_toolkit",
    "OpenBBToolkit": "camel.toolkits.openbb_toolkit",
    "GoogleMapsToolkit": "camel.toolkits.google_maps_toolkit",
    "GithubToolkit": "camel.toolkits.github_toolkit",
    "GoogleScholarToolkit": "camel.toolkits.google_scholar_toolkit",
    "GoogleCalendarToolkit": "camel.toolkits.google_calendar_toolkit",
    "ArxivToolkit": "camel.toolkits.arxiv_toolkit",
    "SlackToolkit": "camel.toolkits.slack_toolkit",
    "WhatsAppToolkit": "camel.toolkits.whatsapp_toolkit",
    "TwitterToolkit": "camel.toolkits.twitter_toolkit",
    "OpenAPIToolkit": "camel.toolkits.open_api_toolkit",
    "RetrievalToolkit": "camel.toolkits.retrieval_toolkit",
    "NotionToolkit": "camel.toolkits.notion_toolkit",
    "HumanToolkit": "camel.toolkits.human_toolkit",
    "DappierToolkit": "camel.toolkits.dappier_toolkit",
    "NetworkXToolkit": "camel.toolkits.networkx_toolkit",
    "SemanticScholarToolkit": "camel.toolkits.semantic_scholar_toolkit",
    "ZapierToolkit": "camel.toolkits.zapier_toolkit",
    "SymPyToolkit": "camel.toolkits.sympy_toolkit",
    "MinerUToolkit": "camel.toolkits.mineru_toolkit",
    "MemoryToolkit": "camel.toolkits.memory_toolkit",
    "MCPToolkit": "camel.toolkits.mcp_toolkit",
    "FileWriteToolkit": "camel.toolkits.file_write_toolkit",
    "TerminalToolkit": "camel.toolkits.terminal_toolkit",
    "PubMedToolkit": "camel.toolkits.pubmed_toolkit",
    "DataCommonsToolkit": "camel.toolkits.data_commons_toolkit",
    "ThinkingToolkit": "camel.toolkits.thinking_toolkit",
    "PyAutoGUIToolkit": "camel.toolkits.pyautogui_toolkit",
    "OpenAIAgentToolkit": "camel.toolkits.openai_agent_toolkit",
    "SearxNGToolkit": "camel.toolkits.searxng_toolkit",
    "JinaRerankerToolkit": "camel.toolkits.jina_reranker_toolkit",
    "WebSearchAgentToolkit": "camel.toolkits.web_search_agent_toolkit",
    "WebEvidenceJudge": "camel.toolkits.web_search_agent_toolkit",
    "WebSearchQueryPlanner": "camel.toolkits.web_search_agent_toolkit",
    "WebTargetFactExtractor": "camel.toolkits.web_search_agent_toolkit",
    "WebResearchPlanExtractor": "camel.toolkits.web_search_agent_toolkit",
    "WebFactAndPlanExtractor": "camel.toolkits.web_search_agent_toolkit",
    "WebCandidateSourceSummarizer": "camel.toolkits.web_search_agent_toolkit",
    "ImageVisualEvidenceToolkit": "camel.toolkits.image_visual_evidence_toolkit",
}


__all__ = [
    "BaseToolkit",
    "FunctionTool",
    "get_openai_function_schema",
    "get_openai_tool_schema",
    "generate_docstring",
    "openapi_security_config",
    *_LAZY_IMPORTS.keys(),
]


def __getattr__(name: str):
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module 'camel.toolkits' has no attribute {name!r}")
    module = __import__(_LAZY_IMPORTS[name], fromlist=[name])
    symbol = getattr(module, name)
    globals()[name] = symbol
    return symbol
